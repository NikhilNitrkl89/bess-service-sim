"""Discrete-event service operations & risk-aware technician dispatch simulator (Engine v2).

Engine v2 enforces five strict physical invariants:
1. Parts-ready queueing (C1): Spare parts are requested chronologically at triage completion;
   tickets only join the technician dispatch queue at `max(triage_done, parts_ready - one_way_travel)`
   so technicians are never reserved idle while parts ship from the OEM.
2. Exact five-clock downtime conservation (C2): `T_down = restore_hr - occurrence_hour`
   = `triage + max(parts_wait, one_way_travel) + queue_wait + wrench`.
3. Shift calendar & FLSA weekly/annual hour caps (C3): Regular shifts are Mon-Fri 08:00-16:00
   (40 hr/wk = 2,080 hr/yr). PM runs only during regular shifts; CM may spill into overtime
   up to `max_hours_per_week` (60 hr/wk) and `max_hours_per_year` (2,496 hr/yr). Every hour
   worked above 40 hr/wk by any technician is tracked as FLSA weekly overtime.
4. Sweep-line site capacity capping & cross-year splitting: Concurrent outages at the same site
   are sweep-line integrated with instantaneous unavailability capped at 100% (`min(1.0, sum w_e)`),
   and any outage crossing a year boundary is allocated proportionally to each calendar year.
5. Simulated HV major-PM load: 5-year major PM HV crew hours occupy `hv_pool` during regular shifts.
6. PM is never dropped and never booked ahead: a PM block yields to waiting CM for at most
   `max_pm_deferral_days` past its scheduled date (carrying across year boundaries if needed), and is
   committed only when a technician can start it now and finish it within the current regular shift.
   Once overdue, it outranks waiting CM for the next technician who becomes free and may be worked at
   any hour within the weekly/annual caps (still without advance booking; hours above 40/wk are FLSA
   overtime). Executed PM hours are recorded so PM completion can be reported.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .contracts import AnnualSiteContractResult, evaluate_site_year_contract
from .inventory import SpareAllocationResult, TwoEchelonSparesInventory
from .reliability import HOURS_PER_YEAR, FaultEvent, generate_fleet_faults
from .schemas import FleetClusterConfig, RegionConfig, ScenarioConfig, SiteConfig

HOURS_PER_WEEK = 168.0
WEEKS_PER_YEAR = 52
SHIFT_START_HOUR = 8.0
SHIFT_END_HOUR = 16.0
SHIFT_LEN_HOURS = 8.0


@dataclass
class AnnualOperationalMetrics:
    year_index: int
    total_faults: int = 0
    remote_cleared_faults: int = 0
    truck_rolls: int = 0
    oem_stockouts: int = 0
    cm_active_field_hours: float = 0.0
    cm_active_hv_hours: float = 0.0
    actual_total_field_hours: float = 0.0  # Actual bounded hours worked by field_pool (CM + PM)
    actual_total_hv_hours: float = 0.0     # Actual bounded hours worked by hv_pool (CM + PM)
    cm_overtime_field_hours: float = 0.0   # Exact FLSA weekly OT hours (>40 hr/wk) across field techs
    cm_overtime_hv_hours: float = 0.0      # Exact FLSA weekly OT hours (>40 hr/wk) across HV techs
    pm_field_hours: float = 0.0            # Scheduled (billed) field PM hours for this year
    pm_hv_hours: float = 0.0               # Scheduled (billed) HV major-PM hours for this year
    pm_field_hours_performed: float = 0.0  # Field PM hours actually executed by field_pool (credited to scheduled year)
    pm_hv_hours_performed: float = 0.0     # HV PM hours actually executed by hv_pool (credited to scheduled year)
    pm_consumables_usd: float = 0.0
    cm_parts_usd: float = 0.0
    expedite_freight_usd: float = 0.0
    travel_mileage_usd: float = 0.0
    travel_per_diem_usd: float = 0.0
    total_triage_hours: float = 0.0
    total_queue_wait_hours: float = 0.0
    total_travel_hours: float = 0.0
    total_parts_wait_hours: float = 0.0
    total_wrench_hours: float = 0.0
    site_contracts: List[AnnualSiteContractResult] = field(default_factory=list)


@dataclass
class _TechnicianState:
    tech_id: int
    free_at_hour: float = 0.0
    weekly_hours: Dict[int, float] = field(default_factory=dict)
    annual_hours: Dict[int, float] = field(default_factory=dict)


def _next_regular_shift_start(t: float) -> float:
    """Return earliest timestamp >= t that falls inside Mon-Fri [08:00, 16:00)."""
    week_idx = int(t // HOURS_PER_WEEK)
    in_week = t - week_idx * HOURS_PER_WEEK
    day = int(in_week // 24.0)  # 0=Mon .. 6=Sun
    tod = in_week - day * 24.0

    if day < 5:
        if tod < SHIFT_START_HOUR:
            return week_idx * HOURS_PER_WEEK + day * 24.0 + SHIFT_START_HOUR
        if tod < SHIFT_END_HOUR:
            return t
        # After 16:00 -> next weekday morning
        if day < 4:
            return week_idx * HOURS_PER_WEEK + (day + 1) * 24.0 + SHIFT_START_HOUR
        return (week_idx + 1) * HOURS_PER_WEEK + SHIFT_START_HOUR
    # Weekend -> Monday 08:00
    return (week_idx + 1) * HOURS_PER_WEEK + SHIFT_START_HOUR


def _fits_in_current_shift(t: float, duration: float) -> bool:
    """True if a job starting at t (inside a Mon-Fri regular shift) finishes by that day's 16:00."""
    week_idx = int(t // HOURS_PER_WEEK)
    in_week = t - week_idx * HOURS_PER_WEEK
    day = int(in_week // 24.0)
    tod = in_week - day * 24.0
    return day < 5 and SHIFT_START_HOUR - 1e-9 <= tod and tod + duration <= SHIFT_END_HOUR + 1e-9


def _advance_regular_hours(start_t: float, duration: float) -> float:
    """Advance timestamp by `duration` hours strictly within Mon-Fri 08:00-16:00 shifts."""
    cur = _next_regular_shift_start(start_t)
    rem = duration
    while rem > 1e-9:
        week_idx = int(cur // HOURS_PER_WEEK)
        in_week = cur - week_idx * HOURS_PER_WEEK
        day = int(in_week // 24.0)
        tod = in_week - day * 24.0
        avail_today = max(0.0, SHIFT_END_HOUR - tod)
        if rem <= avail_today + 1e-9:
            return cur + rem
        rem -= avail_today
        cur = _next_regular_shift_start(week_idx * HOURS_PER_WEEK + day * 24.0 + SHIFT_END_HOUR)
    return cur


class ShiftAwareTechPool:
    """Regional technician pool enforcing Mon-Fri regular shifts, weekly/annual hour caps, and FLSA OT."""

    def __init__(
        self,
        n_techs: int,
        regular_hours_per_week: float = 40.0,
        max_hours_per_week: float = 60.0,
        max_hours_per_year: float = 2496.0,
    ) -> None:
        self.n_techs = max(1, n_techs)
        self.regular_hours_per_week = regular_hours_per_week
        self.max_hours_per_week = max_hours_per_week
        self.max_hours_per_year = max_hours_per_year
        self.techs: List[_TechnicianState] = [_TechnicianState(tech_id=i) for i in range(self.n_techs)]

    def _earliest_feasible_start(self, tech: _TechnicianState, ready_hour: float, duration: float, allow_ot: bool) -> float:
        """Find earliest start >= max(ready_hour, tech.free_at_hour) respecting weekly & annual caps."""
        t = max(ready_hour, tech.free_at_hour)
        if not allow_ot:
            t = _next_regular_shift_start(t)

        # Cap weekly/annual budget checks (if a single mega-job like 120h transformer exceeds max_weekly_hours,
        # split its capacity budget cleanly across consecutive weeks without deadlocking).
        week_cap = self.max_hours_per_week if allow_ot else self.regular_hours_per_week
        year_cap = self.max_hours_per_year if allow_ot else (self.regular_hours_per_week * WEEKS_PER_YEAR)
        effective_need = min(duration, week_cap)

        for _ in range(200):  # bounded lookahead
            wk = int(t // HOURS_PER_WEEK)
            yr = int(t // HOURS_PER_YEAR) + 1
            wk_used = tech.weekly_hours.get(wk, 0.0)
            yr_used = tech.annual_hours.get(yr, 0.0)

            if yr_used + effective_need > year_cap + 1e-6:
                t = yr * HOURS_PER_YEAR
                if not allow_ot:
                    t = _next_regular_shift_start(t)
                continue
            if wk_used + effective_need > week_cap + 1e-6:
                t = (wk + 1) * HOURS_PER_WEEK
                if not allow_ot:
                    t = _next_regular_shift_start(t)
                continue
            return t
        return t

    def next_feasible_hour(self, ready_hour: float, duration: float, allow_ot: bool) -> float:
        floor_start = ready_hour if allow_ot else _next_regular_shift_start(ready_hour)
        best = float("inf")
        for tech in self.techs:
            st = self._earliest_feasible_start(tech, ready_hour, duration, allow_ot)
            if st <= floor_start + 1e-12:
                return st
            if st < best:
                best = st
        return best

    def assign(
        self,
        ready_hour: float,
        duration_hours: float,
        allow_ot: bool,
    ) -> Tuple[float, float, float]:
        """Assign earliest-feasible technician (bit-exact early exit on global floor)."""
        floor_start = ready_hour if allow_ot else _next_regular_shift_start(ready_hour)
        best_tech = self.techs[0]
        best_start = self._earliest_feasible_start(best_tech, ready_hour, duration_hours, allow_ot)
        if best_start > floor_start + 1e-12:
            for tech in self.techs[1:]:
                st = self._earliest_feasible_start(tech, ready_hour, duration_hours, allow_ot)
                if st < best_start:
                    best_start = st
                    best_tech = tech
                    if best_start <= floor_start + 1e-12:
                        break

        queue_wait = max(0.0, best_start - ready_hour)

        if allow_ot:
            # Continuous emergency execution (split budget across weeks/years if multi-day job like MPT)
            finish_hr = best_start + duration_hours
            rem = duration_hours
            cur = best_start
            while rem > 1e-9:
                wk = int(cur // HOURS_PER_WEEK)
                yr = int(cur // HOURS_PER_YEAR) + 1
                next_wk = (wk + 1) * HOURS_PER_WEEK
                next_yr = yr * HOURS_PER_YEAR
                step_end = min(finish_hr, next_wk, next_yr)
                seg = max(0.0, step_end - cur)
                if seg <= 1e-12:
                    seg = rem
                    step_end = cur + rem
                best_tech.weekly_hours[wk] = best_tech.weekly_hours.get(wk, 0.0) + seg
                best_tech.annual_hours[yr] = best_tech.annual_hours.get(yr, 0.0) + seg
                rem -= seg
                cur = step_end
        else:
            # PM executes strictly within Mon-Fri 08:00-16:00 regular shifts
            finish_hr = _advance_regular_hours(best_start, duration_hours)
            wk = int(best_start // HOURS_PER_WEEK)
            yr = int(best_start // HOURS_PER_YEAR) + 1
            best_tech.weekly_hours[wk] = best_tech.weekly_hours.get(wk, 0.0) + duration_hours
            best_tech.annual_hours[yr] = best_tech.annual_hours.get(yr, 0.0) + duration_hours

        best_tech.free_at_hour = finish_hr
        return best_start, finish_hr, queue_wait

    def compute_annual_hours_worked(self, horizon_years: int) -> Dict[int, float]:
        """Total actual bounded hours worked per calendar year (1..T) across all techs in pool."""
        by_year: Dict[int, float] = {y: 0.0 for y in range(1, horizon_years + 1)}
        for tech in self.techs:
            for yr, hrs in tech.annual_hours.items():
                if 1 <= yr <= horizon_years:
                    by_year[yr] += hrs
        return by_year

    def compute_annual_flsa_overtime_hours(self, horizon_years: int) -> Dict[int, float]:
        """Exact FLSA weekly overtime hours (> regular_hours_per_week) summed per calendar year (1..T)."""
        ot_by_year: Dict[int, float] = {y: 0.0 for y in range(1, horizon_years + 1)}
        for tech in self.techs:
            for wk, hrs in tech.weekly_hours.items():
                ot = max(0.0, hrs - self.regular_hours_per_week)
                if ot > 0.0:
                    yr = int((wk * HOURS_PER_WEEK) // HOURS_PER_YEAR) + 1
                    if 1 <= yr <= horizon_years:
                        ot_by_year[yr] += ot
        return ot_by_year


@dataclass(frozen=True)
class _ReadyCMTicket:
    event: FaultEvent
    spare: SpareAllocationResult
    triage_done_hr: float
    parts_ready_hr: float
    dispatch_ready_hr: float
    one_way_travel_hr: float
    tech_job_hours: float


def _compute_priority_score(
    event: FaultEvent,
    ytd_euh_hours: float,
    scenario: ScenarioConfig,
) -> float:
    """Lower score = higher dispatch priority."""
    policy = scenario.contract.dispatch_policy
    if policy == "fifo":
        return event.occurrence_hour
    if policy == "mw_weighted":
        return -event.mw_at_risk
    if policy == "ld_risk_aware":
        ytd_avail = 1.0 - (ytd_euh_hours / HOURS_PER_YEAR)
        margin = ytd_avail - scenario.contract.guaranteed_availability
        buf = max(1e-6, scenario.contract.ld_warning_buffer)
        urgency = max(0.0, (buf - margin) / buf)
        return -(event.mw_at_risk * (1.0 + scenario.contract.ld_priority_alpha * urgency))
    raise ValueError(f"Unsupported dispatch_policy: {policy}")


def _sweep_line_capped_euh(intervals: List[Tuple[float, float, float]]) -> float:
    """Integrate min(1.0, active_unavailable_fraction(t)) dt over outage intervals."""
    if not intervals:
        return 0.0
    deltas: List[Tuple[float, float]] = []
    for start, end, frac in intervals:
        if end > start and frac > 0.0:
            deltas.append((start, frac))
            deltas.append((end, -frac))
    if not deltas:
        return 0.0
    deltas.sort(key=lambda x: x[0])
    euh = 0.0
    active_frac = 0.0
    prev_t = deltas[0][0]
    i = 0
    n = len(deltas)
    while i < n:
        cur_t = deltas[i][0]
        if cur_t > prev_t and active_frac > 1e-12:
            euh += (cur_t - prev_t) * min(1.0, active_frac)
        while i < n and abs(deltas[i][0] - cur_t) <= 1e-12:
            active_frac += deltas[i][1]
            i += 1
        active_frac = max(0.0, active_frac)
        prev_t = cur_t
    return euh


def _record_outage_interval(
    site_year_intervals: Dict[Tuple[str, int], List[Tuple[float, float, float]]],
    site_year_approx_euh: Dict[Tuple[str, int], float],
    site_id: str,
    start_hr: float,
    end_hr: float,
    capacity_fraction: float,
    horizon_years: int,
) -> None:
    """Split an outage interval across calendar-year boundaries and record for sweep-line capping."""
    horizon_end = horizon_years * HOURS_PER_YEAR
    s = max(0.0, start_hr)
    e = min(horizon_end, end_hr)
    if e <= s or capacity_fraction <= 0.0:
        return
    cur = s
    while cur < e - 1e-12:
        yr = int(cur // HOURS_PER_YEAR) + 1
        if yr > horizon_years:
            break
        yr_end = yr * HOURS_PER_YEAR
        seg_end = min(e, yr_end)
        site_year_intervals[(site_id, yr)].append((cur, seg_end, capacity_fraction))
        site_year_approx_euh[(site_id, yr)] += (seg_end - cur) * capacity_fraction
        cur = seg_end


def simulate_fleet_operations(
    cluster: FleetClusterConfig,
    region: RegionConfig,
    scenario: ScenarioConfig,
    rng: random.Random,
) -> Tuple[List[AnnualOperationalMetrics], float]:
    """Run multi-year discrete-event simulation with parts-ready queueing and shift calendars."""
    site_map: Dict[str, SiteConfig] = {s.site_id: s for s in cluster.sites}
    inventory = TwoEchelonSparesInventory(cluster=cluster, scenario=scenario)
    carrying_cost_yr = inventory.annual_carrying_cost_usd()

    field_pool = ShiftAwareTechPool(
        n_techs=cluster.n_field_techs,
        regular_hours_per_week=region.regular_hours_per_week,
        max_hours_per_week=region.max_hours_per_week,
        max_hours_per_year=region.max_hours_per_year,
    )
    hv_pool = ShiftAwareTechPool(
        n_techs=cluster.n_hv_techs,
        regular_hours_per_week=region.regular_hours_per_week,
        max_hours_per_week=region.max_hours_per_week,
        max_hours_per_year=region.max_hours_per_year,
    )

    faults = generate_fleet_faults(cluster=cluster, region=region, scenario=scenario, rng=rng)
    horizon = scenario.horizon_years
    annual_list = [AnnualOperationalMetrics(year_index=y) for y in range(1, horizon + 1)]
    site_year_intervals: Dict[Tuple[str, int], List[Tuple[float, float, float]]] = {
        (s.site_id, y): [] for s in cluster.sites for y in range(1, horizon + 1)
    }
    site_year_approx_euh: Dict[Tuple[str, int], float] = {
        (s.site_id, y): 0.0 for s in cluster.sites for y in range(1, horizon + 1)
    }

    # Master chronological event calendar:
    # Event types ordered cleanly by timestamp:
    #   0: "TRIAGE_DONE" -> chronological spare-part request; schedules CM_READY at dispatch_ready_hr
    #   1: "CM_READY"    -> ticket enters technician priority queue (zero idle reservation during parts shipping!)
    #   2: "PM_BLOCK"    -> preemptable regular-shift PM work order (field or HV major PM)
    calendar: List[Tuple[float, int, int, object]] = []
    seq = 0

    for ev in faults:
        m = annual_list[ev.year_index - 1]
        m.total_faults += 1
        if ev.remote_resolvable:
            m.remote_cleared_faults += 1
            m.total_triage_hours += ev.triage_hours
            _record_outage_interval(
                site_year_intervals,
                site_year_approx_euh,
                ev.site_id,
                ev.occurrence_hour,
                ev.occurrence_hour + ev.triage_hours,
                ev.capacity_fraction,
                horizon,
            )
        else:
            triage_done_hr = ev.occurrence_hour + ev.triage_hours
            heapq.heappush(calendar, (triage_done_hr, 0, seq, ev))
            seq += 1

    # Generate regular-shift 8-hr PM blocks for BOTH field crew AND 5-yr major-PM HV crew
    pm_cfg = scenario.preventive_maintenance
    n_sites = max(1, len(cluster.sites))
    for year in range(1, horizon + 1):
        yr_start = (year - 1) * HOURS_PER_YEAR
        is_major_pm = (
            pm_cfg.major_pm_interval_years > 0
            and year < horizon
            and (year % pm_cfg.major_pm_interval_years == 0)
        )
        for s_idx, site in enumerate(cluster.sites):
            window_start = yr_start + 720.0 + (s_idx / n_sites) * 6480.0
            pm_hr = site.n_enclosures * pm_cfg.annual_pm_hours_per_enclosure
            if is_major_pm:
                pm_hr += site.n_enclosures * pm_cfg.major_pm_extra_hours_per_enclosure
            n_blocks = max(1, int(math.ceil(pm_hr / SHIFT_LEN_HOURS)))
            block_hr = pm_hr / n_blocks
            for b in range(n_blocks):
                sched_hr = _next_regular_shift_start(window_start + b * 24.0)
                heapq.heappush(calendar, (sched_hr, 2, seq, ("field", year, block_hr, sched_hr)))
                seq += 1
            if is_major_pm and pm_cfg.major_pm_hv_crew_hours > 0.0:
                hv_hr = pm_cfg.major_pm_hv_crew_hours
                n_hv_b = max(1, int(math.ceil(hv_hr / SHIFT_LEN_HOURS)))
                hv_block = hv_hr / n_hv_b
                for b in range(n_hv_b):
                    sched_hr = _next_regular_shift_start(window_start + b * 24.0)
                    heapq.heappush(calendar, (sched_hr, 2, seq, ("hv", year, hv_block, sched_hr)))
                    seq += 1

    # Pending CM priority queues (only populated once spare part is ready for mobilization!)
    pending_field: List[Tuple[float, int, _ReadyCMTicket]] = []
    pending_hv: List[Tuple[float, int, _ReadyCMTicket]] = []

    def _dispatch_ready_ticket(ticket: _ReadyCMTicket, pool: ShiftAwareTechPool) -> None:
        ev = ticket.event
        m = annual_list[ev.year_index - 1]
        site = site_map[ev.site_id]

        actual_start_hr, _, queue_wait_hr = pool.assign(
            ready_hour=ticket.dispatch_ready_hr,
            duration_hours=ticket.tech_job_hours,
            allow_ot=True,
        )
        # Exact arrival & restoration timestamps (C2 fix: zero dropped queue time)
        arrival_hr = actual_start_hr + ticket.one_way_travel_hr
        wrench_start_hr = max(arrival_hr, ticket.parts_ready_hr)
        restore_hr = wrench_start_hr + ev.wrench_hours

        _record_outage_interval(
            site_year_intervals,
            site_year_approx_euh,
            ev.site_id,
            ev.occurrence_hour,
            restore_hr,
            ev.capacity_fraction,
            horizon,
        )

        m.truck_rolls += 1
        if ticket.spare.source_echelon == "oem_stockout":
            m.oem_stockouts += 1
        m.total_triage_hours += ev.triage_hours
        m.total_queue_wait_hours += queue_wait_hr
        m.total_travel_hours += ticket.one_way_travel_hr
        m.total_parts_wait_hours += ticket.spare.parts_wait_hours
        m.total_wrench_hours += ev.wrench_hours

        m.cm_parts_usd += ticket.spare.direct_part_cost_usd
        m.expedite_freight_usd += ticket.spare.expedite_freight_usd

        # Travel mileage & overnight per diem
        m.travel_mileage_usd += 2.0 * site.distance_from_hub_miles * region.mileage_rate_usd_per_mile
        if site.distance_from_hub_miles >= region.overnight_distance_threshold_miles or ticket.tech_job_hours > 10.0:
            nights = max(1, int(math.ceil(ev.wrench_hours / 8.0)))
            m.travel_per_diem_usd += nights * (region.lodging_per_diem_usd_night + region.meals_per_diem_usd_day)

        if ev.tech_tier == "hv":
            m.cm_active_hv_hours += ticket.tech_job_hours
        else:
            m.cm_active_field_hours += ticket.tech_job_hours

    def _drain_pending(pool: ShiftAwareTechPool, pending: List[Tuple[float, int, _ReadyCMTicket]], up_to_hour: float) -> None:
        while pending:
            # Peek highest-priority ticket and check if a tech is feasible by up_to_hour
            _, _, top_ticket = pending[0]
            earliest = pool.next_feasible_hour(top_ticket.dispatch_ready_hr, top_ticket.tech_job_hours, allow_ot=True)
            if earliest <= up_to_hour:
                _, _, ticket = heapq.heappop(pending)
                _dispatch_ready_ticket(ticket, pool)
            else:
                break

    # Chronological discrete-event loop
    while calendar:
        ev_time, ev_kind, _, payload = heapq.heappop(calendar)

        # An overdue PM block takes precedence over waiting CM in its own tier at this instant, so that
        # tier is not drained before the PM block claims a free technician (it is drained at the next event).
        overdue_pm_tier: Optional[str] = None
        if ev_kind == 2:
            pm_tier, _, _, pm_due_hr = payload  # type: ignore[misc]
            if (ev_time - pm_due_hr) >= pm_cfg.max_pm_deferral_days * 24.0 - 1e-9:
                overdue_pm_tier = pm_tier

        # Drain any ready CM tickets that can start before ev_time
        if overdue_pm_tier != "field":
            _drain_pending(field_pool, pending_field, ev_time)
        if overdue_pm_tier != "hv":
            _drain_pending(hv_pool, pending_hv, ev_time)

        if ev_kind == 0:  # TRIAGE_DONE -> chronological spare request
            ev = payload  # type: ignore[assignment]
            assert isinstance(ev, FaultEvent)
            site = site_map[ev.site_id]
            spec = scenario.subsystems[ev.subsystem_name]
            spare = inventory.request_part(
                current_hour=ev_time,
                year_index=ev.year_index,
                site_id=ev.site_id,
                spec=spec,
                rng=rng,
            )
            one_way_travel_hr = site.distance_from_hub_miles / max(1.0, region.average_drive_speed_mph)
            parts_ready_hr = ev_time + spare.parts_wait_hours
            dispatch_ready_hr = max(ev_time, parts_ready_hr - one_way_travel_hr)
            tech_job_hours = 2.0 * one_way_travel_hr + ev.wrench_hours

            ticket = _ReadyCMTicket(
                event=ev,
                spare=spare,
                triage_done_hr=ev_time,
                parts_ready_hr=parts_ready_hr,
                dispatch_ready_hr=dispatch_ready_hr,
                one_way_travel_hr=one_way_travel_hr,
                tech_job_hours=tech_job_hours,
            )
            heapq.heappush(calendar, (dispatch_ready_hr, 1, seq, ticket))
            seq += 1

        elif ev_kind == 1:  # CM_READY -> enters tech dispatch queue when part is ready!
            ticket = payload  # type: ignore[assignment]
            assert isinstance(ticket, _ReadyCMTicket)
            ev = ticket.event
            ytd_euh = site_year_approx_euh[(ev.site_id, ev.year_index)]
            prio = _compute_priority_score(ev, ytd_euh, scenario)
            if ev.tech_tier == "hv":
                earliest = hv_pool.next_feasible_hour(ticket.dispatch_ready_hr, ticket.tech_job_hours, allow_ot=True)
                if earliest <= ticket.dispatch_ready_hr and not pending_hv:
                    _dispatch_ready_ticket(ticket, hv_pool)
                else:
                    heapq.heappush(pending_hv, (prio, ev.event_id, ticket))
            else:
                earliest = field_pool.next_feasible_hour(ticket.dispatch_ready_hr, ticket.tech_job_hours, allow_ot=True)
                if earliest <= ticket.dispatch_ready_hr and not pending_field:
                    _dispatch_ready_ticket(ticket, field_pool)
                else:
                    heapq.heappush(pending_field, (prio, ev.event_id, ticket))

        elif ev_kind == 2:  # PM_BLOCK -> regular shift only; yields to pending CM until overdue, never dropped
            tier, pm_yr, block_hr, due_hr = payload  # type: ignore[misc]
            pool = hv_pool if tier == "hv" else field_pool
            pending = pending_hv if tier == "hv" else pending_field
            m_pm = annual_list[pm_yr - 1]
            overdue = overdue_pm_tier == tier
            retry_hr: Optional[float] = None

            if overdue:
                # Overdue: outranks waiting CM and may be worked at any hour (like CM, within the 60 hr/wk and
                # annual caps; hours above 40/wk are paid as FLSA overtime). Still never booked ahead.
                earliest_ot = pool.next_feasible_hour(ev_time, block_hr, allow_ot=True)
                if earliest_ot <= ev_time + 1e-9:
                    pool.assign(ready_hour=ev_time, duration_hours=block_hr, allow_ot=True)
                    performed = True
                else:
                    retry_hr = earliest_ot
                    performed = False
            elif pending:
                # Not yet overdue: yield to waiting CM tickets and retry on the next regular-shift day
                retry_hr = _next_regular_shift_start(ev_time + 24.0)
                performed = False
            else:
                # No CM waiting: run on a regular shift if a technician can start now and finish by 16:00
                earliest_pm = pool.next_feasible_hour(ev_time, block_hr, allow_ot=False)
                if earliest_pm <= ev_time + 1e-9 and _fits_in_current_shift(ev_time, block_hr):
                    # A technician can start now and finish within today's shift: commit (no advance booking)
                    pool.assign(ready_hour=ev_time, duration_hours=block_hr, allow_ot=False)
                    performed = True
                else:
                    # Nobody can start now (or the block would run past 16:00): re-check later rather than
                    # reserving a technician ahead of time, which would block them from CM in the meantime
                    if earliest_pm > ev_time + 1e-9 and _fits_in_current_shift(earliest_pm, block_hr):
                        retry_hr = earliest_pm
                    else:
                        base_t = max(ev_time, earliest_pm)
                        day_start = math.floor(base_t / 24.0) * 24.0
                        retry_hr = _next_regular_shift_start(day_start + SHIFT_END_HOUR)
                    performed = False

            if performed:
                if tier == "hv":
                    m_pm.pm_hv_hours_performed += block_hr
                else:
                    m_pm.pm_field_hours_performed += block_hr
            elif retry_hr is not None and retry_hr < horizon * HOURS_PER_YEAR:
                heapq.heappush(calendar, (retry_hr, 2, seq, (tier, pm_yr, block_hr, due_hr)))
                seq += 1

    # Drain any remaining pending CM tickets at end of horizon
    while pending_field:
        _, _, ticket = heapq.heappop(pending_field)
        _dispatch_ready_ticket(ticket, field_pool)
    while pending_hv:
        _, _, ticket = heapq.heappop(pending_hv)
        _dispatch_ready_ticket(ticket, hv_pool)

    # Record exact bounded hours worked & FLSA weekly overtime hours (>40 hr/wk) per calendar year
    field_hrs_by_yr = field_pool.compute_annual_hours_worked(horizon)
    hv_hrs_by_yr = hv_pool.compute_annual_hours_worked(horizon)
    field_ot_by_yr = field_pool.compute_annual_flsa_overtime_hours(horizon)
    hv_ot_by_yr = hv_pool.compute_annual_flsa_overtime_hours(horizon)

    # Finalize annual PM cost accounting & sweep-line capped site contractual availability/LD
    for year in range(1, horizon + 1):
        m = annual_list[year - 1]
        m.actual_total_field_hours = field_hrs_by_yr[year]
        m.actual_total_hv_hours = hv_hrs_by_yr[year]
        m.cm_overtime_field_hours = field_ot_by_yr[year]
        m.cm_overtime_hv_hours = hv_ot_by_yr[year]

        is_major_pm = (
            pm_cfg.major_pm_interval_years > 0
            and year < horizon
            and (year % pm_cfg.major_pm_interval_years == 0)
        )
        for site in cluster.sites:
            pm_field_hr = site.n_enclosures * pm_cfg.annual_pm_hours_per_enclosure
            pm_consumables = site.n_enclosures * pm_cfg.annual_pm_consumables_per_enclosure_usd
            pm_euh = pm_cfg.annual_pm_site_downtime_euh_hours
            pm_hv_hr = 0.0
            pm_days = max(1, int(math.ceil(pm_field_hr / (SHIFT_LEN_HOURS * max(1, cluster.n_field_techs)))))

            if is_major_pm:
                pm_field_hr += site.n_enclosures * pm_cfg.major_pm_extra_hours_per_enclosure
                pm_hv_hr += pm_cfg.major_pm_hv_crew_hours
                pm_consumables += site.n_enclosures * pm_cfg.major_pm_consumables_per_enclosure_usd
                pm_euh += pm_cfg.major_pm_extra_site_downtime_euh_hours
                pm_days = max(pm_days, int(math.ceil(pm_field_hr / (SHIFT_LEN_HOURS * max(1, cluster.n_field_techs)))))

            m.pm_field_hours += pm_field_hr
            m.pm_hv_hours += pm_hv_hr
            m.pm_consumables_usd += pm_consumables

            visits = 2 if is_major_pm else 1
            m.travel_mileage_usd += visits * 2.0 * site.distance_from_hub_miles * region.mileage_rate_usd_per_mile
            if site.distance_from_hub_miles >= region.overnight_distance_threshold_miles:
                crew_size = max(1, min(cluster.n_field_techs, 3))
                m.travel_per_diem_usd += (
                    pm_days * crew_size * (region.lodging_per_diem_usd_night + region.meals_per_diem_usd_day)
                )

            # Exact sweep-line integrated, capacity-capped EUH for (site, year)
            exact_forced_euh = _sweep_line_capped_euh(site_year_intervals[(site.site_id, year)])
            contract_res = evaluate_site_year_contract(
                site=site,
                year_index=year,
                forced_euh_hours=exact_forced_euh,
                planned_pm_euh_hours=pm_euh,
                contract=scenario.contract,
            )
            m.site_contracts.append(contract_res)

    return annual_list, carrying_cost_yr
