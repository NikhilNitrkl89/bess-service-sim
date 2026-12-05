"""Regression tests verifying all Engine v2 physical invariants (C1-C3 and Sec. 3.7 fixes)."""

from __future__ import annotations

import random
import unittest
from dataclasses import replace
from pathlib import Path

from bess_service_sim.operations import (
    ShiftAwareTechPool,
    _record_outage_interval,
    _sweep_line_capped_euh,
    simulate_fleet_operations,
)
from bess_service_sim.reliability import HOURS_PER_YEAR
from bess_service_sim.runner import run_single_replication
from bess_service_sim.schemas import FleetClusterConfig, SiteConfig, load_configs

ROOT = Path(__file__).resolve().parents[1]
TX_CFG = ROOT / "configs" / "region_ercot_tx.json"
BASE_CFG = ROOT / "configs" / "baseline_bess_15yr.json"


class TestEngineV2Invariants(unittest.TestCase):
    def setUp(self) -> None:
        self.tx_region, self.scenario = load_configs(TX_CFG, BASE_CFG)

    def test_c1_no_idle_tech_reservation_during_parts_shipping(self) -> None:
        """A single technician must serve Ticket B immediately while Ticket A waits 14 days for an OEM part."""
        # Zero spares on PCS so Ticket A waits ~14 days, while site_controller has 1 on-site spare (0 wait)
        zero_pcs_site = dict(self.scenario.spares_policy.site_stock_pct_of_units)
        zero_pcs_site["pcs"] = 0.0
        zero_pcs_hub = dict(self.scenario.spares_policy.hub_stock_units)
        zero_pcs_hub["pcs"] = 0

        # Deterministic lead time (cv=0) and zero remote resets
        pcs_spec = replace(
            self.scenario.subsystems["pcs"],
            annual_hazard_base=0.05,
            remote_reset_prob=0.0,
            oem_lead_time_days_mean=14.0,
            oem_lead_time_days_cv=0.0,
        )
        ctrl_spec = replace(
            self.scenario.subsystems["site_controller"],
            annual_hazard_base=2.0,
            remote_reset_prob=0.0,
        )
        # Keep only pcs and site_controller active
        quiet_subs = {
            k: (pcs_spec if k == "pcs" else (ctrl_spec if k == "site_controller" else replace(v, annual_hazard_base=0.0)))
            for k, v in self.scenario.subsystems.items()
        }
        scen = replace(
            self.scenario,
            horizon_years=2,
            subsystems=quiet_subs,
            spares_policy=replace(
                self.scenario.spares_policy,
                site_stock_pct_of_units=zero_pcs_site,
                hub_stock_units=zero_pcs_hub,
            ),
        )
        site = SiteConfig.from_template("S1", scen.site_template, distance_from_hub_miles=55.0)
        cluster = FleetClusterConfig("SingleTechTest", [site], n_field_techs=1, n_hv_techs=1)
        ops, _ = simulate_fleet_operations(cluster, self.tx_region, scen, rng=random.Random(7))

        tot_rolls = sum(m.truck_rolls for m in ops)
        tot_queue = sum(m.total_queue_wait_hours for m in ops)
        self.assertGreater(tot_rolls, 5)
        # Under the old C1 bug, every ticket during a 14-day PCS ship waited hundreds of hours;
        # with parts-ready queueing, mean queue wait on a light 1-site load must remain tiny (< 10 hr).
        self.assertLess(tot_queue / tot_rolls, 10.0)

    def test_c2_exact_five_clock_downtime_with_parts_and_queue(self) -> None:
        """When parts_wait > travel AND queue_wait > 0, downtime must include the full queue_wait."""
        pool = ShiftAwareTechPool(n_techs=1, regular_hours_per_week=40.0, max_hours_per_week=60.0, max_hours_per_year=2496.0)
        # Occupy sole tech from hour 100 to hour 112 (12 hr job)
        pool.assign(ready_hour=100.0, duration_hours=12.0, allow_ot=True)

        # Ticket occurs at t=0, triage=1h -> triage_done=1.0; parts_wait=101h -> parts_ready=102.0; travel=2h -> dispatch_ready=100.0
        # Tech is busy until 112.0 -> queue_wait = 12.0 h!
        actual_start, _, queue_wait = pool.assign(ready_hour=100.0, duration_hours=8.0, allow_ot=True)
        self.assertAlmostEqual(queue_wait, 12.0, places=6)
        arrival_hr = actual_start + 2.0  # 114.0
        wrench_start = max(arrival_hr, 102.0)  # 114.0
        restore_hr = wrench_start + 4.0  # 118.0
        # Exact downtime = triage(1) + max(parts(101), travel(2)) + queue(12) + wrench(4) = 118.0!
        self.assertAlmostEqual(restore_hr - 0.0, 1.0 + max(101.0, 2.0) + 12.0 + 4.0, places=6)

    def test_c3_shift_caps_prevent_superhuman_utilization_and_track_flsa_ot(self) -> None:
        """Utilization must never exceed max_hours_per_year / 2080 (120%) and weekly OT >40 hr must be billed."""
        pool = ShiftAwareTechPool(n_techs=1, regular_hours_per_week=40.0, max_hours_per_week=60.0, max_hours_per_year=2496.0)
        # Try to cram 500 x 10-hr CM jobs in Year 1 -> hard capped at 2,496 hrs/yr!
        for i in range(500):
            pool.assign(ready_hour=float(i * 5), duration_hours=10.0, allow_ot=True)
        hrs_y1 = pool.compute_annual_hours_worked(horizon_years=2)[1]
        self.assertLessEqual(hrs_y1, 2496.0 + 1e-6)
        ot_y1 = pool.compute_annual_flsa_overtime_hours(horizon_years=2)[1]
        self.assertGreater(ot_y1, 0.0)
        # Run full simulation on deliberately overloaded 5-site cluster with 1 field tech
        sites_5 = [
            SiteConfig.from_template(f"S{i}", self.scenario.site_template, distance_from_hub_miles=60.0)
            for i in range(1, 6)
        ]
        overloaded = FleetClusterConfig("Overloaded", sites_5, n_field_techs=1, n_hv_techs=1)
        res = run_single_replication(overloaded, self.tx_region, self.scenario, seed=42)
        self.assertLessEqual(res.field_tech_utilization_pct, 120.5)
        self.assertGreater(res.npv_breakdown_usd_per_kwh["labor_overtime"], 0.0)

    def test_sweep_line_caps_overlapping_outages_at_100_percent(self) -> None:
        """Two overlapping 100% site outages over [10, 20] and [15, 25] must yield 15 EUH, not 20 EUH."""
        intervals = [(10.0, 20.0, 1.0), (15.0, 25.0, 1.0)]
        self.assertAlmostEqual(_sweep_line_capped_euh(intervals), 15.0, places=6)
        # Three concurrent 50% derates over [0, 10] -> capped at 100% -> 10 EUH, not 15 EUH
        self.assertAlmostEqual(_sweep_line_capped_euh([(0.0, 10.0, 0.5)] * 3), 10.0, places=6)

    def test_cross_year_outage_splits_across_calendar_years(self) -> None:
        """An outage from hour 8750 to 8770 (full site) must credit 10 EUH to Year 1 and 10 EUH to Year 2."""
        site_intervals = {("S1", 1): [], ("S1", 2): []}
        approx = {("S1", 1): 0.0, ("S1", 2): 0.0}
        _record_outage_interval(site_intervals, approx, "S1", HOURS_PER_YEAR - 10.0, HOURS_PER_YEAR + 10.0, 1.0, horizon_years=2)
        self.assertAlmostEqual(_sweep_line_capped_euh(site_intervals[("S1", 1)]), 10.0, places=6)
        self.assertAlmostEqual(_sweep_line_capped_euh(site_intervals[("S1", 2)]), 10.0, places=6)

    def test_major_pm_hv_hours_are_simulated_in_hv_pool(self) -> None:
        """In a 6-year run with zero faults, Year 5 Major PM HV hours must register in actual_total_hv_hours."""
        zero_subs = {k: replace(v, annual_hazard_base=0.0) for k, v in self.scenario.subsystems.items()}
        scen = replace(self.scenario, horizon_years=6, subsystems=zero_subs)
        site = SiteConfig.from_template("S1", scen.site_template, distance_from_hub_miles=30.0)
        cl = FleetClusterConfig("PM_HV_Test", [site], n_field_techs=2, n_hv_techs=1)
        ops, _ = simulate_fleet_operations(cl, self.tx_region, scen, rng=random.Random(1))
        self.assertAlmostEqual(ops[4].actual_total_hv_hours, scen.preventive_maintenance.major_pm_hv_crew_hours, places=4)
        self.assertEqual(ops[0].actual_total_hv_hours, 0.0)

    def test_pm_is_never_dropped_under_cm_backlog(self) -> None:
        """With a single field tech on five sites (permanent CM backlog), scheduled PM must still be performed."""
        sites_5 = [
            SiteConfig.from_template(f"S{i}", self.scenario.site_template, distance_from_hub_miles=60.0)
            for i in range(1, 6)
        ]
        scen = replace(self.scenario, horizon_years=3)
        overloaded = FleetClusterConfig("PM_Backlog", sites_5, n_field_techs=1, n_hv_techs=1)
        ops, _ = simulate_fleet_operations(overloaded, self.tx_region, scen, rng=random.Random(11))
        self.assertGreater(sum(m.total_queue_wait_hours for m in ops), 0.0)  # backlog really exists
        # Years 1-2 are fully inside the horizon, so all of their PM must be performed (deferred, never dropped).
        # Only PM still queued when the horizon ends can be left undone (final-year truncation).
        for m in ops[:2]:
            self.assertAlmostEqual(m.pm_field_hours_performed, m.pm_field_hours, places=4)
        res = run_single_replication(overloaded, self.tx_region, scen, seed=11)
        self.assertGreater(res.pm_completion_pct, 2.0 / 3.0 * 100.0)
        self.assertLessEqual(res.pm_completion_pct, 100.0 + 1e-9)

    def test_pm_is_not_booked_ahead_when_not_overdue(self) -> None:
        """A non-overdue PM block is committed only when a tech can start it immediately (no advance reservation)."""
        commits = []
        orig_assign = ShiftAwareTechPool.assign

        def spy(pool, ready_hour, duration_hours, allow_ot):
            start, finish, q = orig_assign(pool, ready_hour, duration_hours, allow_ot)
            if not allow_ot:
                commits.append((ready_hour, start))
            return start, finish, q

        sites_5 = [
            SiteConfig.from_template(f"S{i}", self.scenario.site_template, distance_from_hub_miles=25.0 + 18.0 * (i - 1))
            for i in range(1, 6)
        ]
        cl = FleetClusterConfig("Light_N5", sites_5, n_field_techs=4, n_hv_techs=1)
        ShiftAwareTechPool.assign = spy
        try:
            simulate_fleet_operations(cl, self.tx_region, replace(self.scenario, horizon_years=3), rng=random.Random(5))
        finally:
            ShiftAwareTechPool.assign = orig_assign
        self.assertGreater(len(commits), 100)
        for ready, start in commits:
            self.assertAlmostEqual(start, ready, places=6)


if __name__ == "__main__":
    unittest.main()
