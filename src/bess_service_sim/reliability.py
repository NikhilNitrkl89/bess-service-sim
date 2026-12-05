"""Stochastic subsystem failure event generator (Weibull non-homogeneous Poisson process)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List

from .schemas import FleetClusterConfig, RegionConfig, ScenarioConfig, SiteConfig, SubsystemSpec

HOURS_PER_YEAR = 8760.0


@dataclass(frozen=True)
class FaultEvent:
    event_id: int
    occurrence_hour: float
    year_index: int  # 1..horizon_years
    site_id: str
    subsystem_name: str
    capacity_fraction: float
    mw_at_risk: float
    remote_resolvable: bool
    triage_hours: float
    wrench_hours: float
    tech_tier: str
    part_unit_cost_usd: float


def compute_capacity_fraction(site: SiteConfig, spec: SubsystemSpec) -> float:
    mode = spec.capacity_impact_mode
    if mode == "per_pcs":
        return 1.0 / max(1, site.n_pcs_units)
    if mode == "per_enclosure":
        return 1.0 / max(1, site.n_enclosures)
    if mode == "per_rack":
        return 1.0 / max(1, site.n_enclosures * 4)
    if mode == "per_feeder":
        return 1.0 / max(1, site.n_mv_feeders)
    if mode == "full_site":
        return 1.0
    raise ValueError(f"Unsupported capacity_impact_mode: {mode}")


def _poisson_sample(lam: float, rng: random.Random) -> int:
    """Knuth / normal-approx exact Poisson sampler using stdlib RNG."""
    if lam <= 0.0:
        return 0
    if lam < 30.0:
        l_thresh = math.exp(-lam)
        k = 0
        p = 1.0
        while p > l_thresh:
            k += 1
            p *= rng.random()
        return k - 1
    # Normal approximation with continuity correction for large lambda
    val = int(round(rng.gauss(lam, math.sqrt(lam))))
    return max(0, val)


def annual_expected_failures_for_subsystem(
    site: SiteConfig,
    spec: SubsystemSpec,
    region: RegionConfig,
    year_index: int,
    horizon_years: int,
) -> float:
    """Compute expected fault count in operating year y (1-indexed) under a Weibull wear-out hazard.

    Normalized so the time-average hazard over the horizon equals annual_hazard_base * climate_mult,
    while shape beta > 1 concentrates failures progressively toward later years (aging / wear-out).
    """
    n_units = site.unit_count_for(spec.name)
    climate_mult = region.climate_thermal_stress_factor if spec.climate_sensitive else 1.0
    beta = spec.weibull_shape
    t0 = float(year_index - 1)
    t1 = float(year_index)
    t_h = float(horizon_years)
    # Cumulative hazard H(t) = (annual_hazard_base * climate_mult * T) * (t / T)^beta
    # => mean annual hazard over [0, T] equals annual_hazard_base * climate_mult exactly.
    delta_h = ((t1 / t_h) ** beta - (t0 / t_h) ** beta) * t_h
    return n_units * spec.annual_hazard_base * climate_mult * delta_h


def generate_fleet_faults(
    cluster: FleetClusterConfig,
    region: RegionConfig,
    scenario: ScenarioConfig,
    rng: random.Random,
) -> List[FaultEvent]:
    """Generate chronologically sorted stochastic fault events across all sites and years."""
    events: List[FaultEvent] = []
    next_id = 1
    horizon = scenario.horizon_years

    for year in range(1, horizon + 1):
        year_start_hr = (year - 1) * HOURS_PER_YEAR
        for site in cluster.sites:
            for spec in scenario.subsystems.values():
                lam = annual_expected_failures_for_subsystem(
                    site=site,
                    spec=spec,
                    region=region,
                    year_index=year,
                    horizon_years=horizon,
                )
                count = _poisson_sample(lam, rng)
                if count == 0:
                    continue
                cap_frac = compute_capacity_fraction(site, spec)
                mw_at_risk = cap_frac * site.rated_power_mw
                for _ in range(count):
                    occ_hr = year_start_hr + rng.random() * HOURS_PER_YEAR
                    remote_ok = rng.random() < spec.remote_reset_prob
                    events.append(
                        FaultEvent(
                            event_id=next_id,
                            occurrence_hour=occ_hr,
                            year_index=year,
                            site_id=site.site_id,
                            subsystem_name=spec.name,
                            capacity_fraction=cap_frac,
                            mw_at_risk=mw_at_risk,
                            remote_resolvable=remote_ok,
                            triage_hours=spec.triage_hours,
                            wrench_hours=spec.wrench_hours,
                            tech_tier=spec.tech_tier,
                            part_unit_cost_usd=spec.part_unit_cost_usd,
                        )
                    )
                    next_id += 1

    events.sort(key=lambda e: (e.occurrence_hour, e.event_id))
    return events
