"""Seeded Monte Carlo simulation runner and quantile aggregation."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List

from .financials import FinancialSummary, compute_financial_summary
from .operations import simulate_fleet_operations
from .schemas import FleetClusterConfig, RegionConfig, ScenarioConfig


@dataclass(frozen=True)
class MonteCarloSummary:
    cluster_name: str
    region_id: str
    horizon_years: int
    n_replications: int
    mean_npv_usd_per_kwh: float
    p10_npv_usd_per_kwh: float
    p50_npv_usd_per_kwh: float
    p90_npv_usd_per_kwh: float
    mean_levelized_usd_per_kw_yr: float
    mean_service_share_pct: float
    mean_availability: float
    mean_ld_npv_usd_per_kwh: float
    p90_ld_npv_usd_per_kwh: float
    severe_breach_prob: float
    mean_field_utilization_pct: float
    mean_triage_hr_per_roll: float
    mean_queue_hr_per_roll: float
    mean_travel_hr_per_roll: float
    mean_parts_hr_per_roll: float
    mean_wrench_hr_per_roll: float
    mean_oem_stockout_rate_pct: float
    mean_annual_truck_rolls: float
    mean_pm_completion_pct: float
    min_pm_completion_pct: float
    mean_breakdown_usd_per_kwh: Dict[str, float]
    nrel_atb_fom_usd_per_kw_yr: float
    pnnl_routine_fom_usd_per_kw_yr: float


def _quantile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def run_single_replication(
    cluster: FleetClusterConfig,
    region: RegionConfig,
    scenario: ScenarioConfig,
    seed: int,
) -> FinancialSummary:
    rng = random.Random(seed)
    annual_ops, carrying_cost_yr = simulate_fleet_operations(
        cluster=cluster,
        region=region,
        scenario=scenario,
        rng=rng,
    )
    return compute_financial_summary(
        cluster=cluster,
        region=region,
        scenario=scenario,
        annual_ops=annual_ops,
        annual_spares_carrying_usd=carrying_cost_yr,
    )


def run_monte_carlo(
    cluster: FleetClusterConfig,
    region: RegionConfig,
    scenario: ScenarioConfig,
    n_replications: int = 50,
    base_seed: int = 42,
) -> MonteCarloSummary:
    results: List[FinancialSummary] = [
        run_single_replication(
            cluster=cluster,
            region=region,
            scenario=scenario,
            seed=base_seed + i,
        )
        for i in range(n_replications)
    ]

    npv_kwh = sorted(r.npv_usd_per_kwh for r in results)
    ld_kwh = sorted(r.total_expected_ld_npv_usd_per_kwh for r in results)
    n = max(1, len(results))

    keys = list(results[0].npv_breakdown_usd_per_kwh.keys())
    mean_breakdown = {
        k: sum(r.npv_breakdown_usd_per_kwh[k] for r in results) / n
        for k in keys
    }

    return MonteCarloSummary(
        cluster_name=cluster.cluster_name,
        region_id=region.region_id,
        horizon_years=scenario.horizon_years,
        n_replications=n_replications,
        mean_npv_usd_per_kwh=sum(npv_kwh) / n,
        p10_npv_usd_per_kwh=_quantile(npv_kwh, 0.10),
        p50_npv_usd_per_kwh=_quantile(npv_kwh, 0.50),
        p90_npv_usd_per_kwh=_quantile(npv_kwh, 0.90),
        mean_levelized_usd_per_kw_yr=sum(r.levelized_usd_per_kw_yr for r in results) / n,
        mean_service_share_pct=sum(r.service_share_of_burdened_price_pct for r in results) / n,
        mean_availability=sum(r.mean_fleet_availability for r in results) / n,
        mean_ld_npv_usd_per_kwh=sum(ld_kwh) / n,
        p90_ld_npv_usd_per_kwh=_quantile(ld_kwh, 0.90),
        severe_breach_prob=sum(1.0 for r in results if r.any_severe_breach) / n,
        mean_field_utilization_pct=sum(r.field_tech_utilization_pct for r in results) / n,
        mean_triage_hr_per_roll=sum(r.mean_triage_hr_per_roll for r in results) / n,
        mean_queue_hr_per_roll=sum(r.mean_queue_hr_per_roll for r in results) / n,
        mean_travel_hr_per_roll=sum(r.mean_travel_hr_per_roll for r in results) / n,
        mean_parts_hr_per_roll=sum(r.mean_parts_hr_per_roll for r in results) / n,
        mean_wrench_hr_per_roll=sum(r.mean_wrench_hr_per_roll for r in results) / n,
        mean_oem_stockout_rate_pct=sum(r.oem_stockout_rate_pct for r in results) / n,
        mean_annual_truck_rolls=sum(r.annual_truck_rolls for r in results) / n,
        mean_pm_completion_pct=sum(r.pm_completion_pct for r in results) / n,
        min_pm_completion_pct=min(r.pm_completion_pct for r in results),
        mean_breakdown_usd_per_kwh=mean_breakdown,
        nrel_atb_fom_usd_per_kw_yr=scenario.financials.nrel_atb_fom_usd_per_kw_yr,
        pnnl_routine_fom_usd_per_kw_yr=scenario.financials.pnnl_routine_fom_usd_per_kw_yr,
    )


def paired_crn_npv_diff(
    cluster_a: FleetClusterConfig,
    region_a: RegionConfig,
    scenario_a: ScenarioConfig,
    cluster_b: FleetClusterConfig,
    region_b: RegionConfig,
    scenario_b: ScenarioConfig,
    n_replications: int = 30,
    base_seed: int = 400,
) -> Dict[str, float]:
    """Compute paired common-random-number difference (A - B) in NPV $/kWh with 95% CI."""
    diffs = [
        run_single_replication(cluster_a, region_a, scenario_a, seed=base_seed + i).npv_usd_per_kwh
        - run_single_replication(cluster_b, region_b, scenario_b, seed=base_seed + i).npv_usd_per_kwh
        for i in range(n_replications)
    ]
    n = max(1, len(diffs))
    mean_d = sum(diffs) / n
    if n > 1:
        var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
        se_d = math.sqrt(var_d / n)
    else:
        se_d = 0.0
    # Conservative t-multiplier (~2.04 for df=29, 1.96 for large n)
    t_crit = 2.045 if n <= 35 else 1.96
    return {
        "mean_diff_usd_per_kwh": round(mean_d, 4),
        "ci95_halfwidth_usd_per_kwh": round(t_crit * se_d, 4),
        "ci95_low": round(mean_d - t_crit * se_d, 4),
        "ci95_high": round(mean_d + t_crit * se_d, 4),
        "n_replications": n,
    }
