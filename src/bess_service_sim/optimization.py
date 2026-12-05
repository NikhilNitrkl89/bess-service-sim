"""Phase 3 Optimization Frontier Sweeps: Staffing, Spare-Parts Policies, Dispatch Rules & LD Modes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Sequence

from .runner import MonteCarloSummary, run_monte_carlo
from .schemas import FleetClusterConfig, RegionConfig, ScenarioConfig, SparesPolicyConfig


@dataclass(frozen=True)
class StaffingFrontierPoint:
    n_field_techs: int
    n_hv_techs: int
    mean_npv_usd_per_kwh: float
    p90_npv_usd_per_kwh: float
    fixed_service_usd_per_kwh: float  # Total NPV minus LD payout
    expected_ld_usd_per_kwh: float
    p90_ld_usd_per_kwh: float
    mean_availability_pct: float
    severe_breach_prob: float
    field_utilization_pct: float
    mean_queue_hr_per_roll: float
    mean_parts_hr_per_roll: float
    pm_completion_pct: float
    summary: MonteCarloSummary


@dataclass(frozen=True)
class SparesPolicyComparisonRow:
    policy_name: str
    description: str
    mean_npv_usd_per_kwh: float
    p90_npv_usd_per_kwh: float
    carrying_usd_per_kwh: float
    parts_and_freight_usd_per_kwh: float
    expected_ld_usd_per_kwh: float
    p90_ld_usd_per_kwh: float
    mean_availability_pct: float
    severe_breach_prob: float
    oem_stockout_rate_pct: float
    mean_parts_hr_per_roll: float
    pm_completion_pct: float


@dataclass(frozen=True)
class DispatchPolicyRow:
    dispatch_policy: str
    ld_mode: str
    mean_npv_usd_per_kwh: float
    expected_ld_usd_per_kwh: float
    p90_ld_usd_per_kwh: float
    mean_availability_pct: float
    severe_breach_prob: float
    mean_queue_hr_per_roll: float
    pm_completion_pct: float


def sweep_staffing_frontier(
    cluster: FleetClusterConfig,
    region: RegionConfig,
    scenario: ScenarioConfig,
    field_tech_counts: Sequence[int],
    n_hv_techs: int | None = None,
    n_replications: int = 30,
    base_seed: int = 300,
) -> List[StaffingFrontierPoint]:
    """Sweep regional field technician headcount to map Fixed Spend vs. Expected/P90 LD Payout."""
    hv_count = cluster.n_hv_techs if n_hv_techs is None else n_hv_techs
    points: List[StaffingFrontierPoint] = []
    for n_f in field_tech_counts:
        c_mod = replace(cluster, n_field_techs=n_f, n_hv_techs=hv_count)
        mc = run_monte_carlo(c_mod, region, scenario, n_replications=n_replications, base_seed=base_seed)
        fixed_ex_ld = mc.mean_npv_usd_per_kwh - mc.mean_ld_npv_usd_per_kwh
        points.append(
            StaffingFrontierPoint(
                n_field_techs=n_f,
                n_hv_techs=hv_count,
                mean_npv_usd_per_kwh=mc.mean_npv_usd_per_kwh,
                p90_npv_usd_per_kwh=mc.p90_npv_usd_per_kwh,
                fixed_service_usd_per_kwh=fixed_ex_ld,
                expected_ld_usd_per_kwh=mc.mean_ld_npv_usd_per_kwh,
                p90_ld_usd_per_kwh=mc.p90_ld_npv_usd_per_kwh,
                mean_availability_pct=mc.mean_availability * 100.0,
                severe_breach_prob=mc.severe_breach_prob,
                field_utilization_pct=mc.mean_field_utilization_pct,
                mean_queue_hr_per_roll=mc.mean_queue_hr_per_roll,
                mean_parts_hr_per_roll=mc.mean_parts_hr_per_roll,
                pm_completion_pct=mc.mean_pm_completion_pct,
                summary=mc,
            )
        )
    return points


def build_standard_spares_policies(base: SparesPolicyConfig, n_sites: int) -> List[tuple[str, str, SparesPolicyConfig]]:
    """Construct four canonical sparing architectures for rigorous A/B comparison."""
    zero_site = {k: 0.0 for k in base.site_stock_pct_of_units}
    zero_hub = {k: 0 for k in base.hub_stock_units}

    # 1. Zero Spares (JIT OEM order on every fault)
    jit_policy = replace(base, site_stock_pct_of_units=zero_site, hub_stock_units=zero_hub)

    # 2. Hub-Only Pooled Spares (centralized regional warehouse, zero on-site connex)
    hub_only_stock: Dict[str, int] = {}
    for k, v in base.hub_stock_units.items():
        if k == "site_controller":
            hub_only_stock[k] = max(2, min(n_sites, 4))
        elif k == "main_transformer":
            hub_only_stock[k] = 0
        else:
            hub_only_stock[k] = max(1, int(round(v * max(1.0, n_sites / 4.0))))
    hub_only_policy = replace(base, site_stock_pct_of_units=zero_site, hub_stock_units=hub_only_stock)

    # 3. Two-Echelon Hybrid (Site critical spares + regional hub pool — baseline)
    scaled_hub: Dict[str, int] = {
        k: (0 if k == "main_transformer" else max(1, int(round(v * max(1.0, n_sites / 5.0)))))
        for k, v in base.hub_stock_units.items()
    }
    two_echelon_policy = replace(base, hub_stock_units=scaled_hub)

    # 4. Heavy Standalone On-Site Spares (2x on-site spares per site, no regional hub pooling)
    heavy_site = {
        k: (0.0 if k in ("mv_feeder", "main_transformer") else min(2.0, v * 2.0))
        for k, v in base.site_stock_pct_of_units.items()
    }
    heavy_site_policy = replace(base, site_stock_pct_of_units=heavy_site, hub_stock_units=zero_hub)

    return [
        ("Zero_Spares_JIT", "No local stock; every fault waits on OEM shipment", jit_policy),
        ("Hub_Only_Pooled", "Centralized regional hub pool; zero on-site spares", hub_only_policy),
        ("Two_Echelon_Hybrid", "Critical on-site spares + shared regional hub pool", two_echelon_policy),
        ("Heavy_OnSite_NoPool", "2x on-site spares per site; no regional hub pooling", heavy_site_policy),
    ]


def compare_spares_policies(
    cluster: FleetClusterConfig,
    region: RegionConfig,
    scenario: ScenarioConfig,
    n_replications: int = 30,
    base_seed: int = 400,
) -> List[SparesPolicyComparisonRow]:
    policies = build_standard_spares_policies(scenario.spares_policy, n_sites=len(cluster.sites))
    rows: List[SparesPolicyComparisonRow] = []
    for name, desc, sp_cfg in policies:
        s_mod = replace(scenario, spares_policy=sp_cfg)
        mc = run_monte_carlo(cluster, region, s_mod, n_replications=n_replications, base_seed=base_seed)
        rows.append(
            SparesPolicyComparisonRow(
                policy_name=name,
                description=desc,
                mean_npv_usd_per_kwh=mc.mean_npv_usd_per_kwh,
                p90_npv_usd_per_kwh=mc.p90_npv_usd_per_kwh,
                carrying_usd_per_kwh=mc.mean_breakdown_usd_per_kwh["spares_carrying"],
                parts_and_freight_usd_per_kwh=mc.mean_breakdown_usd_per_kwh["cm_parts_freight"],
                expected_ld_usd_per_kwh=mc.mean_ld_npv_usd_per_kwh,
                p90_ld_usd_per_kwh=mc.p90_ld_npv_usd_per_kwh,
                mean_availability_pct=mc.mean_availability * 100.0,
                severe_breach_prob=mc.severe_breach_prob,
                oem_stockout_rate_pct=mc.mean_oem_stockout_rate_pct,
                mean_parts_hr_per_roll=mc.mean_parts_hr_per_roll,
                pm_completion_pct=mc.mean_pm_completion_pct,
            )
        )
    return rows


def compare_dispatch_and_ld_modes(
    cluster: FleetClusterConfig,
    region: RegionConfig,
    scenario: ScenarioConfig,
    n_replications: int = 30,
    base_seed: int = 500,
    mode_b_cap_pct_of_fee: float | None = None,
) -> List[DispatchPolicyRow]:
    """Compare FIFO vs. MW-Weighted vs. LD-Risk-Aware dispatch across Mode A and Mode B LDs.

    Mode A uses `scenario.contract` as given. If `mode_b_cap_pct_of_fee` is set, Mode B (LTSA fee multiplier)
    uses that annual LD cap instead of the scenario's cap.
    """
    rows: List[DispatchPolicyRow] = []
    for ld_mode in ("revenue_exposure", "ltsa_fee_multiplier"):
        cap = scenario.contract.annual_ld_cap_pct_of_fee
        if ld_mode == "ltsa_fee_multiplier" and mode_b_cap_pct_of_fee is not None:
            cap = mode_b_cap_pct_of_fee
        for policy in ("fifo", "mw_weighted", "ld_risk_aware"):
            s_mod = replace(
                scenario,
                contract=replace(
                    scenario.contract, ld_mode=ld_mode, dispatch_policy=policy, annual_ld_cap_pct_of_fee=cap
                ),
            )
            mc = run_monte_carlo(cluster, region, s_mod, n_replications=n_replications, base_seed=base_seed)
            rows.append(
                DispatchPolicyRow(
                    dispatch_policy=policy,
                    ld_mode=ld_mode,
                    mean_npv_usd_per_kwh=mc.mean_npv_usd_per_kwh,
                    expected_ld_usd_per_kwh=mc.mean_ld_npv_usd_per_kwh,
                    p90_ld_usd_per_kwh=mc.p90_ld_npv_usd_per_kwh,
                    mean_availability_pct=mc.mean_availability * 100.0,
                    severe_breach_prob=mc.severe_breach_prob,
                    mean_queue_hr_per_roll=mc.mean_queue_hr_per_roll,
                    pm_completion_pct=mc.mean_pm_completion_pct,
                )
            )
    return rows
