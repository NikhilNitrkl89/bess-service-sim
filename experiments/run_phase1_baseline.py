"""Phase 1 Baseline Runner: TX vs. CA, N=1 vs. N=5 Cluster, 500 MWh Check, NREL/PNNL Parity & Tornado."""

from __future__ import annotations

from pathlib import Path

from bess_service_sim.runner import MonteCarloSummary, run_monte_carlo
from bess_service_sim.schemas import FleetClusterConfig, SiteConfig, load_configs
from bess_service_sim.sensitivity import run_tornado_sensitivity

ROOT = Path(__file__).resolve().parents[1]
TX_CFG = ROOT / "configs" / "region_ercot_tx.json"
CA_CFG = ROOT / "configs" / "region_caiso_ca.json"
BASE_CFG = ROOT / "configs" / "baseline_bess_15yr.json"


def print_summary(mc: MonteCarloSummary) -> None:
    print(f"\n=== {mc.cluster_name} | {mc.region_id} | {mc.horizon_years}-Yr ({mc.n_replications} MC runs) ===")
    print(
        f"  15-Yr NPV Service Cost:   ${mc.mean_npv_usd_per_kwh:6.2f} / kWh "
        f"(P10: ${mc.p10_npv_usd_per_kwh:.2f}, P50: ${mc.p50_npv_usd_per_kwh:.2f}, P90: ${mc.p90_npv_usd_per_kwh:.2f})"
    )
    print(
        f"  Levelized Annual Service: ${mc.mean_levelized_usd_per_kw_yr:6.2f} / kW-yr "
        f"[PNNL 10 MW FOM ref (incl. 10-yr refurb.): ${mc.pnnl_routine_fom_usd_per_kw_yr:.2f} | NREL ATB w/ aug ref: ${mc.nrel_atb_fom_usd_per_kw_yr:.2f}]"
    )
    print(f"  Share of Burdened Price (@ $200/kWh CAPEX): {mc.mean_service_share_pct:5.2f}%")
    print(
        f"  Mean Availability: {mc.mean_availability * 100.0:6.3f}% | "
        f"Expected LD: ${mc.mean_ld_npv_usd_per_kwh:.2f}/kWh (P90 LD: ${mc.p90_ld_npv_usd_per_kwh:.2f}/kWh) | "
        f"Field Tech Util: {mc.mean_field_utilization_pct:.1f}%"
    )
    print("  NPV Cost Stack ($/kWh):")
    for k, v in sorted(mc.mean_breakdown_usd_per_kwh.items(), key=lambda kv: kv[1], reverse=True):
        if v > 0.001:
            pct = 100.0 * v / max(1e-9, mc.mean_npv_usd_per_kwh)
            print(f"    - {k:20s}: ${v:6.2f}/kWh ({pct:5.1f}%)")


def main() -> None:
    tx_region, scenario = load_configs(TX_CFG, BASE_CFG)
    ca_region, _ = load_configs(CA_CFG, BASE_CFG)

    # 1. Standalone single site (N=1, 100 MW / 400 MWh, 60 mi from depot)
    site_400 = SiteConfig.from_template("SITE_01", scenario.site_template, distance_from_hub_miles=60.0)
    n1_cluster = FleetClusterConfig("Standalone N=1 (400 MWh)", [site_400], n_field_techs=2, n_hv_techs=1)

    # 2. Modern 500 MWh standalone site (scale_factor = 1.25)
    site_500 = SiteConfig.from_template("SITE_500", scenario.site_template, distance_from_hub_miles=60.0, scale_factor=1.25)
    n1_500 = FleetClusterConfig("Standalone N=1 (500 MWh)", [site_500], n_field_techs=2, n_hv_techs=1)

    # 3. Regional cluster (N=5 x 400 MWh = 2,000 MWh sharing 5 field techs + 1 HV tech)
    sites_5 = [
        SiteConfig.from_template(f"SITE_{i:02d}", scenario.site_template, distance_from_hub_miles=25.0 + 18.0 * (i - 1))
        for i in range(1, 6)
    ]
    n5_cluster = FleetClusterConfig("Regional Cluster N=5 (2,000 MWh)", sites_5, n_field_techs=5, n_hv_techs=1)

    for cluster, reg in [
        (n1_cluster, tx_region),
        (n1_cluster, ca_region),
        (n1_500, tx_region),
        (n5_cluster, tx_region),
        (n5_cluster, ca_region),
    ]:
        mc = run_monte_carlo(cluster, reg, scenario, n_replications=50, base_seed=42)
        print_summary(mc)

    print("\n=== Tornado Sensitivity Analysis: Regional Cluster N=5 (Texas ERCOT) ===")
    rows = run_tornado_sensitivity(n5_cluster, tx_region, scenario, n_replications=30, base_seed=100)
    print(f"  {'Parameter':34s} | {'Low':>9s} | {'High':>9s} | {'Swing $/kWh':>11s}")
    print("  " + "-" * 72)
    for row in rows:
        print(
            f"  {row.parameter_label:34s} | "
            f"${row.low_usd_per_kwh:7.2f}  | "
            f"${row.high_usd_per_kwh:7.2f}  | "
            f"${row.swing_usd_per_kwh:9.2f}"
        )


if __name__ == "__main__":
    main()
