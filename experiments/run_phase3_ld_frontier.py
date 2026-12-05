"""Phase 3 Analysis: Staffing Frontier, Spare-Parts Policies, Dispatch Rules & Availability LD Tradeoffs."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List

from bess_service_sim.geospatial import (
    cluster_plants_into_hubs,
    hub_to_fleet_cluster_config,
    load_eia860m_operating_bess,
)
from bess_service_sim.optimization import (
    build_standard_spares_policies,
    compare_dispatch_and_ld_modes,
    compare_spares_policies,
    sweep_staffing_frontier,
)
from bess_service_sim.runner import paired_crn_npv_diff
from bess_service_sim.schemas import FleetClusterConfig, SiteConfig, load_configs

ROOT = Path(__file__).resolve().parents[1]
EIA_XLSX = ROOT / "data" / "eia860m" / "october_generator2026.xlsx"
TX_CFG = ROOT / "configs" / "region_ercot_tx.json"
CA_CFG = ROOT / "configs" / "region_caiso_ca.json"
BASE_CFG = ROOT / "configs" / "baseline_bess_15yr.json"
OUT_DIR = ROOT / "outputs"


def main() -> None:
    tx_region, scenario = load_configs(TX_CFG, BASE_CFG)
    ca_region, _ = load_configs(CA_CFG, BASE_CFG)

    # Uncapped revenue-exposure stress check vs capped standard LTSA
    uncapped_contract = replace(scenario.contract, annual_ld_cap_pct_of_fee=0.0)
    scenario_uncapped = replace(scenario, contract=uncapped_contract)

    # -------------------------------------------------------------------------
    # Experiment 3A: Real EIA-860M ERCOT Hub #1 (Houston/Brazoria ~41 sites, 8.97 GWh)
    # Staffing Frontier: Sweep field technicians from severely lean -> overstaffed
    # -------------------------------------------------------------------------
    all_plants = load_eia860m_operating_bess(EIA_XLSX, min_mw=10.0)
    ercot_plants = [p for p in all_plants if p.balancing_authority == "ERCO" or p.state == "TX"]
    ercot_hub_0 = cluster_plants_into_hubs(ercot_plants, n_hubs=4)[0]
    ercot_fleet = hub_to_fleet_cluster_config(
        hub=ercot_hub_0,
        template=scenario.site_template,
        n_field_techs=10,
        n_hv_techs=3,
        cluster_name=f"ERCOT_RealHub1 ({len(ercot_hub_0.plants)} sites, {ercot_hub_0.total_mwh/1000:.2f} GWh)",
    )

    print(f"\n=== EXP 3A (Part 1): Staffing vs. LD Frontier — Real EIA ERCOT Hub #1 ({len(ercot_hub_0.plants)} sites, {ercot_hub_0.total_mwh/1000:.2f} GWh) ===")
    print("  [Standard Capped Revenue-Exposure LD (25% Annual Fee Cap)]")
    tech_grid_hub = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 20]
    pts_capped = sweep_staffing_frontier(
        ercot_fleet, tx_region, scenario, field_tech_counts=tech_grid_hub, n_hv_techs=3, n_replications=25, base_seed=300
    )
    print(
        f"  {'Techs':>5s} | {'Total $/kWh':>11s} | {'Fixed $/kWh':>11s} | {'Exp LD':>7s} | {'P90 LD':>7s} | "
        f"{'Avail %':>7s} | {'Breach%':>7s} | {'Util %':>6s} | {'Queue hr':>8s} | {'PM done':>7s}"
    )
    print("  " + "-" * 104)
    for p in pts_capped:
        print(
            f"  {p.n_field_techs:5d} | ${p.mean_npv_usd_per_kwh:10.2f} | ${p.fixed_service_usd_per_kwh:10.2f} | "
            f"${p.expected_ld_usd_per_kwh:6.2f} | ${p.p90_ld_usd_per_kwh:6.2f} | "
            f"{p.mean_availability_pct:6.2f}% | {p.severe_breach_prob*100:6.1f}% | "
            f"{p.field_utilization_pct:5.1f}% | {p.mean_queue_hr_per_roll:8.1f} | {p.pm_completion_pct:6.1f}%"
        )
    best_capped = min(pts_capped, key=lambda x: x.mean_npv_usd_per_kwh)
    print(f"  --> Minimum-Cost Headcount (Capped LD): {best_capped.n_field_techs} field techs @ ${best_capped.mean_npv_usd_per_kwh:.2f}/kWh (Avail {best_capped.mean_availability_pct:.2f}%)")

    print("\n  [Uncapped Merchant Revenue-Exposure LD ($35/MWh shortfall, no annual cap)]")
    pts_uncapped = sweep_staffing_frontier(
        ercot_fleet, tx_region, scenario_uncapped, field_tech_counts=tech_grid_hub, n_hv_techs=3, n_replications=25, base_seed=300
    )
    print(
        f"  {'Techs':>5s} | {'Total $/kWh':>11s} | {'Fixed $/kWh':>11s} | {'Exp LD':>7s} | {'P90 LD':>7s} | "
        f"{'Avail %':>7s} | {'Breach%':>7s} | {'Util %':>6s} | {'Queue hr':>8s} | {'PM done':>7s}"
    )
    print("  " + "-" * 104)
    for p in pts_uncapped:
        print(
            f"  {p.n_field_techs:5d} | ${p.mean_npv_usd_per_kwh:10.2f} | ${p.fixed_service_usd_per_kwh:10.2f} | "
            f"${p.expected_ld_usd_per_kwh:6.2f} | ${p.p90_ld_usd_per_kwh:6.2f} | "
            f"{p.mean_availability_pct:6.2f}% | {p.severe_breach_prob*100:6.1f}% | "
            f"{p.field_utilization_pct:5.1f}% | {p.mean_queue_hr_per_roll:8.1f} | {p.pm_completion_pct:6.1f}%"
        )
    best_uncapped = min(pts_uncapped, key=lambda x: x.mean_npv_usd_per_kwh)
    print(f"  --> Minimum-Cost Headcount (Uncapped LD): {best_uncapped.n_field_techs} field techs @ ${best_uncapped.mean_npv_usd_per_kwh:.2f}/kWh (Avail {best_uncapped.mean_availability_pct:.2f}%)")

    # Paired CRN 95% CIs: cheapest headcount vs every other headcount within $0.50/kWh of it (flat-valley check)
    def _staffing_valley_cis(points, scen) -> Dict[str, Any]:
        best = min(points, key=lambda x: x.mean_npv_usd_per_kwh)
        out: Dict[str, Any] = {"best_n_field_techs": best.n_field_techs, "comparisons": {}}
        for p in points:
            if p.n_field_techs == best.n_field_techs or p.mean_npv_usd_per_kwh - best.mean_npv_usd_per_kwh > 0.50:
                continue
            ci = paired_crn_npv_diff(
                replace(ercot_fleet, n_field_techs=p.n_field_techs, n_hv_techs=3), tx_region, scen,
                replace(ercot_fleet, n_field_techs=best.n_field_techs, n_hv_techs=3), tx_region, scen,
                n_replications=25, base_seed=300,
            )
            out["comparisons"][f"n{p.n_field_techs}_minus_n{best.n_field_techs}"] = ci
        return out

    staffing_cis_capped = _staffing_valley_cis(pts_capped, scenario)
    staffing_cis_uncapped = _staffing_valley_cis(pts_uncapped, scenario_uncapped)
    print("\n  Paired CRN 95% CIs vs cheapest headcount (capped):", staffing_cis_capped)
    print("  Paired CRN 95% CIs vs cheapest headcount (uncapped):", staffing_cis_uncapped)

    # -------------------------------------------------------------------------
    # Experiment 3B: Spare-Parts Inventory Policy Comparison (Stylized N=5 2,000 MWh Cluster)
    # Compare Zero Spares JIT vs Hub-Only Pooled vs Two-Echelon Hybrid vs Heavy On-Site
    # -------------------------------------------------------------------------
    sites_5 = [
        SiteConfig.from_template(f"SITE_{i:02d}", scenario.site_template, distance_from_hub_miles=25.0 + 18.0 * (i - 1))
        for i in range(1, 6)
    ]
    n5_cluster = FleetClusterConfig("Regional_N5_2000MWh", sites_5, n_field_techs=4, n_hv_techs=1)

    print("\n=== EXP 3B: Spare-Parts Inventory Policies — N=5 Cluster (2,000 MWh, Texas ERCOT, Uncapped Merchant LD) ===")
    spares_rows = compare_spares_policies(n5_cluster, tx_region, scenario_uncapped, n_replications=40, base_seed=400)
    print(
        f"  {'Policy':20s} | {'Total $/kWh':>11s} | {'Carry':>6s} | {'Parts':>6s} | {'Exp LD':>7s} | {'P90 LD':>7s} | "
        f"{'Avail %':>7s} | {'Stockout%':>9s} | {'Parts hr':>8s}"
    )
    print("  " + "-" * 102)
    for r in spares_rows:
        print(
            f"  {r.policy_name:20s} | ${r.mean_npv_usd_per_kwh:10.2f} | ${r.carrying_usd_per_kwh:5.2f} | "
            f"${r.parts_and_freight_usd_per_kwh:5.2f} | ${r.expected_ld_usd_per_kwh:6.2f} | ${r.p90_ld_usd_per_kwh:6.2f} | "
            f"{r.mean_availability_pct:6.2f}% | {r.oem_stockout_rate_pct:8.1f}% | {r.mean_parts_hr_per_roll:8.1f}"
        )

    print("\n=== EXP 3B (CAISO): Spare-Parts Inventory Policies — N=5 Cluster (2,000 MWh, California CAISO, Uncapped Merchant LD) ===")
    spares_rows_ca = compare_spares_policies(n5_cluster, ca_region, scenario_uncapped, n_replications=40, base_seed=400)
    for r in spares_rows_ca:
        print(
            f"  {r.policy_name:20s} | ${r.mean_npv_usd_per_kwh:10.2f} | Carry ${r.carrying_usd_per_kwh:4.2f} | "
            f"Exp LD ${r.expected_ld_usd_per_kwh:5.2f} (P90 ${r.p90_ld_usd_per_kwh:5.2f}) | "
            f"Avail {r.mean_availability_pct:6.2f}% | Stockout {r.oem_stockout_rate_pct:5.1f}%"
        )

    # -------------------------------------------------------------------------
    # Experiment 3C: Dispatch Priority Policy Value (FIFO vs MW-Weighted vs LD-Risk-Aware)
    # Tested under lean but viable staffing on the real ERCOT Hub (5 field / 2 HV techs on 41 sites; the Exp 3A
    # cost minimum is 7 field techs, and 4 field techs is past the staffing cliff) where queue contention is active.
    # Mode A = uncapped merchant revenue exposure; Mode B = LTSA fee multiplier with the standard 25% annual cap.
    # -------------------------------------------------------------------------
    lean_ercot_fleet = replace(ercot_fleet, n_field_techs=5, n_hv_techs=2)
    print("\n=== EXP 3C: Dispatch Policy Value Under Lean Staffing (5 Field / 2 HV Techs on 41-Site Real ERCOT Hub) ===")
    disp_rows = compare_dispatch_and_ld_modes(
        lean_ercot_fleet, tx_region, scenario_uncapped, n_replications=30, base_seed=500,
        mode_b_cap_pct_of_fee=scenario.contract.annual_ld_cap_pct_of_fee,
    )
    print(
        f"  {'LD Mode':20s} | {'Dispatch Policy':16s} | {'Total $/kWh':>11s} | {'Exp LD':>7s} | {'P90 LD':>7s} | "
        f"{'Avail %':>7s} | {'Breach%':>7s} | {'Queue hr':>8s} | {'PM done':>7s}"
    )
    print("  " + "-" * 108)
    for d in disp_rows:
        print(
            f"  {d.ld_mode:20s} | {d.dispatch_policy:16s} | ${d.mean_npv_usd_per_kwh:10.2f} | "
            f"${d.expected_ld_usd_per_kwh:6.2f} | ${d.p90_ld_usd_per_kwh:6.2f} | "
            f"{d.mean_availability_pct:6.2f}% | {d.severe_breach_prob*100:6.1f}% | {d.mean_queue_hr_per_roll:8.1f} | "
            f"{d.pm_completion_pct:6.1f}%"
        )

    # Paired CRN 95% CIs on key Phase 3 comparisons
    sp_map = {name: cfg for name, _, cfg in build_standard_spares_policies(scenario_uncapped.spares_policy, n_sites=5)}
    ci_spares_hub_vs_jit_tx = paired_crn_npv_diff(
        n5_cluster, tx_region, replace(scenario_uncapped, spares_policy=sp_map["Hub_Only_Pooled"]),
        n5_cluster, tx_region, replace(scenario_uncapped, spares_policy=sp_map["Zero_Spares_JIT"]),
        n_replications=40, base_seed=400,
    )
    ci_spares_hub_vs_hybrid_tx = paired_crn_npv_diff(
        n5_cluster, tx_region, replace(scenario_uncapped, spares_policy=sp_map["Hub_Only_Pooled"]),
        n5_cluster, tx_region, replace(scenario_uncapped, spares_policy=sp_map["Two_Echelon_Hybrid"]),
        n_replications=40, base_seed=400,
    )
    ci_disp_mw_vs_fifo = paired_crn_npv_diff(
        lean_ercot_fleet, tx_region, replace(scenario_uncapped, contract=replace(scenario_uncapped.contract, dispatch_policy="mw_weighted")),
        lean_ercot_fleet, tx_region, replace(scenario_uncapped, contract=replace(scenario_uncapped.contract, dispatch_policy="fifo")),
        n_replications=30, base_seed=500,
    )
    ci_disp_ld_vs_mw = paired_crn_npv_diff(
        lean_ercot_fleet, tx_region, replace(scenario_uncapped, contract=replace(scenario_uncapped.contract, dispatch_policy="ld_risk_aware")),
        lean_ercot_fleet, tx_region, replace(scenario_uncapped, contract=replace(scenario_uncapped.contract, dispatch_policy="mw_weighted")),
        n_replications=30, base_seed=500,
    )
    print("\n=== Paired CRN 95% CIs (Phase 3) ===")
    print("  TX Hub-Only vs Zero-Spares JIT:", ci_spares_hub_vs_jit_tx)
    print("  TX Hub-Only vs Two-Echelon Hybrid:", ci_spares_hub_vs_hybrid_tx)
    print("  Lean ERCOT Hub MW-Weighted vs FIFO:", ci_disp_mw_vs_fifo)
    print("  Lean ERCOT Hub LD-Risk-Aware vs MW-Weighted:", ci_disp_ld_vs_mw)

    # Save structured JSON artifact for plotting and paper tables
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "phase3_ld_frontier_results.json"

    def _strip_summary(pt: Any) -> Dict[str, Any]:
        d = asdict(pt)
        d.pop("summary", None)
        return d

    payload = {
        "exp3a_ercot_hub_mode_a_capped": [_strip_summary(p) for p in pts_capped],
        "exp3a_ercot_hub_mode_a_uncapped": [_strip_summary(p) for p in pts_uncapped],
        "exp3b_spares_ercot_n5_uncapped": [asdict(r) for r in spares_rows],
        "exp3b_spares_caiso_n5_uncapped": [asdict(r) for r in spares_rows_ca],
        "exp3c_dispatch_lean_ercot_hub": [asdict(d) for d in disp_rows],
        "exp3a_staffing_valley_cis_capped": staffing_cis_capped,
        "exp3a_staffing_valley_cis_uncapped": staffing_cis_uncapped,
        "paired_crn_cis": {
            "tx_hub_only_minus_jit": ci_spares_hub_vs_jit_tx,
            "tx_hub_only_minus_hybrid": ci_spares_hub_vs_hybrid_tx,
            "lean_hub_mw_minus_fifo": ci_disp_mw_vs_fifo,
            "lean_hub_ld_risk_minus_mw": ci_disp_ld_vs_mw,
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved full Phase 3 JSON output to: {out_path}")


if __name__ == "__main__":
    main()
