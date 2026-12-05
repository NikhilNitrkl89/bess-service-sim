"""Phase 4 Analysis: Strategic Playbook — CAPEX Squeeze, Fleet Scale Crossover & Real Market Optimal Hub Count."""

from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

from bess_service_sim.geospatial import (
    cluster_plants_into_hubs,
    hub_to_fleet_cluster_config,
    load_eia860m_operating_bess,
)
from bess_service_sim.runner import run_monte_carlo, run_single_replication
from bess_service_sim.schemas import FleetClusterConfig, RegionConfig, ScenarioConfig, SiteConfig, load_configs

ROOT = Path(__file__).resolve().parents[1]
EIA_XLSX = ROOT / "data" / "eia860m" / "october_generator2026.xlsx"
TX_CFG = ROOT / "configs" / "region_ercot_tx.json"
CA_CFG = ROOT / "configs" / "region_caiso_ca.json"
BASE_CFG = ROOT / "configs" / "baseline_bess_15yr.json"
OUT_DIR = ROOT / "outputs"


def _optimal_field_techs_rule(total_mwh: float, n_sites: int) -> tuple[int, int]:
    """Unified Engine v2 staffing rule (~1 field tech per 1.0 GWh, floor 2 for multi-site & >=1/6 sites)."""
    n_f = max(
        1 if (n_sites == 1 and total_mwh <= 400.0) else 2,
        int(math.ceil(total_mwh / 1000.0)),
        int(math.ceil(n_sites / 6.0)),
    )
    n_hv = max(1, int(math.ceil(total_mwh / 3000.0)))
    return n_f, n_hv


def run_exp4a_capex_squeeze(
    tx_region: RegionConfig,
    ca_region: RegionConfig,
    scenario: ScenarioConfig,
) -> List[Dict[str, Any]]:
    """Sweep Turnkey CAPEX ($350 -> $150/kWh) x Labor Escalation (0% -> 4.5%/yr) across site archetypes."""
    capex_levels = [350.0, 250.0, 200.0, 150.0]
    labor_esc_levels = [0.0, 0.015, 0.03, 0.045]

    site_100 = SiteConfig.from_template("S_100", scenario.site_template, distance_from_hub_miles=60.0, scale_factor=0.25)
    site_400 = SiteConfig.from_template("S_400", scenario.site_template, distance_from_hub_miles=60.0, scale_factor=1.0)
    sites_n5 = [
        SiteConfig.from_template(f"S_{i}", scenario.site_template, distance_from_hub_miles=25.0 + 18.0 * (i - 1))
        for i in range(1, 6)
    ]

    archetypes = [
        ("Standalone_100MWh", FleetClusterConfig("Standalone_100MWh", [site_100], n_field_techs=1, n_hv_techs=1)),
        ("Standalone_400MWh", FleetClusterConfig("Standalone_400MWh", [site_400], n_field_techs=2, n_hv_techs=1)),
        ("Cluster_N5_2000MWh", FleetClusterConfig("Cluster_N5_2000MWh", sites_n5, n_field_techs=4, n_hv_techs=1)),
    ]

    rows: List[Dict[str, Any]] = []
    for reg in (tx_region, ca_region):
        for arch_name, cluster in archetypes:
            for g_l in labor_esc_levels:
                s_mod = replace(scenario, financials=replace(scenario.financials, real_labor_escalation_rate=g_l))
                mc = run_monte_carlo(cluster, reg, s_mod, n_replications=25, base_seed=600)
                for capex in capex_levels:
                    share_pct = 100.0 * mc.mean_npv_usd_per_kwh / (capex + mc.mean_npv_usd_per_kwh)
                    rows.append(
                        {
                            "region": reg.region_id,
                            "archetype": arch_name,
                            "labor_escalation_pct": round(g_l * 100.0, 2),
                            "turnkey_capex_usd_per_kwh": capex,
                            "npv_service_usd_per_kwh": round(mc.mean_npv_usd_per_kwh, 2),
                            "service_share_of_total_pct": round(share_pct, 2),
                            "service_pct_of_capex": round(100.0 * mc.mean_npv_usd_per_kwh / capex, 2),
                            "levelized_usd_per_kw_yr": round(mc.mean_levelized_usd_per_kw_yr, 2),
                        }
                    )
    return rows


def run_exp4b_scale_and_crossover(
    tx_region: RegionConfig,
    ca_region: RegionConfig,
    scenario: ScenarioConfig,
) -> List[Dict[str, Any]]:
    """Compare Standalone Single-Site scaling vs. Regional Pooled Hub across 100 MWh -> 8,000 MWh."""
    rows: List[Dict[str, Any]] = []
    # Standalone single-site scaling (100, 200, 400, 500, 1000, 2000 MWh at 60 mi vs 0 mi dedicated on-site)
    for reg in (tx_region, ca_region):
        for mwh in [100.0, 200.0, 400.0, 500.0, 1000.0, 2000.0]:
            scale = mwh / 400.0
            n_f = max(1, int(math.ceil(mwh / 800.0)))
            # Dedicated on-site crew (0 mi travel, dedicated tech(s) + warehouse/spares)
            st_ded = SiteConfig.from_template("DED", scenario.site_template, distance_from_hub_miles=0.0, scale_factor=scale)
            cl_ded = FleetClusterConfig(f"Dedicated_{int(mwh)}MWh", [st_ded], n_field_techs=max(2, n_f), n_hv_techs=1)
            mc_ded = run_monte_carlo(cl_ded, reg, scenario, n_replications=25, base_seed=650)
            rows.append(
                {
                    "region": reg.region_id,
                    "mode": "Dedicated_OnSite_Single",
                    "total_mwh": mwh,
                    "n_sites": 1,
                    "avg_distance_miles": 0.0,
                    "n_field_techs": max(2, n_f),
                    "npv_usd_per_kwh": round(mc_ded.mean_npv_usd_per_kwh, 2),
                    "levelized_usd_per_kw_yr": round(mc_ded.mean_levelized_usd_per_kw_yr, 2),
                    "availability_pct": round(mc_ded.mean_availability * 100.0, 3),
                    "utilization_pct": round(mc_ded.mean_field_utilization_pct, 1),
                }
            )

        # Regional pooled cluster of 400 MWh sites (N = 1, 2, 3, 5, 10, 20 sites -> 400..8,000 MWh) at 50 mi & 150 mi
        for dist in [50.0, 150.0]:
            for n_sites in [1, 2, 3, 5, 10, 20]:
                total_mwh = n_sites * 400.0
                sites = [
                    SiteConfig.from_template(f"P_{i}", scenario.site_template, distance_from_hub_miles=dist)
                    for i in range(n_sites)
                ]
                n_f, n_hv = _optimal_field_techs_rule(total_mwh, n_sites)
                cl_pool = FleetClusterConfig(f"Pooled_N{n_sites}_{int(dist)}mi", sites, n_field_techs=n_f, n_hv_techs=n_hv)
                mc_pool = run_monte_carlo(cl_pool, reg, scenario, n_replications=25, base_seed=660)
                rows.append(
                    {
                        "region": reg.region_id,
                        "mode": f"Regional_Pooled_{int(dist)}mi",
                        "total_mwh": total_mwh,
                        "n_sites": n_sites,
                        "avg_distance_miles": dist,
                        "n_field_techs": n_f,
                        "npv_usd_per_kwh": round(mc_pool.mean_npv_usd_per_kwh, 2),
                        "levelized_usd_per_kw_yr": round(mc_pool.mean_levelized_usd_per_kw_yr, 2),
                        "availability_pct": round(mc_pool.mean_availability * 100.0, 3),
                        "utilization_pct": round(mc_pool.mean_field_utilization_pct, 1),
                    }
                )
    return rows


def _eval_hub_count_task(args: Tuple[str, int, Any, RegionConfig, ScenarioConfig, int]) -> Tuple[Dict[str, Any], List[float]]:
    market_name, k, plants, reg, scenario_mkt, n_reps = args
    total_mkt_kwh = sum(p.nameplate_mwh for p in plants) * 1000.0
    hubs = cluster_plants_into_hubs(plants, n_hubs=k)
    rep_npv_per_kwh = [0.0 for _ in range(n_reps)]
    total_npv_usd = 0.0
    total_travel_usd = 0.0
    total_labor_usd = 0.0
    total_ld_usd = 0.0
    total_oh_usd = 0.0
    weighted_dist = 0.0
    weighted_avail = 0.0
    total_techs = 0

    for h_idx, hub in enumerate(hubs):
        n_f, n_hv = _optimal_field_techs_rule(hub.total_mwh, len(hub.plants))
        total_techs += n_f + n_hv
        fleet = hub_to_fleet_cluster_config(hub, scenario_mkt.site_template, n_field_techs=n_f, n_hv_techs=n_hv)
        hub_kwh = hub.total_mwh * 1000.0
        reps_res = [run_single_replication(fleet, reg, scenario_mkt, seed=700 + r_i) for r_i in range(n_reps)]
        for r_i, res in enumerate(reps_res):
            rep_npv_per_kwh[r_i] += (res.npv_usd_per_kwh * hub_kwh) / total_mkt_kwh
        n = float(n_reps)
        mean_npv = sum(r.npv_usd_per_kwh for r in reps_res) / n
        mean_travel = sum(r.npv_breakdown_usd_per_kwh["travel_per_diem"] for r in reps_res) / n
        mean_labor = sum(
            r.npv_breakdown_usd_per_kwh["labor_fixed"] + r.npv_breakdown_usd_per_kwh["labor_overtime"] for r in reps_res
        ) / n
        mean_ld = sum(r.total_expected_ld_npv_usd_per_kwh for r in reps_res) / n
        mean_oh = sum(
            r.npv_breakdown_usd_per_kwh["roc_overhead"] + r.npv_breakdown_usd_per_kwh["spares_carrying"] for r in reps_res
        ) / n
        mean_avail = sum(r.mean_fleet_availability for r in reps_res) / n

        total_npv_usd += mean_npv * hub_kwh
        total_travel_usd += mean_travel * hub_kwh
        total_labor_usd += mean_labor * hub_kwh
        total_ld_usd += mean_ld * hub_kwh
        total_oh_usd += mean_oh * hub_kwh
        weighted_dist += hub.mean_road_distance_miles * hub_kwh
        weighted_avail += mean_avail * hub_kwh

    row = {
        "market": market_name,
        "n_hubs": k,
        "n_sites": len(plants),
        "total_gwh": round(total_mkt_kwh / 1e6, 2),
        "avg_gwh_per_hub": round((total_mkt_kwh / 1e6) / k, 2),
        "total_techs": total_techs,
        "weighted_mean_road_miles": round(weighted_dist / total_mkt_kwh, 1),
        "market_npv_usd_per_kwh": round(total_npv_usd / total_mkt_kwh, 2),
        "labor_usd_per_kwh": round(total_labor_usd / total_mkt_kwh, 2),
        "travel_usd_per_kwh": round(total_travel_usd / total_mkt_kwh, 2),
        "overhead_spares_usd_per_kwh": round(total_oh_usd / total_mkt_kwh, 2),
        "ld_usd_per_kwh": round(total_ld_usd / total_mkt_kwh, 2),
        "weighted_availability_pct": round(100.0 * weighted_avail / total_mkt_kwh, 3),
    }
    return row, rep_npv_per_kwh


def run_exp4c_optimal_hub_count(
    tx_region: RegionConfig,
    ca_region: RegionConfig,
    scenario: ScenarioConfig,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Sweep regional hub count k in {1, 2, 3, 4, 6, 8, 10} across ALL real EIA-860M ERCOT & CAISO plants in parallel."""
    all_plants = load_eia860m_operating_bess(EIA_XLSX, min_mw=10.0)
    ercot_plants = [p for p in all_plants if p.balancing_authority == "ERCO" or p.state == "TX"]
    caiso_plants = [p for p in all_plants if p.balancing_authority == "CISO" or p.state == "CA"]

    scenario_mkt = replace(scenario, contract=replace(scenario.contract, annual_ld_cap_pct_of_fee=0.0))
    n_reps = 15
    tasks = []
    for market_name, plants, reg in [
        ("ERCOT_TX", ercot_plants, tx_region),
        ("CAISO_CA", caiso_plants, ca_region),
    ]:
        for k in [1, 2, 3, 4, 6, 8, 10]:
            tasks.append((market_name, k, plants, reg, scenario_mkt, n_reps))

    n_workers = min(8, max(1, os.cpu_count() or 4))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_eval_hub_count_task, tasks))

    rows = [r for r, _ in results]
    rep_map = {(r["market"], r["n_hubs"]): vec for r, vec in results}

    # Paired CRN 95% CIs vs optimal k in each market
    hub_cis: Dict[str, Any] = {}
    for mkt in ("ERCOT_TX", "CAISO_CA"):
        mkt_rows = [r for r in rows if r["market"] == mkt]
        best_k = min(mkt_rows, key=lambda r: r["market_npv_usd_per_kwh"])["n_hubs"]
        base_vec = rep_map[(mkt, best_k)]
        for comp_k in (1, 6, 10):
            if comp_k == best_k:
                continue
            diffs = [base_vec[i] - rep_map[(mkt, comp_k)][i] for i in range(n_reps)]
            mean_d = sum(diffs) / n_reps
            var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, n_reps - 1)
            hw = 2.145 * math.sqrt(var_d / n_reps)  # t_{0.975, 14}
            hub_cis[f"{mkt}_k{best_k}_minus_k{comp_k}"] = {
                "mean_diff_usd_per_kwh": round(mean_d, 4),
                "ci95_halfwidth": round(hw, 4),
                "ci95_low": round(mean_d - hw, 4),
                "ci95_high": round(mean_d + hw, 4),
            }
    return rows, hub_cis


def main() -> None:
    tx_region, scenario = load_configs(TX_CFG, BASE_CFG)
    ca_region, _ = load_configs(CA_CFG, BASE_CFG)

    print("Running EXP 4A: CAPEX-Squeeze & Labor-Escalation Matrix...")
    exp4a = run_exp4a_capex_squeeze(tx_region, ca_region, scenario)
    print("\n=== EXP 4A Summary (Service Share of Burdened Sold Price @ 1.5% vs 4.5% Real Labor Escalation) ===")
    print(f"  {'Region':8s} | {'Archetype':18s} | {'CAPEX':>7s} | {'g_L=1.5% ($/kWh | Share%)':>26s} | {'g_L=4.5% ($/kWh | Share%)':>26s}")
    print("  " + "-" * 96)
    idx_4a = {(r["region"], r["archetype"], r["labor_escalation_pct"], r["turnkey_capex_usd_per_kwh"]): r for r in exp4a}
    for reg in ("ERCOT_TX", "CAISO_CA"):
        for arch in ("Standalone_100MWh", "Standalone_400MWh", "Cluster_N5_2000MWh"):
            for capex in (350.0, 200.0, 150.0):
                r1 = idx_4a[(reg, arch, 1.5, capex)]
                r4 = idx_4a[(reg, arch, 4.5, capex)]
                print(
                    f"  {reg:8s} | {arch:18s} | ${capex:6.0f} | "
                    f"${r1['npv_service_usd_per_kwh']:5.2f} ({r1['service_share_of_total_pct']:5.2f}%)           | "
                    f"${r4['npv_service_usd_per_kwh']:5.2f} ({r4['service_share_of_total_pct']:5.2f}%)"
                )

    print("\nRunning EXP 4B: Fleet Scale & Dedicated vs. Regional Pooled Crossover...")
    exp4b = run_exp4b_scale_and_crossover(tx_region, ca_region, scenario)
    print("\n=== EXP 4B Summary (Texas ERCOT: Dedicated On-Site vs. Regional Pooled Hub) ===")
    for r in exp4b:
        if r["region"] == "ERCOT_TX":
            print(
                f"  {r['mode']:24s} | {r['total_mwh']:6.0f} MWh (N={r['n_sites']:2d}) | "
                f"${r['npv_usd_per_kwh']:6.2f}/kWh | Util {r['utilization_pct']:5.1f}% | Avail {r['availability_pct']:6.3f}%"
            )

    print("\nRunning EXP 4C: Optimal Number of Regional Service Hubs Across Real EIA-860M Markets (8-core parallel)...")
    exp4c, hub_cis = run_exp4c_optimal_hub_count(tx_region, ca_region, scenario)
    print("\n=== EXP 4C Summary (Real EIA-860M ERCOT & CAISO Hub Count Optimization) ===")
    print(
        f"  {'Market':8s} | {'Hubs':>4s} | {'GWh/Hub':>7s} | {'Avg Mi':>6s} | {'Total $/kWh':>11s} | "
        f"{'Labor':>6s} | {'Travel':>6s} | {'OH+Spr':>6s} | {'Exp LD':>6s} | {'Avail %':>7s}"
    )
    print("  " + "-" * 94)
    for r in exp4c:
        print(
            f"  {r['market']:8s} | {r['n_hubs']:4d} | {r['avg_gwh_per_hub']:7.2f} | {r['weighted_mean_road_miles']:6.1f} | "
            f"${r['market_npv_usd_per_kwh']:10.2f} | ${r['labor_usd_per_kwh']:5.2f} | ${r['travel_usd_per_kwh']:5.2f} | "
            f"${r['overhead_spares_usd_per_kwh']:5.2f} | ${r['ld_usd_per_kwh']:5.2f} | {r['weighted_availability_pct']:6.3f}%"
        )
    print("\n=== Paired CRN 95% CIs (EXP 4C Optimal Hub Count) ===")
    for k_lbl, ci in hub_cis.items():
        print(f"  {k_lbl:24s}: {ci}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "phase4_strategic_playbook.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "exp4a_capex_squeeze": exp4a,
                "exp4b_scale_crossover": exp4b,
                "exp4c_optimal_hub_count": exp4c,
                "exp4c_paired_crn_cis": hub_cis,
            },
            f,
            indent=2,
        )
    print(f"\nSaved full Phase 4 JSON output to: {out_file}")


if __name__ == "__main__":
    main()
