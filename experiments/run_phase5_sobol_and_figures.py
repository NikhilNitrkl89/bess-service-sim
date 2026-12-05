"""Phase 5 (v2): Parallel 2nd-Order SALib Sobol Sensitivity, Identical-Bounds OAT Tornado, and 300-DPI Figures."""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample

from bess_service_sim.geospatial import cluster_plants_into_hubs, load_eia860m_operating_bess
from bess_service_sim.runner import run_monte_carlo
from bess_service_sim.schemas import FleetClusterConfig, RegionConfig, ScenarioConfig, SiteConfig, load_configs

ROOT = Path(__file__).resolve().parents[1]
EIA_XLSX = ROOT / "data" / "eia860m" / "october_generator2026.xlsx"
TX_CFG = ROOT / "configs" / "region_ercot_tx.json"
CA_CFG = ROOT / "configs" / "region_caiso_ca.json"
BASE_CFG = ROOT / "configs" / "baseline_bess_15yr.json"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "grid.color": "#d9d9d9",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "figure.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "dark": "#222222",
    "gray": "#7F7F7F",
}

# Exact shared 8-parameter uncertainty specification used identically in BOTH Global Sobol and OAT Tornado
SOBOL_PROBLEM: Dict[str, Any] = {
    "num_vars": 8,
    "names": [
        "Failure Rate Mult",
        "Discount Rate (WACC)",
        "Labor Escalation",
        "Parts Price Trend",
        "Remote ROC Share",
        "Site-Hub Distance",
        "OEM Lead Time Mult",
        "Regional Wage Mult",
    ],
    "bounds": [
        [0.50, 2.00],    # Failure Rate Mult (baseline 1.0)
        [0.05, 0.10],    # Real WACC (baseline 0.07)
        [0.00, 0.045],   # Real Labor Escalation (baseline 0.015)
        [-0.05, 0.01],   # Real Parts Price Trend (baseline -0.02)
        [0.20, 0.65],    # Remote ROC Share across PCS/BMS/SiteController (baseline 0.40)
        [0.50, 2.00],    # Site-Hub Distance Mult (baseline 1.0)
        [0.50, 2.50],    # OEM Spare Lead Time Mult (baseline 1.0)
        [0.85, 1.35],    # Regional Wage Mult (baseline 1.0; spans TX -> CA+)
    ],
    "baselines": [1.0, 0.07, 0.015, -0.02, 0.40, 1.0, 1.0, 1.0],
    "bound_labels": [
        ("0.5x", "2.0x"),
        ("5.0%", "10.0%"),
        ("0.0%/yr", "4.5%/yr"),
        ("-5.0%/yr", "+1.0%/yr"),
        ("20%", "65%"),
        ("0.5x", "2.0x"),
        ("0.5x", "2.5x"),
        ("0.85x", "1.35x"),
    ],
}

# Module-level worker state for fast multiprocessing across 8 cores
_WORKER_CTX: Dict[str, Any] = {}


def _init_worker(cluster: FleetClusterConfig, region: RegionConfig, scenario: ScenarioConfig, mc_reps: int, base_seed: int) -> None:
    _WORKER_CTX["cluster"] = cluster
    _WORKER_CTX["region"] = region
    _WORKER_CTX["scenario"] = scenario
    _WORKER_CTX["mc_reps"] = mc_reps
    _WORKER_CTX["base_seed"] = base_seed


def _eval_point(x: Tuple[float, ...]) -> float:
    cluster: FleetClusterConfig = _WORKER_CTX["cluster"]
    region: RegionConfig = _WORKER_CTX["region"]
    base_scen: ScenarioConfig = _WORKER_CTX["scenario"]
    mc_reps: int = _WORKER_CTX["mc_reps"]
    base_seed: int = _WORKER_CTX["base_seed"]

    fail_m, wacc, g_l, g_p, roc_p, dist_m, lead_m, wage_m = x
    new_subs = {}
    for k, v in base_scen.subsystems.items():
        new_roc = float(roc_p) if k in ("pcs", "bms", "site_controller") else v.remote_reset_prob
        new_subs[k] = replace(
            v,
            annual_hazard_base=v.annual_hazard_base * float(fail_m),
            remote_reset_prob=new_roc,
            oem_lead_time_days_mean=v.oem_lead_time_days_mean * float(lead_m),
        )
    s_i = replace(
        base_scen,
        subsystems=new_subs,
        financials=replace(
            base_scen.financials,
            real_discount_rate=float(wacc),
            real_labor_escalation_rate=float(g_l),
            real_parts_escalation_rate=float(g_p),
        ),
    )
    r_i = replace(
        region,
        field_tech_base_wage_usd_hr=region.field_tech_base_wage_usd_hr * float(wage_m),
        hv_tech_base_wage_usd_hr=region.hv_tech_base_wage_usd_hr * float(wage_m),
        roc_engineer_base_wage_usd_hr=region.roc_engineer_base_wage_usd_hr * float(wage_m),
    )
    c_i = replace(
        cluster,
        sites=[replace(st, distance_from_hub_miles=st.distance_from_hub_miles * float(dist_m)) for st in cluster.sites],
    )
    mc = run_monte_carlo(c_i, r_i, s_i, n_replications=mc_reps, base_seed=base_seed)
    return mc.mean_npv_usd_per_kwh


def run_global_sobol_and_identical_oat(
    cluster: FleetClusterConfig,
    region: RegionConfig,
    scenario: ScenarioConfig,
    n_base: int = 512,
    mc_reps_sobol: int = 5,
    mc_reps_oat: int = 30,
) -> Dict[str, Any]:
    """Run converged 2nd-order Saltelli/Sobol + exact identical-bounds uncapped OAT Tornado."""
    base_scen = replace(scenario, contract=replace(scenario.contract, annual_ld_cap_pct_of_fee=0.0))
    salib_prob = {
        "num_vars": SOBOL_PROBLEM["num_vars"],
        "names": SOBOL_PROBLEM["names"],
        "bounds": SOBOL_PROBLEM["bounds"],
    }

    param_values = sobol_sample.sample(salib_prob, n_base, calc_second_order=True, seed=2026)
    n_evals = param_values.shape[0]
    n_workers = min(8, max(1, os.cpu_count() or 4))

    points_list = [tuple(float(v) for v in row) for row in param_values]
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(cluster, region, base_scen, mc_reps_sobol, 900),
    ) as ex:
        y_list = list(ex.map(_eval_point, points_list, chunksize=max(1, n_evals // (n_workers * 8))))

    y_vals = np.array(y_list, dtype=float)
    si = sobol_analyze.analyze(salib_prob, y_vals, calc_second_order=True, conf_level=0.95, seed=2026)

    sobol_rows = []
    for idx, name in enumerate(salib_prob["names"]):
        sobol_rows.append(
            {
                "parameter": name,
                "bounds": salib_prob["bounds"][idx],
                "S1": round(float(si["S1"][idx]), 4),
                "S1_conf": round(float(si["S1_conf"][idx]), 4),
                "ST": round(float(si["ST"][idx]), 4),
                "ST_conf": round(float(si["ST_conf"][idx]), 4),
                "interaction_ST_minus_S1": round(float(si["ST"][idx] - si["S1"][idx]), 4),
            }
        )
    sobol_rows.sort(key=lambda r: r["ST"], reverse=True)

    # Extract all pairwise second-order interactions S2(i, j)
    s2_pairs = []
    s2_mat = si["S2"]
    s2_conf_mat = si["S2_conf"]
    for i in range(salib_prob["num_vars"]):
        for j in range(i + 1, salib_prob["num_vars"]):
            val = float(s2_mat[i, j])
            conf = float(s2_conf_mat[i, j])
            if not np.isnan(val):
                s2_pairs.append(
                    {
                        "pair": f"{salib_prob['names'][i]} x {salib_prob['names'][j]}",
                        "S2": round(val, 4),
                        "S2_conf": round(conf, 4),
                        "significant_95": bool((val - conf) > 0.0),
                    }
                )
    s2_pairs.sort(key=lambda r: r["S2"], reverse=True)

    # Identical-definition OAT Tornado (exact same 8 parameters, bounds, and uncapped merchant LD!)
    _init_worker(cluster, region, base_scen, mc_reps_oat, 900)
    base_vec = list(SOBOL_PROBLEM["baselines"])
    base_val = _eval_point(tuple(base_vec))

    oat_rows = []
    for i, name in enumerate(SOBOL_PROBLEM["names"]):
        lo, hi = SOBOL_PROBLEM["bounds"][i]
        lo_lbl, hi_lbl = SOBOL_PROBLEM["bound_labels"][i]
        vec_lo = list(base_vec)
        vec_lo[i] = lo
        vec_hi = list(base_vec)
        vec_hi[i] = hi
        val_lo = _eval_point(tuple(vec_lo))
        val_hi = _eval_point(tuple(vec_hi))
        oat_rows.append(
            {
                "parameter": name,
                "low_label": lo_lbl,
                "high_label": hi_lbl,
                "baseline_usd_per_kwh": round(base_val, 3),
                "low_usd_per_kwh": round(val_lo, 3),
                "high_usd_per_kwh": round(val_hi, 3),
                "swing_usd_per_kwh": round(abs(val_hi - val_lo), 3),
            }
        )
    oat_rows.sort(key=lambda r: r["swing_usd_per_kwh"], reverse=True)

    return {
        "n_base_saltelli": n_base,
        "calc_second_order": True,
        "total_parameter_evaluations": int(n_evals),
        "mc_replications_per_eval": mc_reps_sobol,
        "total_15yr_simulations": int(n_evals * mc_reps_sobol),
        "y_mean_usd_per_kwh": round(float(np.mean(y_vals)), 2),
        "y_std_usd_per_kwh": round(float(np.std(y_vals)), 2),
        "y_p10_usd_per_kwh": round(float(np.percentile(y_vals, 10)), 2),
        "y_p90_usd_per_kwh": round(float(np.percentile(y_vals, 90)), 2),
        "sobol_indices": sobol_rows,
        "top_s2_interactions": s2_pairs[:10],
        "identical_uncapped_oat": oat_rows,
    }


def make_fig1_eia_geospatial_hubs(phase2: Dict[str, Any]) -> Path:
    all_plants = load_eia860m_operating_bess(EIA_XLSX, min_mw=10.0)
    ercot = [p for p in all_plants if p.balancing_authority == "ERCO" or p.state == "TX"]
    caiso = [p for p in all_plants if p.balancing_authority == "CISO" or p.state == "CA"]

    hub_colors = [PALETTE["blue"], PALETTE["vermilion"], PALETTE["green"], PALETTE["purple"]]
    hub_lookup = {(h["market"], h["hub_id"]): h for h in phase2["regional_hubs"]}

    tx_hubs_info = [h for h in phase2["regional_hubs"] if h["market"] == "ERCOT_TX"]
    ca_hubs_info = [h for h in phase2["regional_hubs"] if h["market"] == "CAISO_CA"]
    tx_note = (
        f"4-Hub NPV: \\${min(h['npv_usd_per_kwh'] for h in tx_hubs_info):.2f}–"
        f"\\${max(h['npv_usd_per_kwh'] for h in tx_hubs_info):.2f}/kWh\n"
        f"(\\$" + f"{min(h['levelized_usd_per_kw_yr'] for h in tx_hubs_info):.2f}–"
        f"\\${max(h['levelized_usd_per_kw_yr'] for h in tx_hubs_info):.2f}/kW-yr)"
    )
    ca_note = (
        f"4-Hub NPV: \\${min(h['npv_usd_per_kwh'] for h in ca_hubs_info):.2f}–"
        f"\\${max(h['npv_usd_per_kwh'] for h in ca_hubs_info):.2f}/kWh\n"
        f"(\\$" + f"{min(h['levelized_usd_per_kw_yr'] for h in ca_hubs_info):.2f}–"
        f"\\${max(h['levelized_usd_per_kw_yr'] for h in ca_hubs_info):.2f}/kW-yr)"
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6))

    for ax, market, title, plants, note in [
        (axes[0], "ERCOT_TX", "(a) Texas (ERCOT) — 176 Sites | 18.9 GW / 32.1 GWh (~1.7 hr avg)", ercot, tx_note),
        (axes[1], "CAISO_CA", "(b) California (CAISO) — 186 Sites | 17.7 GW / 61.5 GWh (~3.5 hr avg)", caiso, ca_note),
    ]:
        hubs = cluster_plants_into_hubs(plants, n_hubs=4)
        for i, hub in enumerate(hubs):
            col = hub_colors[i % len(hub_colors)]
            for p in hub.plants:
                ax.plot([hub.hub_longitude, p.longitude], [hub.hub_latitude, p.latitude], color=col, alpha=0.18, linewidth=0.7, zorder=1)
            lons = [p.longitude for p in hub.plants]
            lats = [p.latitude for p in hub.plants]
            sizes = [max(16.0, min(280.0, p.nameplate_mwh * 0.22)) for p in hub.plants]
            h_info = hub_lookup.get((market, hub.hub_id), {})
            lbl = f"{hub.hub_id}: {len(hub.plants)} sites, {hub.total_mwh/1000:.1f} GWh (\\${h_info.get('npv_usd_per_kwh', 0):.2f}/kWh)"
            ax.scatter(lons, lats, s=sizes, color=col, alpha=0.72, edgecolors="white", linewidths=0.5, label=lbl, zorder=2)
            ax.scatter([hub.hub_longitude], [hub.hub_latitude], s=220, marker="*", color=col, edgecolors="black", linewidths=0.9, zorder=4)

        ax.set_title(title, pad=10)
        ax.set_xlabel("Longitude (°W)")
        ax.set_ylabel("Latitude (°N)")
        ax.grid(True, alpha=0.5)
        ax.legend(loc="lower left", fontsize=8.1, title="Optimal Regional Hubs (★ Anchor)", title_fontsize=8.4)
        ax.text(
            0.97, 0.96, note, transform=ax.transAxes, ha="right", va="top",
            fontsize=8.6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f7f9fc", edgecolor="#4a6fa5", linewidth=0.9),
        )

    fig.suptitle(
        "Real Utility-Scale BESS Geospatial Clusters (EIA Form 860M, Oct 2026) — Regional Duration & Density Normalization",
        fontsize=12.6, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    out = FIG_DIR / "fig1_eia_geospatial_hubs.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig2_cost_stack_and_benchmarks(
    tx_region: RegionConfig,
    ca_region: RegionConfig,
    scenario: ScenarioConfig,
    phase2: Dict[str, Any],
) -> Path:
    site_400 = SiteConfig.from_template("S1", scenario.site_template, distance_from_hub_miles=60.0)
    sites_5 = [
        SiteConfig.from_template(f"S{i}", scenario.site_template, distance_from_hub_miles=25.0 + 18.0 * (i - 1))
        for i in range(1, 6)
    ]
    cases = [
        ("Standalone N=1\nTX (400 MWh)", FleetClusterConfig("TX_N1", [site_400], 2, 1), tx_region),
        ("Standalone N=1\nCA (400 MWh)", FleetClusterConfig("CA_N1", [site_400], 2, 1), ca_region),
        ("Cluster N=5\nTX (2 GWh)", FleetClusterConfig("TX_N5", sites_5, 4, 1), tx_region),
        ("Cluster N=5\nCA (2 GWh)", FleetClusterConfig("CA_N5", sites_5, 4, 1), ca_region),
    ]
    mcs = [run_monte_carlo(cl, reg, scenario, n_replications=40, base_seed=42) for _, cl, reg in cases]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    labels = [c[0] for c in cases]
    x = np.arange(len(labels))
    stack_defs = [
        ("Fixed Field + HV Labor & FLSA OT", lambda b: b["labor_fixed"] + b["labor_overtime"], PALETTE["blue"]),
        ("ROC & Fleet Overhead", lambda b: b["roc_overhead"], PALETTE["sky"]),
        ("CM Parts & Freight", lambda b: b["cm_parts_freight"], PALETTE["orange"]),
        ("PM Consumables & Spares Carry", lambda b: b["pm_consumables"] + b["spares_carrying"], PALETTE["green"]),
        ("Travel, Per Diem & LDs", lambda b: b["travel_per_diem"] + b["availability_lds"], PALETTE["vermilion"]),
    ]
    bottom = np.zeros(len(labels))
    for name, fn, col in stack_defs:
        vals = np.array([fn(mc.mean_breakdown_usd_per_kwh) for mc in mcs])
        ax1.bar(x, vals, width=0.56, bottom=bottom, label=name, color=col, edgecolor="white", linewidth=0.6)
        bottom += vals

    for idx, mc in enumerate(mcs):
        ax1.text(idx, mc.mean_npv_usd_per_kwh + 0.35, f"\\${mc.mean_npv_usd_per_kwh:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("15-Year Discounted Service Cost (2025 NPV $/kWh)")
    ax1.set_title("(a) Bottom-Up 15-Year Service Cost Stack (TX vs. CA)")
    ax1.set_ylim(0, max(bottom) * 1.18)
    ax1.grid(axis="y", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.2)

    # Panel B: Levelized $/kW-yr (2025 USD). PNNL's total fixed O&M includes a 30% power-equipment refurbishment
    # every 10 years, so the like-for-like model values switch on the matching Year-10 refurbishment toggle.
    pnnl_2025 = scenario.financials.pnnl_routine_fom_usd_per_kw_yr
    atb_2025 = scenario.financials.nrel_atb_fom_usd_per_kw_yr
    scen_refurb = replace(scenario, financials=replace(scenario.financials, include_pnnl_yr10_pcs_overhaul=True))
    mcs_refurb = [run_monte_carlo(cl, reg, scen_refurb, n_replications=40, base_seed=42) for _, cl, reg in cases[2:]]
    ent_rows = phase2["entity_portfolios"]
    selected_bars = [
        ("PNNL 10 MW / 4-hr FOM\n(incl. 10-yr refurb.)", pnnl_2025, PALETTE["dark"]),
        ("Cluster N=5 TX\n(incl. 10-yr refurb.)", mcs_refurb[0].mean_levelized_usd_per_kw_yr, PALETTE["blue"]),
        ("Cluster N=5 CA\n(incl. 10-yr refurb.)", mcs_refurb[1].mean_levelized_usd_per_kw_yr, PALETTE["sky"]),
        ("Cluster N=5 TX\n(routine only)", mcs[2].mean_levelized_usd_per_kw_yr, PALETTE["blue"]),
        ("Cluster N=5 CA\n(routine only)", mcs[3].mean_levelized_usd_per_kw_yr, PALETTE["sky"]),
    ]
    for op_id in ("Operator CA-1", "Operator CA-2", "Operator ER-1"):
        m_e = [e for e in ent_rows if e.get("operator_id") == op_id]
        if m_e:
            e = m_e[0]
            selected_bars.append((f"{op_id}\n({e['n_sites']} sites, routine)", e["levelized_usd_per_kw_yr"], PALETTE["green"]))
    selected_bars.append(("Standalone N=1 CA\n(routine only)", mcs[1].mean_levelized_usd_per_kw_yr, PALETTE["orange"]))

    b_labels = [b[0] for b in selected_bars]
    b_vals = [b[1] for b in selected_bars]
    b_cols = [b[2] for b in selected_bars]
    y_pos = np.arange(len(b_labels))
    ax2.barh(y_pos, b_vals, height=0.6, color=b_cols, edgecolor="white")
    ax2.axvline(pnnl_2025, color=PALETTE["dark"], linestyle="--", linewidth=1.1, alpha=0.75)
    for i, v in enumerate(b_vals):
        ax2.text(v + 0.15, i, f"\\${v:.2f}/kW-yr", va="center", fontsize=8.7, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(b_labels, fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("Levelized Annual Service Cost (2025 $/kW-yr)")
    ax2.set_title("(b) Bottom-Up Benchmark Comparison (2025 USD)")
    ax2.set_xlim(0, max(b_vals) * 1.40)
    ax2.grid(axis="x", alpha=0.5)
    ax2.text(
        0.97, 0.30,
        f"Reference: NREL 2024 ATB\nFOM = \\${atb_2025:.2f}/kW-yr (2025$)\n(bundles cell augmentation;\n~{atb_2025/pnnl_2025:.1f}x PNNL 10 MW FOM)",
        transform=ax2.transAxes, ha="right", va="center", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8eb", edgecolor=PALETTE["orange"], linewidth=0.9),
    )

    plt.tight_layout()
    out = FIG_DIR / "fig2_cost_stack_and_benchmarks.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig3_staffing_and_spares_frontier(phase3: Dict[str, Any]) -> Path:
    pts_cap = phase3["exp3a_ercot_hub_mode_a_capped"]
    pts_unc = phase3["exp3a_ercot_hub_mode_a_uncapped"]
    sp_tx = phase3["exp3b_spares_ercot_n5_uncapped"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3))

    techs = [p["n_field_techs"] for p in pts_unc if p["n_field_techs"] >= 3]
    tot_unc = [p["mean_npv_usd_per_kwh"] for p in pts_unc if p["n_field_techs"] >= 3]
    tot_cap = [p["mean_npv_usd_per_kwh"] for p in pts_cap if p["n_field_techs"] >= 3]
    fixed_sp = [p["fixed_service_usd_per_kwh"] for p in pts_unc if p["n_field_techs"] >= 3]
    avail = [p["mean_availability_pct"] for p in pts_unc if p["n_field_techs"] >= 3]

    ax1.plot(techs, tot_unc, marker="o", linewidth=2.2, color=PALETTE["vermilion"], label="Mode A: Uncapped Merchant LD")
    ax1.plot(techs, tot_cap, marker="s", linewidth=2.0, color=PALETTE["blue"], label="Mode A: 25% Annual Fee Cap")
    ax1.plot(techs, fixed_sp, linestyle="--", linewidth=1.6, color=PALETTE["gray"], label="Fixed Service Spend ex-LD")

    best_cap = min(pts_cap, key=lambda x: x["mean_npv_usd_per_kwh"])
    best_unc = min(pts_unc, key=lambda x: x["mean_npv_usd_per_kwh"])
    ax1.scatter([best_cap["n_field_techs"]], [best_cap["mean_npv_usd_per_kwh"]], s=120, color=PALETTE["blue"], edgecolors="black", zorder=5)
    ax1.scatter([best_unc["n_field_techs"]], [best_unc["mean_npv_usd_per_kwh"]], s=120, color=PALETTE["vermilion"], edgecolors="black", zorder=5)

    ax1.annotate(
        f"Capped Opt: {best_cap['n_field_techs']} techs\n\\${best_cap['mean_npv_usd_per_kwh']:.2f}/kWh ({best_cap['field_utilization_pct']:.0f}% util)",
        xy=(best_cap["n_field_techs"], best_cap["mean_npv_usd_per_kwh"]),
        xytext=(0.24, 0.30), textcoords="axes fraction",
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.0),
        fontsize=8.2, fontweight="bold", color=PALETTE["blue"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f0f6fc", edgecolor=PALETTE["blue"]),
    )
    ax1.annotate(
        f"Uncapped Opt: {best_unc['n_field_techs']} techs\n\\${best_unc['mean_npv_usd_per_kwh']:.2f}/kWh ({best_unc['field_utilization_pct']:.0f}% util)",
        xy=(best_unc["n_field_techs"], best_unc["mean_npv_usd_per_kwh"]),
        xytext=(0.52, 0.48), textcoords="axes fraction",
        arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=1.0),
        fontsize=8.2, fontweight="bold", color=PALETTE["vermilion"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f0", edgecolor=PALETTE["vermilion"]),
    )

    ax1_r = ax1.twinx()
    ax1_r.plot(techs, avail, linestyle=":", marker="^", markersize=5, color=PALETTE["green"], label="Mean Fleet Availability (%)")
    ax1_r.set_ylabel("Mean Fleet Availability (%)", color=PALETTE["green"])
    ax1_r.tick_params(axis="y", labelcolor=PALETTE["green"])
    ax1_r.set_ylim(max(0.0, 10.0 * np.floor(min(avail) / 10.0)), 100.5)

    ax1.set_xlabel("Field Technicians Assigned to Hub (Real 41-Site, 8.97 GWh ERCOT Hub)")
    ax1.set_ylabel("15-Year NPV Service Cost (2025 $/kWh, log scale)")
    ax1.set_title("(a) Staffing Cliff: Capped vs. Uncapped Merchant LD")
    ax1.set_yscale("log")
    ax1.set_ylim(min(fixed_sp) * 0.9, max(tot_unc) * 1.5)
    ax1.grid(True, alpha=0.5)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", bbox_to_anchor=(0.98, 0.72), fontsize=7.8)

    p_names = ["Zero Spares\n(JIT OEM)", "Hub-Only\nPooled ★", "Two-Echelon\nHybrid", "Heavy On-Site\n(No Pool)"]
    x = np.arange(len(p_names))
    base_ex = np.array([r["mean_npv_usd_per_kwh"] - r["carrying_usd_per_kwh"] - r["expected_ld_usd_per_kwh"] for r in sp_tx])
    carry = np.array([r["carrying_usd_per_kwh"] for r in sp_tx])
    exp_ld = np.array([r["expected_ld_usd_per_kwh"] for r in sp_tx])
    p90_extra = np.array([max(0.0, r["p90_ld_usd_per_kwh"] - r["expected_ld_usd_per_kwh"]) for r in sp_tx])
    totals = base_ex + carry + exp_ld

    ax2.bar(x, base_ex, width=0.55, color=PALETTE["blue"], label="Base Service (Labor, PM, Parts, OH)")
    ax2.bar(x, carry, width=0.55, bottom=base_ex, color=PALETTE["green"], label="Spares Carrying Cost")
    ax2.bar(x, exp_ld, width=0.55, bottom=base_ex + carry, color=PALETTE["vermilion"], label="Expected LD Payout")
    ax2.errorbar(x, totals, yerr=[np.zeros(len(x)), p90_extra], fmt="none", ecolor="black", capsize=5, linewidth=1.3, label="P90 Tail LD Exposure")

    for i, r in enumerate(sp_tx):
        top_y = totals[i] + p90_extra[i] + 0.35
        ax2.text(i, top_y, f"\\${r['mean_npv_usd_per_kwh']:.2f}\n({r['mean_availability_pct']:.2f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(p_names, fontsize=8.8)
    ax2.set_ylabel("15-Year NPV Cost (2025 $/kWh)")
    ax2.set_title("(b) Spare-Parts Policy Comparison (TX N=5, 2,000 MWh)")
    ax2.set_ylim(0, max(totals + p90_extra) * 1.24)
    ax2.grid(axis="y", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8.0)

    plt.tight_layout()
    out = FIG_DIR / "fig3_staffing_and_spares_frontier.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig4_capex_squeeze_heatmap(phase4: Dict[str, Any]) -> Path:
    rows = phase4["exp4a_capex_squeeze"]
    idx = {(r["region"], r["archetype"], r["labor_escalation_pct"], r["turnkey_capex_usd_per_kwh"]): r for r in rows}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))
    capex_vals = [350.0, 250.0, 200.0, 150.0]

    series = [
        ("CAISO_CA", "Standalone_100MWh", "CA Standalone 100 MWh", PALETTE["vermilion"], "-o"),
        ("ERCOT_TX", "Standalone_100MWh", "TX Standalone 100 MWh", PALETTE["orange"], "--o"),
        ("CAISO_CA", "Standalone_400MWh", "CA Standalone 400 MWh", PALETTE["blue"], "-s"),
        ("ERCOT_TX", "Standalone_400MWh", "TX Standalone 400 MWh", PALETTE["sky"], "--s"),
        ("CAISO_CA", "Cluster_N5_2000MWh", "CA Regional Cluster (2 GWh)", PALETTE["green"], "-^"),
        ("ERCOT_TX", "Cluster_N5_2000MWh", "TX Regional Cluster (2 GWh)", PALETTE["purple"], "--^"),
    ]
    for reg, arch, lbl, col, style in series:
        y = [idx[(reg, arch, 1.5, c)]["service_share_of_total_pct"] for c in capex_vals]
        ax1.plot(capex_vals, y, style, color=col, linewidth=2.0, markersize=6, label=lbl)

    ax1.invert_xaxis()
    ax1.set_xlabel("Turnkey BESS Hardware + EPC CAPEX (2025 $/kWh, Declining →)")
    ax1.set_ylabel("15-Yr Service Share of Burdened Project Cost (%)")
    ax1.set_title("(a) Service Share Trajectory as CAPEX Declines (g_L = 1.5%/yr)")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.2)

    esc_vals = [0.0, 1.5, 3.0, 4.5]
    mat = np.zeros((len(esc_vals), len(capex_vals)))
    for i, g in enumerate(esc_vals):
        for j, c in enumerate(capex_vals):
            mat[i, j] = idx[("CAISO_CA", "Standalone_100MWh", g, c)]["service_share_of_total_pct"]

    im = ax2.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=10.0, vmax=max(28.0, float(np.max(mat)) + 1.0))
    ax2.set_xticks(range(len(capex_vals)))
    ax2.set_xticklabels([f"\\${int(c)}" for c in capex_vals])
    ax2.set_yticks(range(len(esc_vals)))
    ax2.set_yticklabels([f"{g:.1f}%/yr" for g in esc_vals])
    ax2.set_xlabel("Turnkey BESS CAPEX (2025 $/kWh)")
    ax2.set_ylabel("Real Annual Labor Escalation Rate")
    ax2.set_title("(b) CA Standalone 100 MWh: Service Share (%) Heatmap")

    for i in range(len(esc_vals)):
        for j in range(len(capex_vals)):
            val = mat[i, j]
            ax2.text(j, i, f"{val:.1f}%", ha="center", va="center", color="white" if val > 21.5 else "black", fontweight="bold", fontsize=10)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Service % of Burdened Project Cost")
    plt.tight_layout()
    out = FIG_DIR / "fig4_capex_squeeze_heatmap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig5_fleet_scale_and_hub_count(phase4: Dict[str, Any]) -> Path:
    exp4b = phase4["exp4b_scale_crossover"]
    exp4c = phase4["exp4c_optimal_hub_count"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))

    for mode, lbl, col, marker in [
        ("Dedicated_OnSite_Single", "Dedicated On-Site Crew (Single Site, 0 mi)", PALETTE["vermilion"], "o"),
        ("Regional_Pooled_50mi", "Regional Pooled Hub (50 mi avg radius)", PALETTE["blue"], "s"),
        ("Regional_Pooled_150mi", "Regional Pooled Hub (150 mi avg radius)", PALETTE["green"], "^"),
    ]:
        sub = sorted([r for r in exp4b if r["region"] == "ERCOT_TX" and r["mode"] == mode], key=lambda x: x["total_mwh"])
        ax1.plot([r["total_mwh"] for r in sub], [r["npv_usd_per_kwh"] for r in sub], marker=marker, linewidth=2.1, color=col, label=lbl)

    ax1.set_xscale("log")
    ax1.set_xticks([100, 200, 400, 1000, 2000, 4000, 8000])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Total Fleet / Site Energy Capacity (MWh, Log Scale)")
    ax1.set_ylabel("15-Year NPV Service Cost (2025 $/kWh)")
    ax1.set_title("(a) Dedicated On-Site vs. Regional Pooling Crossover (TX)")
    ax1.set_ylim(5, 56)
    ax1.grid(True, which="both", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=8.3)

    for mkt, lbl, col, marker in [
        ("ERCOT_TX", "ERCOT Texas (176 real sites, 32.1 GWh)", PALETTE["vermilion"], "o"),
        ("CAISO_CA", "CAISO California (186 real sites, 61.5 GWh)", PALETTE["blue"], "s"),
    ]:
        sub = sorted([r for r in exp4c if r["market"] == mkt], key=lambda x: x["n_hubs"])
        ks = [r["n_hubs"] for r in sub]
        ys = [r["market_npv_usd_per_kwh"] for r in sub]
        ax2.plot(ks, ys, marker=marker, linewidth=2.2, color=col, label=lbl)
        best = min(sub, key=lambda r: r["market_npv_usd_per_kwh"])
        ax2.scatter([best["n_hubs"]], [best["market_npv_usd_per_kwh"]], s=140, color=col, edgecolors="black", zorder=5)
        near_ks = [r["n_hubs"] for r in sub if r["market_npv_usd_per_kwh"] - best["market_npv_usd_per_kwh"] <= 0.15]
        is_ercot = mkt == "ERCOT_TX"
        ax2.annotate(
            f"Lowest: k={best['n_hubs']} hubs, \\${best['market_npv_usd_per_kwh']:.2f}/kWh ({best['weighted_mean_road_miles']:.0f} mi avg)\n"
            f"Within \\$0.15/kWh of lowest: k = {', '.join(str(k) for k in near_ks)}",
            xy=(best["n_hubs"], best["market_npv_usd_per_kwh"]),
            xytext=(4.6, 11.45) if is_ercot else (4.1, 10.25),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.1),
            fontsize=8.0, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f0" if is_ercot else "#f0f6fc", edgecolor=col, lw=0.8),
        )

    ax2.set_xticks([1, 2, 3, 4, 6, 8, 10])
    ax2.set_ylim(8.9, 14.3)
    ax2.set_xlabel("Number of Regional Service Hubs Covering Entire Market (k)")
    ax2.set_ylabel("Fleet-Weighted 15-Year NPV Service Cost (2025 $/kWh)")
    ax2.set_title("(b) Optimal Hub Count Across Real EIA-860M Markets")
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8.2)

    plt.tight_layout()
    out = FIG_DIR / "fig5_fleet_scale_and_hub_count.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig6_sobol_and_tornado(sobol_res: Dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))

    s_rows = sobol_res["sobol_indices"]
    names = [r["parameter"] for r in s_rows]
    s1 = [max(0.0, r["S1"]) for r in s_rows]
    s1_err = [r["S1_conf"] for r in s_rows]
    st = [max(0.0, r["ST"]) for r in s_rows]
    st_err = [r["ST_conf"] for r in s_rows]

    y = np.arange(len(names))
    h = 0.36
    ax1.barh(y - h / 2, s1, height=h, xerr=s1_err, capsize=3, color=PALETTE["blue"], label="First-Order Effect ($S_1$)")
    ax1.barh(y + h / 2, st, height=h, xerr=st_err, capsize=3, color=PALETTE["orange"], label="Total-Order Effect ($S_T$)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Sobol Sensitivity Index (Fraction of Total Variance)")
    ax1.set_title(f"(a) Converged 2nd-Order Sobol ({sobol_res['total_parameter_evaluations']:,} Evals)")
    ax1.set_xlim(0, max(st) + max(st_err) + 0.14)
    ax1.grid(axis="x", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8.4)

    # Panel B: Exact identical-definition uncapped OAT Tornado
    oat_rows = sobol_res["identical_uncapped_oat"]
    base = oat_rows[0]["baseline_usd_per_kwh"]
    t_names = [f"{r['parameter']}\n[{r['low_label']} to {r['high_label']}]" for r in oat_rows]
    y2 = np.arange(len(t_names))
    for i, r in enumerate(oat_rows):
        lo_diff = r["low_usd_per_kwh"] - base
        hi_diff = r["high_usd_per_kwh"] - base
        ax2.barh(i, lo_diff, left=base, height=0.58, color=PALETTE["sky"], edgecolor="white")
        ax2.barh(i, hi_diff, left=base, height=0.58, color=PALETTE["vermilion"], edgecolor="white")
        right_edge = max(r["low_usd_per_kwh"], r["high_usd_per_kwh"])
        ax2.text(right_edge + 0.08, i, f"Δ\\${r['swing_usd_per_kwh']:.2f}", va="center", fontsize=8.3)

    ax2.axvline(base, color="black", linestyle="--", linewidth=1.1)
    legend_handles = [
        Patch(facecolor=PALETTE["sky"], edgecolor="white", label="Low Bound"),
        Patch(facecolor=PALETTE["vermilion"], edgecolor="white", label="High Bound"),
    ]
    ax2.set_yticks(y2)
    ax2.set_yticklabels(t_names, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("15-Year NPV Service Cost (2025 $/kWh)")
    ax2.set_title(f"(b) Identical-Bounds Uncapped OAT (Base: \\${base:.2f}/kWh)")
    all_vals = [v for r in oat_rows for v in (r["low_usd_per_kwh"], r["high_usd_per_kwh"])]
    ax2.set_xlim(min(all_vals) - 0.5, max(all_vals) + 1.8)
    ax2.grid(axis="x", alpha=0.5)
    ax2.legend(handles=legend_handles, loc="lower right", fontsize=8.3)

    plt.tight_layout()
    out = FIG_DIR / "fig6_sobol_and_tornado.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    replot_only = "--replot-only" in sys.argv
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tx_region, scenario = load_configs(TX_CFG, BASE_CFG)
    ca_region, _ = load_configs(CA_CFG, BASE_CFG)

    with open(OUT_DIR / "phase2_eia_results.json", "r", encoding="utf-8") as f:
        phase2 = json.load(f)
    with open(OUT_DIR / "phase3_ld_frontier_results.json", "r", encoding="utf-8") as f:
        phase3 = json.load(f)
    with open(OUT_DIR / "phase4_strategic_playbook.json", "r", encoding="utf-8") as f:
        phase4 = json.load(f)

    sites_5 = [
        SiteConfig.from_template(f"SITE_{i:02d}", scenario.site_template, distance_from_hub_miles=25.0 + 18.0 * (i - 1))
        for i in range(1, 6)
    ]
    n5_cluster = FleetClusterConfig("Regional_N5_2000MWh", sites_5, n_field_techs=4, n_hv_techs=1)

    sobol_path = OUT_DIR / "phase5_sobol_results.json"
    if replot_only and sobol_path.exists():
        with open(sobol_path, "r", encoding="utf-8") as f:
            sobol_res = json.load(f)
    else:
        print("Running Phase 5A (v2): Parallel 2nd-Order SALib Sobol (N_base=512, 9,216 evals x 5 reps = 46,080 runs)...")
        sobol_res = run_global_sobol_and_identical_oat(n5_cluster, tx_region, scenario, n_base=512, mc_reps_sobol=5, mc_reps_oat=30)
        print(
            f"  Output Distribution: Mean=${sobol_res['y_mean_usd_per_kwh']:.2f}/kWh "
            f"(SD=${sobol_res['y_std_usd_per_kwh']:.2f}, P10=${sobol_res['y_p10_usd_per_kwh']:.2f}, P90=${sobol_res['y_p90_usd_per_kwh']:.2f})"
        )
        print(f"  {'Parameter':24s} | {'S1':>7s} (±CI)   | {'ST':>7s} (±CI)   | {'ST - S1':>9s}")
        print("  " + "-" * 66)
        for r in sobol_res["sobol_indices"]:
            print(f"  {r['parameter']:24s} | {r['S1']:7.4f} (±{r['S1_conf']:.3f}) | {r['ST']:7.4f} (±{r['ST_conf']:.3f}) | {r['interaction_ST_minus_S1']:+9.4f}")
        print("\n  Top Pairwise Second-Order Interactions (S2):")
        for p in sobol_res["top_s2_interactions"][:6]:
            print(f"    - {p['pair']:45s}: S2 = {p['S2']:+.4f} (±{p['S2_conf']:.4f}) | sig95={p['significant_95']}")
        print("\n  Identical-Bounds Uncapped OAT Tornado:")
        for r in sobol_res["identical_uncapped_oat"]:
            print(f"    - {r['parameter']:24s}: low=${r['low_usd_per_kwh']:5.2f}, high=${r['high_usd_per_kwh']:5.2f}, swing=Δ${r['swing_usd_per_kwh']:.2f}")

        with open(sobol_path, "w", encoding="utf-8") as f:
            json.dump(sobol_res, f, indent=2)

    print("\nGenerating v2 300-DPI Figures (fig1..fig6)...")
    figs = [
        make_fig1_eia_geospatial_hubs(phase2),
        make_fig2_cost_stack_and_benchmarks(tx_region, ca_region, scenario, phase2),
        make_fig3_staffing_and_spares_frontier(phase3),
        make_fig4_capex_squeeze_heatmap(phase4),
        make_fig5_fleet_scale_and_hub_count(phase4),
        make_fig6_sobol_and_tornado(sobol_res),
    ]
    for fp in figs:
        print(f"  Generated: {fp}")


if __name__ == "__main__":
    main()
