"""Phase 2 Analysis: Real EIA-860M (Oct 2026) ERCOT & CAISO Hub Clustering and Operating Entity Comparison."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from bess_service_sim.geospatial import (
    EIABESSPlant,
    cluster_plants_into_hubs,
    hub_to_fleet_cluster_config,
    load_eia860m_operating_bess,
)
from bess_service_sim.runner import run_monte_carlo
from bess_service_sim.schemas import RegionConfig, ScenarioConfig, load_configs

ROOT = Path(__file__).resolve().parents[1]
EIA_XLSX = ROOT / "data" / "eia860m" / "october_generator2026.xlsx"
TX_CFG = ROOT / "configs" / "region_ercot_tx.json"
CA_CFG = ROOT / "configs" / "region_caiso_ca.json"
BASE_CFG = ROOT / "configs" / "baseline_bess_15yr.json"
OUT_DIR = ROOT / "outputs"


def _size_staffing(total_mwh: float, n_sites: int, mwh_per_field_tech: float = 1000.0) -> tuple[int, int]:
    """Unified Engine v2 staffing rule (~1 field tech per 1.0 GWh, floor 2 for multi-site & >=1/6 sites)."""
    n_field = max(
        1 if (n_sites == 1 and total_mwh <= 400.0) else 2,
        int(math.ceil(total_mwh / mwh_per_field_tech)),
        int(math.ceil(n_sites / 6.0)),
    )
    n_hv = max(1, int(math.ceil(total_mwh / 3000.0)))
    return n_field, n_hv


def analyze_regional_hubs(
    label: str,
    plants: List[EIABESSPlant],
    n_hubs: int,
    region: RegionConfig,
    scenario: ScenarioConfig,
    n_replications: int = 30,
) -> List[Dict[str, object]]:
    hubs = cluster_plants_into_hubs(plants, n_hubs=n_hubs)
    print(f"\n=== {label}: {len(plants)} Operating BESS Sites (>=10 MW) | {sum(p.nameplate_mw for p in plants)/1000:.2f} GW / {sum(p.nameplate_mwh for p in plants)/1000:.2f} GWh -> {len(hubs)} Regional Hubs ===")
    print(
        f"  {'Hub Anchor':38s} | {'Sites':>5s} | {'GWh':>6s} | {'Avg Mi':>6s} | {'Techs':>5s} | "
        f"{'NPV $/kWh':>9s} | {'$/kW-yr':>7s} | {'Avail %':>7s}"
    )
    print("  " + "-" * 102)
    rows: List[Dict[str, object]] = []
    for i, hub in enumerate(hubs):
        n_f, n_hv = _size_staffing(hub.total_mwh, len(hub.plants))
        fleet = hub_to_fleet_cluster_config(
            hub=hub,
            template=scenario.site_template,
            n_field_techs=n_f,
            n_hv_techs=n_hv,
            cluster_name=f"{label}_{hub.hub_id}",
        )
        mc = run_monte_carlo(fleet, region, scenario, n_replications=n_replications, base_seed=200 + i * 50)
        anchor_short = hub.anchor_site_name[:38]
        print(
            f"  {anchor_short:38s} | {len(hub.plants):5d} | {hub.total_mwh/1000:6.2f} | "
            f"{hub.mean_road_distance_miles:6.1f} | {n_f:3d}+{n_hv:1d} | "
            f"${mc.mean_npv_usd_per_kwh:8.2f} | ${mc.mean_levelized_usd_per_kw_yr:6.2f} | "
            f"{mc.mean_availability*100:6.3f}%"
        )
        rows.append(
            {
                "market": label,
                "hub_id": hub.hub_id,
                "anchor": hub.anchor_site_name,
                "hub_lat": round(hub.hub_latitude, 4),
                "hub_lon": round(hub.hub_longitude, 4),
                "n_sites": len(hub.plants),
                "total_mw": round(hub.total_mw, 1),
                "total_mwh": round(hub.total_mwh, 1),
                "mean_road_miles": round(hub.mean_road_distance_miles, 1),
                "max_road_miles": round(hub.max_road_distance_miles, 1),
                "n_field_techs": n_f,
                "n_hv_techs": n_hv,
                "npv_usd_per_kwh": round(mc.mean_npv_usd_per_kwh, 2),
                "levelized_usd_per_kw_yr": round(mc.mean_levelized_usd_per_kw_yr, 2),
                "mean_availability_pct": round(mc.mean_availability * 100.0, 3),
                "ld_npv_usd_per_kwh": round(mc.mean_ld_npv_usd_per_kwh, 3),
                "field_util_pct": round(mc.mean_field_utilization_pct, 1),
            }
        )
    return rows


def analyze_top_entities(
    market_label: str,
    plants: List[EIABESSPlant],
    region: RegionConfig,
    scenario: ScenarioConfig,
    min_sites: int = 3,
    top_k: int = 6,
    n_replications: int = 25,
) -> List[Dict[str, object]]:
    """Compare real EIA operating companies (Entity Name) within a market using single-hub dispatch."""
    by_entity: Dict[str, List[EIABESSPlant]] = defaultdict(list)
    for p in plants:
        if p.entity_name:
            by_entity[p.entity_name].append(p)

    candidates = [
        (ent, plist)
        for ent, plist in by_entity.items()
        if len(plist) >= min_sites
    ]
    candidates.sort(key=lambda kv: sum(p.nameplate_mwh for p in kv[1]), reverse=True)
    candidates = candidates[:top_k]

    print(f"\n=== Top Real EIA Operating Entities in {market_label} (>= {min_sites} Sites, >=10 MW each) ===")
    print(
        f"  {'EIA Entity Name':36s} | {'Sites':>5s} | {'MWh':>7s} | {'AvgSite':>7s} | {'Avg Mi':>6s} | "
        f"{'NPV $/kWh':>9s} | {'$/kW-yr':>7s}"
    )
    print("  " + "-" * 94)

    out_rows: List[Dict[str, object]] = []
    for idx, (ent, plist) in enumerate(candidates):
        hub = cluster_plants_into_hubs(plist, n_hubs=1)[0]
        n_f, n_hv = _size_staffing(hub.total_mwh, len(plist))
        fleet = hub_to_fleet_cluster_config(
            hub=hub,
            template=scenario.site_template,
            n_field_techs=n_f,
            n_hv_techs=n_hv,
            cluster_name=ent,
        )
        mc = run_monte_carlo(fleet, region, scenario, n_replications=n_replications, base_seed=500 + idx * 40)
        avg_site_mwh = hub.total_mwh / len(plist)
        anon_id = f"Operator {market_label[:2]}-{idx + 1}"
        eia_entity_id = plist[0].entity_id
        print(
            f"  {anon_id:16s} (EIA {eia_entity_id:>6s}) | {len(plist):5d} | {hub.total_mwh:7.0f} | {avg_site_mwh:7.0f} | "
            f"{hub.mean_road_distance_miles:6.1f} | ${mc.mean_npv_usd_per_kwh:8.2f} | "
            f"${mc.mean_levelized_usd_per_kw_yr:6.2f}"
        )
        out_rows.append(
            {
                "market": market_label,
                "operator_id": anon_id,
                "eia_entity_id": eia_entity_id,
                "n_sites": len(plist),
                "total_mw": round(hub.total_mw, 1),
                "total_mwh": round(hub.total_mwh, 1),
                "avg_site_mwh": round(avg_site_mwh, 1),
                "mean_road_miles": round(hub.mean_road_distance_miles, 1),
                "max_road_miles": round(hub.max_road_distance_miles, 1),
                "n_field_techs": n_f,
                "n_hv_techs": n_hv,
                "npv_usd_per_kwh": round(mc.mean_npv_usd_per_kwh, 2),
                "levelized_usd_per_kw_yr": round(mc.mean_levelized_usd_per_kw_yr, 2),
                "mean_availability_pct": round(mc.mean_availability * 100.0, 3),
                "travel_usd_per_kwh": round(mc.mean_breakdown_usd_per_kwh["travel_per_diem"], 3),
                "labor_fixed_usd_per_kwh": round(mc.mean_breakdown_usd_per_kwh["labor_fixed"], 2),
            }
        )
    return out_rows


def main() -> None:
    tx_region, scenario = load_configs(TX_CFG, BASE_CFG)
    ca_region, _ = load_configs(CA_CFG, BASE_CFG)

    all_plants = load_eia860m_operating_bess(EIA_XLSX, min_mw=10.0)
    print(
        f"Loaded {len(all_plants)} operating U.S. utility-scale BESS plants (>=10 MW) from EIA-860M (Oct 2026): "
        f"{sum(p.nameplate_mw for p in all_plants)/1000:.2f} GW / "
        f"{sum(p.nameplate_mwh for p in all_plants)/1000:.2f} GWh"
    )

    by_ba: Dict[str, List[EIABESSPlant]] = defaultdict(list)
    for p in all_plants:
        by_ba[p.balancing_authority or p.state].append(p)
    top_bas = sorted(by_ba.items(), key=lambda kv: sum(x.nameplate_mwh for x in kv[1]), reverse=True)[:8]
    print("\nTop Balancing Authorities by Operating Utility BESS GWh (>=10 MW):")
    for ba, plist in top_bas:
        print(
            f"  - {ba:8s}: {len(plist):3d} sites | "
            f"{sum(x.nameplate_mw for x in plist)/1000:5.2f} GW | "
            f"{sum(x.nameplate_mwh for x in plist)/1000:6.2f} GWh"
        )

    ercot_plants = [p for p in all_plants if p.balancing_authority == "ERCO" or p.state == "TX"]
    caiso_plants = [p for p in all_plants if p.balancing_authority == "CISO" or p.state == "CA"]

    hub_results: List[Dict[str, object]] = []
    hub_results.extend(analyze_regional_hubs("ERCOT_TX", ercot_plants, n_hubs=4, region=tx_region, scenario=scenario))
    hub_results.extend(analyze_regional_hubs("CAISO_CA", caiso_plants, n_hubs=4, region=ca_region, scenario=scenario))

    entity_results: List[Dict[str, object]] = []
    entity_results.extend(analyze_top_entities("ERCOT_TX", ercot_plants, tx_region, scenario, min_sites=3, top_k=6))
    entity_results.extend(analyze_top_entities("CAISO_CA", caiso_plants, ca_region, scenario, min_sites=3, top_k=6))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "phase2_eia_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source": "EIA Form 860M (October 2026 Operating Generator Inventory)",
                "us_total_plants_ge_10mw": len(all_plants),
                "us_total_gw": round(sum(p.nameplate_mw for p in all_plants) / 1000.0, 2),
                "us_total_gwh": round(sum(p.nameplate_mwh for p in all_plants) / 1000.0, 2),
                "regional_hubs": hub_results,
                "entity_portfolios": entity_results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved full Phase 2 JSON output to: {out_file}")


if __name__ == "__main__":
    main()
