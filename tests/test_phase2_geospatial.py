"""Unit tests for Phase 2 EIA-860M geospatial ingestion and regional hub clustering."""

from __future__ import annotations

import unittest
from pathlib import Path

from bess_service_sim.geospatial import (
    cluster_plants_into_hubs,
    haversine_miles,
    hub_to_fleet_cluster_config,
    load_eia860m_operating_bess,
    road_distance_miles,
)
from bess_service_sim.runner import run_single_replication
from bess_service_sim.schemas import load_configs

ROOT = Path(__file__).resolve().parents[1]
EIA_XLSX = ROOT / "data" / "eia860m" / "october_generator2026.xlsx"
TX_CFG = ROOT / "configs" / "region_ercot_tx.json"
BASE_CFG = ROOT / "configs" / "baseline_bess_15yr.json"


class TestPhase2Geospatial(unittest.TestCase):
    def test_haversine_and_road_distance(self) -> None:
        # Austin (30.2672, -97.7431) to Houston (29.7604, -95.3698) is ~146.5 straight-line miles
        d_gc = haversine_miles(30.2672, -97.7431, 29.7604, -95.3698)
        self.assertGreater(d_gc, 140.0)
        self.assertLess(d_gc, 155.0)
        d_road = road_distance_miles(30.2672, -97.7431, 29.7604, -95.3698)
        self.assertGreater(d_road, d_gc)

    def test_eia860m_ingestion_and_hub_simulation(self) -> None:
        if not EIA_XLSX.exists():
            self.skipTest("EIA-860M workbook not downloaded")
        plants = load_eia860m_operating_bess(EIA_XLSX, min_mw=10.0)
        self.assertGreater(len(plants), 100)
        tx_plants = [p for p in plants if p.state == "TX"]
        self.assertGreater(len(tx_plants), 20)

        hubs = cluster_plants_into_hubs(tx_plants, n_hubs=3)
        self.assertEqual(len(hubs), 3)
        self.assertEqual(sum(len(h.plants) for h in hubs), len(tx_plants))

        tx_region, scenario = load_configs(TX_CFG, BASE_CFG)
        n_field = max(4, int(hubs[0].total_mwh / 450.0) + 1)
        n_hv = max(2, int(hubs[0].total_mwh / 2500.0) + 1)
        fleet_ok = hub_to_fleet_cluster_config(hubs[0], scenario.site_template, n_field_techs=n_field, n_hv_techs=n_hv)
        res_ok = run_single_replication(fleet_ok, tx_region, scenario, seed=99)
        self.assertGreater(res_ok.npv_usd_per_kwh, 0.0)
        self.assertGreater(res_ok.mean_fleet_availability, 0.95)

        # Deliberately under-staffing a multi-GWh hub must degrade availability via queue contention
        fleet_starved = hub_to_fleet_cluster_config(hubs[0], scenario.site_template, n_field_techs=2, n_hv_techs=1)
        res_starved = run_single_replication(fleet_starved, tx_region, scenario, seed=99)
        self.assertLess(res_starved.mean_fleet_availability, res_ok.mean_fleet_availability)


if __name__ == "__main__":
    unittest.main()
