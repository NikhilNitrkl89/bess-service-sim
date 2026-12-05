"""Unit tests for Phase 3 staffing frontier, spares policy comparison, and dispatch optimization."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

from bess_service_sim.optimization import (
    compare_dispatch_and_ld_modes,
    compare_spares_policies,
    sweep_staffing_frontier,
)
from bess_service_sim.schemas import FleetClusterConfig, SiteConfig, load_configs

ROOT = Path(__file__).resolve().parents[1]
TX_CFG = ROOT / "configs" / "region_ercot_tx.json"
BASE_CFG = ROOT / "configs" / "baseline_bess_15yr.json"


class TestPhase3Optimization(unittest.TestCase):
    def setUp(self) -> None:
        self.tx_region, self.scenario = load_configs(TX_CFG, BASE_CFG)
        self.scenario_uncapped = replace(
            self.scenario,
            contract=replace(self.scenario.contract, annual_ld_cap_pct_of_fee=0.0),
        )
        sites_5 = [
            SiteConfig.from_template(f"S_{i}", self.scenario.site_template, distance_from_hub_miles=40.0 + 10.0 * i)
            for i in range(1, 6)
        ]
        self.cluster_n5 = FleetClusterConfig("TX_N5", sites_5, n_field_techs=3, n_hv_techs=1)

    def test_zero_spares_jit_has_higher_parts_wait_and_ld_than_hybrid(self) -> None:
        rows = compare_spares_policies(self.cluster_n5, self.tx_region, self.scenario_uncapped, n_replications=15, base_seed=401)
        by_name = {r.policy_name: r for r in rows}
        jit = by_name["Zero_Spares_JIT"]
        hybrid = by_name["Two_Echelon_Hybrid"]
        self.assertGreater(jit.mean_parts_hr_per_roll, hybrid.mean_parts_hr_per_roll * 5.0)
        self.assertGreater(jit.oem_stockout_rate_pct, 95.0)
        self.assertLess(hybrid.oem_stockout_rate_pct, 25.0)
        self.assertGreater(jit.expected_ld_usd_per_kwh, hybrid.expected_ld_usd_per_kwh)
        self.assertLess(hybrid.mean_npv_usd_per_kwh, jit.mean_npv_usd_per_kwh)

    def test_staffing_frontier_reduces_queue_wait_monotonically(self) -> None:
        pts = sweep_staffing_frontier(
            self.cluster_n5,
            self.tx_region,
            self.scenario_uncapped,
            field_tech_counts=[1, 3, 6],
            n_hv_techs=1,
            n_replications=12,
            base_seed=301,
        )
        self.assertEqual(len(pts), 3)
        self.assertGreaterEqual(pts[0].mean_queue_hr_per_roll, pts[2].mean_queue_hr_per_roll)
        self.assertLess(pts[0].fixed_service_usd_per_kwh, pts[2].fixed_service_usd_per_kwh)

    def test_dispatch_modes_all_execute(self) -> None:
        rows = compare_dispatch_and_ld_modes(
            replace(self.cluster_n5, n_field_techs=1),
            self.tx_region,
            self.scenario_uncapped,
            n_replications=8,
            base_seed=501,
        )
        self.assertEqual(len(rows), 6)
        modes = {(r.ld_mode, r.dispatch_policy) for r in rows}
        self.assertIn(("revenue_exposure", "ld_risk_aware"), modes)
        self.assertIn(("ltsa_fee_multiplier", "fifo"), modes)


if __name__ == "__main__":
    unittest.main()
