"""Unit tests for Phase 1 BESS service organization simulator."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

from bess_service_sim.contracts import evaluate_site_year_contract
from bess_service_sim.runner import run_monte_carlo, run_single_replication
from bess_service_sim.schemas import FleetClusterConfig, SiteConfig, load_configs
from bess_service_sim.sensitivity import run_tornado_sensitivity

ROOT = Path(__file__).resolve().parents[1]
TX_CFG = ROOT / "configs" / "region_ercot_tx.json"
CA_CFG = ROOT / "configs" / "region_caiso_ca.json"
BASE_CFG = ROOT / "configs" / "baseline_bess_15yr.json"


class TestPhase1Model(unittest.TestCase):
    def setUp(self) -> None:
        self.tx_region, self.scenario = load_configs(TX_CFG, BASE_CFG)
        self.ca_region, _ = load_configs(CA_CFG, BASE_CFG)
        self.single_site = SiteConfig.from_template(
            site_id="TX_SITE_01",
            template=self.scenario.site_template,
            distance_from_hub_miles=60.0,
        )
        self.single_cluster = FleetClusterConfig(
            cluster_name="TX_N1",
            sites=[self.single_site],
            n_field_techs=2,
            n_hv_techs=1,
        )

    def test_availability_and_pm_carveout_cap(self) -> None:
        # 24 hrs PM within 168 hr cap -> fully excused, 0 forced EUH -> 100% availability, $0 LD
        res_clean = evaluate_site_year_contract(
            site=self.single_site,
            year_index=1,
            forced_euh_hours=0.0,
            planned_pm_euh_hours=24.0,
            contract=self.scenario.contract,
        )
        self.assertAlmostEqual(res_clean.availability, 1.0, places=6)
        self.assertEqual(res_clean.ld_payout_usd, 0.0)
        self.assertEqual(res_clean.pm_overrun_hours, 0.0)

        # PM overrun beyond 168 hr cap reduces availability
        res_overrun = evaluate_site_year_contract(
            site=self.single_site,
            year_index=1,
            forced_euh_hours=200.0,
            planned_pm_euh_hours=200.0,  # 32 hrs overrun
            contract=self.scenario.contract,
        )
        expected_avail = 1.0 - (232.0 / (8760.0 - 168.0))
        self.assertAlmostEqual(res_overrun.availability, expected_avail, places=6)
        self.assertGreater(res_overrun.ld_payout_usd, 0.0)

    def test_ld_modes_and_caps(self) -> None:
        # Severe outage (1000 forced EUH -> ~88.5% avail) triggers LD cap and severe breach flag
        res_rev = evaluate_site_year_contract(
            site=self.single_site,
            year_index=1,
            forced_euh_hours=1000.0,
            planned_pm_euh_hours=24.0,
            contract=self.scenario.contract,
        )
        self.assertTrue(res_rev.ld_capped)
        self.assertTrue(res_rev.severe_breach)
        expected_cap = 100_000.0 * 10.0 * 0.25  # 100,000 kW * $10/kW-yr * 25% = $250,000
        self.assertAlmostEqual(res_rev.ld_payout_usd, expected_cap, places=2)

        # Mode B (LTSA fee multiplier)
        contract_b = replace(self.scenario.contract, ld_mode="ltsa_fee_multiplier")
        res_b = evaluate_site_year_contract(
            site=self.single_site,
            year_index=1,
            forced_euh_hours=300.0,
            planned_pm_euh_hours=24.0,
            contract=contract_b,
        )
        self.assertGreater(res_b.ld_payout_usd, 0.0)
        self.assertLessEqual(res_b.ld_payout_usd, expected_cap)

    def test_seed_determinism(self) -> None:
        r1 = run_single_replication(self.single_cluster, self.tx_region, self.scenario, seed=1234)
        r2 = run_single_replication(self.single_cluster, self.tx_region, self.scenario, seed=1234)
        self.assertEqual(r1.npv_usd_per_kwh, r2.npv_usd_per_kwh)
        self.assertEqual(r1.mean_fleet_availability, r2.mean_fleet_availability)
        self.assertAlmostEqual(
            sum(r1.npv_breakdown_usd_per_kwh.values()),
            r1.npv_usd_per_kwh,
            places=8,
        )

    def test_fleet_clustering_economies_of_scale(self) -> None:
        # 5 sites sharing 5 field techs + 1 HV tech should achieve lower $/kWh than N=1 with 2 field + 1 HV
        sites_5 = [
            SiteConfig.from_template(
                site_id=f"TX_SITE_{i:02d}",
                template=self.scenario.site_template,
                distance_from_hub_miles=30.0 + 15.0 * i,
            )
            for i in range(1, 6)
        ]
        cluster_5 = FleetClusterConfig(
            cluster_name="TX_N5",
            sites=sites_5,
            n_field_techs=5,
            n_hv_techs=1,
        )
        mc_n1 = run_monte_carlo(self.single_cluster, self.tx_region, self.scenario, n_replications=20, base_seed=42)
        mc_n5 = run_monte_carlo(cluster_5, self.tx_region, self.scenario, n_replications=20, base_seed=42)
        self.assertLess(mc_n5.mean_npv_usd_per_kwh, mc_n1.mean_npv_usd_per_kwh)

    def test_california_higher_labor_cost_than_texas(self) -> None:
        mc_tx = run_monte_carlo(self.single_cluster, self.tx_region, self.scenario, n_replications=20, base_seed=42)
        mc_ca = run_monte_carlo(self.single_cluster, self.ca_region, self.scenario, n_replications=20, base_seed=42)
        self.assertGreater(
            mc_ca.mean_breakdown_usd_per_kwh["labor_fixed"],
            mc_tx.mean_breakdown_usd_per_kwh["labor_fixed"],
        )

    def test_tornado_sensitivity_runs_and_sorts(self) -> None:
        rows = run_tornado_sensitivity(
            self.single_cluster,
            self.tx_region,
            self.scenario,
            n_replications=10,
            base_seed=77,
        )
        self.assertGreaterEqual(len(rows), 5)
        for i in range(len(rows) - 1):
            self.assertGreaterEqual(rows[i].swing_usd_per_kwh, rows[i + 1].swing_usd_per_kwh)


if __name__ == "__main__":
    unittest.main()
