"""One-at-a-time (OAT) Tornado sensitivity engine using common random numbers (CRN)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, List, Tuple

from .runner import run_monte_carlo
from .schemas import FleetClusterConfig, RegionConfig, ScenarioConfig


@dataclass(frozen=True)
class TornadoRow:
    parameter_label: str
    low_label: str
    high_label: str
    baseline_usd_per_kwh: float
    low_usd_per_kwh: float
    high_usd_per_kwh: float
    swing_usd_per_kwh: float


def _scale_subsystems(scenario: ScenarioConfig, factor: float) -> ScenarioConfig:
    scaled = {
        k: replace(v, annual_hazard_base=v.annual_hazard_base * factor)
        for k, v in scenario.subsystems.items()
    }
    return replace(scenario, subsystems=scaled)


def _set_remote_reset_scale(scenario: ScenarioConfig, new_pcs_bms_prob: float) -> ScenarioConfig:
    updated = {}
    for k, v in scenario.subsystems.items():
        if k in ("pcs", "bms"):
            updated[k] = replace(v, remote_reset_prob=new_pcs_bms_prob)
        else:
            updated[k] = v
    return replace(scenario, subsystems=updated)


def _scale_oem_lead_time(scenario: ScenarioConfig, factor: float) -> ScenarioConfig:
    updated = {
        k: replace(v, oem_lead_time_days_mean=v.oem_lead_time_days_mean * factor)
        for k, v in scenario.subsystems.items()
    }
    return replace(scenario, subsystems=updated)


def run_tornado_sensitivity(
    cluster: FleetClusterConfig,
    region: RegionConfig,
    scenario: ScenarioConfig,
    n_replications: int = 30,
    base_seed: int = 100,
) -> List[TornadoRow]:
    """Run common-random-number OAT Tornado sweeps across key tagged uncertainty levers."""
    base_mc = run_monte_carlo(cluster, region, scenario, n_replications=n_replications, base_seed=base_seed)
    base_val = base_mc.mean_npv_usd_per_kwh

    # Each entry: (label, low_str, high_str, mutator_low, mutator_high)
    Mutator = Callable[
        [FleetClusterConfig, RegionConfig, ScenarioConfig],
        Tuple[FleetClusterConfig, RegionConfig, ScenarioConfig],
    ]
    sweeps: List[Tuple[str, str, str, Mutator, Mutator]] = [
        (
            "Subsystem Failure Rates (All)",
            "-50%",
            "+100%",
            lambda c, r, s: (c, r, _scale_subsystems(s, 0.5)),
            lambda c, r, s: (c, r, _scale_subsystems(s, 2.0)),
        ),
        (
            "Real Labor Escalation Rate",
            "0.0%/yr",
            "+3.5%/yr",
            lambda c, r, s: (c, r, replace(s, financials=replace(s.financials, real_labor_escalation_rate=0.0))),
            lambda c, r, s: (c, r, replace(s, financials=replace(s.financials, real_labor_escalation_rate=0.035))),
        ),
        (
            "Real Discount Rate (WACC)",
            "5.0%",
            "10.0%",
            lambda c, r, s: (c, r, replace(s, financials=replace(s.financials, real_discount_rate=0.05))),
            lambda c, r, s: (c, r, replace(s, financials=replace(s.financials, real_discount_rate=0.10))),
        ),
        (
            "Remote ROC Resolution Share",
            "20%",
            "65%",
            lambda c, r, s: (c, r, _set_remote_reset_scale(s, 0.20)),
            lambda c, r, s: (c, r, _set_remote_reset_scale(s, 0.65)),
        ),
        (
            "Guaranteed Availability Target",
            "97.0%",
            "99.0%",
            lambda c, r, s: (c, r, replace(s, contract=replace(s.contract, guaranteed_availability=0.97))),
            lambda c, r, s: (c, r, replace(s, contract=replace(s.contract, guaranteed_availability=0.99))),
        ),
        (
            "OEM Spare Parts Lead Time",
            "0.5x",
            "2.5x",
            lambda c, r, s: (c, r, _scale_oem_lead_time(s, 0.5)),
            lambda c, r, s: (c, r, _scale_oem_lead_time(s, 2.5)),
        ),
        (
            "Site-to-Hub Distance",
            "0.5x",
            "2.0x",
            lambda c, r, s: (
                replace(
                    c,
                    sites=[replace(st, distance_from_hub_miles=st.distance_from_hub_miles * 0.5) for st in c.sites],
                ),
                r,
                s,
            ),
            lambda c, r, s: (
                replace(
                    c,
                    sites=[replace(st, distance_from_hub_miles=st.distance_from_hub_miles * 2.0) for st in c.sites],
                ),
                r,
                s,
            ),
        ),
        (
            "Real Hardware/Parts Price Trend",
            "-5.0%/yr",
            "+1.0%/yr",
            lambda c, r, s: (c, r, replace(s, financials=replace(s.financials, real_parts_escalation_rate=-0.05))),
            lambda c, r, s: (c, r, replace(s, financials=replace(s.financials, real_parts_escalation_rate=0.01))),
        ),
    ]

    rows: List[TornadoRow] = []
    for label, lo_lbl, hi_lbl, fn_lo, fn_hi in sweeps:
        c_lo, r_lo, s_lo = fn_lo(cluster, region, scenario)
        c_hi, r_hi, s_hi = fn_hi(cluster, region, scenario)
        val_lo = run_monte_carlo(c_lo, r_lo, s_lo, n_replications=n_replications, base_seed=base_seed).mean_npv_usd_per_kwh
        val_hi = run_monte_carlo(c_hi, r_hi, s_hi, n_replications=n_replications, base_seed=base_seed).mean_npv_usd_per_kwh
        swing = abs(val_hi - val_lo)
        rows.append(
            TornadoRow(
                parameter_label=label,
                low_label=lo_lbl,
                high_label=hi_lbl,
                baseline_usd_per_kwh=base_val,
                low_usd_per_kwh=val_lo,
                high_usd_per_kwh=val_hi,
                swing_usd_per_kwh=swing,
            )
        )

    rows.sort(key=lambda x: x.swing_usd_per_kwh, reverse=True)
    return rows
