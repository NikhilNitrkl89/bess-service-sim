"""15-year financial rollup with divergent labor vs. parts escalators and NREL/PNNL parity checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .operations import AnnualOperationalMetrics
from .schemas import FleetClusterConfig, RegionConfig, ScenarioConfig


@dataclass(frozen=True)
class AnnualCashFlow:
    year_index: int
    discount_factor: float
    fixed_field_labor_usd: float
    overtime_labor_usd: float
    pm_consumables_usd: float
    cm_parts_and_freight_usd: float
    spares_carrying_usd: float
    travel_and_per_diem_usd: float
    roc_and_overhead_usd: float
    overhaul_usd: float
    ld_payout_usd: float
    total_nominal_real_usd: float
    total_pv_usd: float


@dataclass(frozen=True)
class FinancialSummary:
    horizon_years: int
    total_energy_kwh: float
    total_power_kw: float
    npv_total_usd: float
    npv_usd_per_kwh: float
    levelized_usd_per_kw_yr: float
    service_share_of_burdened_price_pct: float
    npv_breakdown_usd_per_kwh: Dict[str, float]
    mean_fleet_availability: float
    total_expected_ld_npv_usd_per_kwh: float
    any_severe_breach: bool
    field_tech_utilization_pct: float
    mean_triage_hr_per_roll: float
    mean_queue_hr_per_roll: float
    mean_travel_hr_per_roll: float
    mean_parts_hr_per_roll: float
    mean_wrench_hr_per_roll: float
    oem_stockout_rate_pct: float
    annual_truck_rolls: float
    pm_completion_pct: float  # Executed / scheduled PM hours (field + HV) over the horizon
    nrel_atb_fom_usd_per_kw_yr: float
    pnnl_routine_fom_usd_per_kw_yr: float
    annual_cash_flows: List[AnnualCashFlow]


def _annuity_factor(discount_rate: float, years: int) -> float:
    if discount_rate <= 0.0:
        return float(years)
    return (1.0 - (1.0 + discount_rate) ** (-years)) / discount_rate


def compute_financial_summary(
    cluster: FleetClusterConfig,
    region: RegionConfig,
    scenario: ScenarioConfig,
    annual_ops: List[AnnualOperationalMetrics],
    annual_spares_carrying_usd: float,
) -> FinancialSummary:
    fin = scenario.financials
    r = fin.real_discount_rate
    g_l = fin.real_labor_escalation_rate
    g_p = fin.real_parts_escalation_rate

    fleet_gwh = cluster.total_energy_mwh / 1000.0
    roc_ftes = max(fin.roc_min_fte, fleet_gwh * fin.roc_fte_per_gwh)

    base_field_payroll = cluster.n_field_techs * 2080.0 * region.field_tech_burdened_hr
    base_hv_payroll = cluster.n_hv_techs * 2080.0 * region.hv_tech_burdened_hr
    base_roc_payroll = roc_ftes * region.roc_engineer_annual_burdened
    base_fixed_overhead = fin.warehouse_fixed_cost_usd_yr + cluster.total_power_mw * fin.software_scada_usd_per_mw_yr

    cash_flows: List[AnnualCashFlow] = []
    pv_buckets: Dict[str, float] = {
        "labor_fixed": 0.0,
        "labor_overtime": 0.0,
        "pm_consumables": 0.0,
        "cm_parts_freight": 0.0,
        "spares_carrying": 0.0,
        "travel_per_diem": 0.0,
        "roc_overhead": 0.0,
        "major_overhaul": 0.0,
        "availability_lds": 0.0,
    }

    avail_values: List[float] = []
    any_severe_breach = False
    total_field_busy_hours = 0.0
    total_field_capacity_hours = cluster.n_field_techs * 2080.0 * scenario.horizon_years

    for op in annual_ops:
        y = op.year_index
        df = 1.0 / ((1.0 + r) ** y)
        labor_esc = (1.0 + g_l) ** (y - 1)
        parts_esc = (1.0 + g_p) ** (y - 1)

        fixed_labor = (base_field_payroll + base_hv_payroll) * labor_esc
        # FLSA weekly overtime (>40 hr/wk): additional hours beyond 2,080-hr base billed at full 1.5x rate
        ot_rate_mult = region.overtime_multiplier
        ot_labor = (
            op.cm_overtime_field_hours * region.field_tech_burdened_hr * ot_rate_mult
            + op.cm_overtime_hv_hours * region.hv_tech_burdened_hr * ot_rate_mult
        ) * labor_esc

        pm_cons = op.pm_consumables_usd * parts_esc
        cm_parts = (op.cm_parts_usd + op.expedite_freight_usd) * parts_esc
        carrying = annual_spares_carrying_usd * parts_esc
        travel = (op.travel_mileage_usd + op.travel_per_diem_usd) * labor_esc
        roc_oh = base_roc_payroll * labor_esc + base_fixed_overhead

        overhaul = 0.0
        if fin.include_pnnl_yr10_pcs_overhaul and y == 10:
            overhaul = cluster.total_power_kw * fin.pnnl_yr10_pcs_overhaul_usd_per_kw * parts_esc

        ld_total = sum(sc.ld_payout_usd for sc in op.site_contracts)
        for sc in op.site_contracts:
            avail_values.append(sc.availability)
            if sc.severe_breach:
                any_severe_breach = True

        total_field_busy_hours += op.actual_total_field_hours

        yr_total = (
            fixed_labor
            + ot_labor
            + pm_cons
            + cm_parts
            + carrying
            + travel
            + roc_oh
            + overhaul
            + ld_total
        )
        yr_pv = yr_total * df

        pv_buckets["labor_fixed"] += fixed_labor * df
        pv_buckets["labor_overtime"] += ot_labor * df
        pv_buckets["pm_consumables"] += pm_cons * df
        pv_buckets["cm_parts_freight"] += cm_parts * df
        pv_buckets["spares_carrying"] += carrying * df
        pv_buckets["travel_per_diem"] += travel * df
        pv_buckets["roc_overhead"] += roc_oh * df
        pv_buckets["major_overhaul"] += overhaul * df
        pv_buckets["availability_lds"] += ld_total * df

        cash_flows.append(
            AnnualCashFlow(
                year_index=y,
                discount_factor=df,
                fixed_field_labor_usd=fixed_labor,
                overtime_labor_usd=ot_labor,
                pm_consumables_usd=pm_cons,
                cm_parts_and_freight_usd=cm_parts,
                spares_carrying_usd=carrying,
                travel_and_per_diem_usd=travel,
                roc_and_overhead_usd=roc_oh,
                overhaul_usd=overhaul,
                ld_payout_usd=ld_total,
                total_nominal_real_usd=yr_total,
                total_pv_usd=yr_pv,
            )
        )

    npv_total = sum(cf.total_pv_usd for cf in cash_flows)
    npv_per_kwh = npv_total / max(1.0, cluster.total_energy_kwh)
    ann_factor = _annuity_factor(r, scenario.horizon_years)
    levelized_kw_yr = (npv_total / ann_factor) / max(1.0, cluster.total_power_kw)

    ref_capex = fin.reference_turnkey_capex_usd_per_kwh
    service_share_pct = 100.0 * npv_per_kwh / max(1e-9, ref_capex + npv_per_kwh)
    breakdown_per_kwh = {k: v / max(1.0, cluster.total_energy_kwh) for k, v in pv_buckets.items()}
    mean_avail = sum(avail_values) / max(1, len(avail_values))
    util_pct = 100.0 * total_field_busy_hours / max(1.0, total_field_capacity_hours)

    tot_rolls = sum(op.truck_rolls for op in annual_ops)
    tot_stockouts = sum(op.oem_stockouts for op in annual_ops)
    denom_rolls = float(max(1, tot_rolls))
    triage_hr = sum(op.total_triage_hours for op in annual_ops) / denom_rolls
    queue_hr = sum(op.total_queue_wait_hours for op in annual_ops) / denom_rolls
    travel_hr = sum(op.total_travel_hours for op in annual_ops) / denom_rolls
    parts_hr = sum(op.total_parts_wait_hours for op in annual_ops) / denom_rolls
    wrench_hr = sum(op.total_wrench_hours for op in annual_ops) / denom_rolls
    stockout_pct = 100.0 * tot_stockouts / denom_rolls
    rolls_per_yr = tot_rolls / max(1, scenario.horizon_years)
    pm_scheduled = sum(op.pm_field_hours + op.pm_hv_hours for op in annual_ops)
    pm_performed = sum(op.pm_field_hours_performed + op.pm_hv_hours_performed for op in annual_ops)
    pm_completion_pct = 100.0 * pm_performed / pm_scheduled if pm_scheduled > 0.0 else 100.0

    return FinancialSummary(
        horizon_years=scenario.horizon_years,
        total_energy_kwh=cluster.total_energy_kwh,
        total_power_kw=cluster.total_power_kw,
        npv_total_usd=npv_total,
        npv_usd_per_kwh=npv_per_kwh,
        levelized_usd_per_kw_yr=levelized_kw_yr,
        service_share_of_burdened_price_pct=service_share_pct,
        npv_breakdown_usd_per_kwh=breakdown_per_kwh,
        mean_fleet_availability=mean_avail,
        total_expected_ld_npv_usd_per_kwh=breakdown_per_kwh["availability_lds"],
        any_severe_breach=any_severe_breach,
        field_tech_utilization_pct=util_pct,
        mean_triage_hr_per_roll=triage_hr,
        mean_queue_hr_per_roll=queue_hr,
        mean_travel_hr_per_roll=travel_hr,
        mean_parts_hr_per_roll=parts_hr,
        mean_wrench_hr_per_roll=wrench_hr,
        oem_stockout_rate_pct=stockout_pct,
        annual_truck_rolls=rolls_per_yr,
        pm_completion_pct=pm_completion_pct,
        nrel_atb_fom_usd_per_kw_yr=fin.nrel_atb_fom_usd_per_kw_yr,
        pnnl_routine_fom_usd_per_kw_yr=fin.pnnl_routine_fom_usd_per_kw_yr,
        annual_cash_flows=cash_flows,
    )
