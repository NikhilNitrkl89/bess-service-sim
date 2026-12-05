"""Typed configuration schemas and JSON loaders for bess_service_sim."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class RegionConfig:
    region_id: str
    region_name: str
    provenance_notes: str
    field_tech_base_wage_usd_hr: float
    hv_tech_base_wage_usd_hr: float
    roc_engineer_base_wage_usd_hr: float
    payroll_burden_multiplier: float
    overtime_multiplier: float
    mileage_rate_usd_per_mile: float
    lodging_per_diem_usd_night: float
    meals_per_diem_usd_day: float
    overnight_distance_threshold_miles: float
    average_drive_speed_mph: float
    climate_thermal_stress_factor: float
    regular_hours_per_week: float = 40.0
    max_hours_per_week: float = 60.0
    max_hours_per_year: float = 2496.0

    @property
    def field_tech_burdened_hr(self) -> float:
        return self.field_tech_base_wage_usd_hr * self.payroll_burden_multiplier

    @property
    def hv_tech_burdened_hr(self) -> float:
        return self.hv_tech_base_wage_usd_hr * self.payroll_burden_multiplier

    @property
    def roc_engineer_annual_burdened(self) -> float:
        return self.roc_engineer_base_wage_usd_hr * 2080.0 * self.payroll_burden_multiplier


@dataclass(frozen=True)
class SiteTemplate:
    rated_power_mw: float
    rated_energy_mwh: float
    n_enclosures: int
    n_pcs_units: int
    n_hvac_units: int
    n_bms_enclosure_units: int
    n_battery_modules: int
    n_mv_feeders: int
    n_main_transformers: int
    n_site_controllers: int = 1


@dataclass(frozen=True)
class SiteConfig:
    site_id: str
    rated_power_mw: float
    rated_energy_mwh: float
    distance_from_hub_miles: float
    n_enclosures: int
    n_pcs_units: int
    n_hvac_units: int
    n_bms_enclosure_units: int
    n_battery_modules: int
    n_mv_feeders: int
    n_main_transformers: int
    n_site_controllers: int = 1
    latitude: float | None = None
    longitude: float | None = None

    @classmethod
    def from_template(
        cls,
        site_id: str,
        template: SiteTemplate,
        distance_from_hub_miles: float,
        scale_factor: float = 1.0,
        latitude: float | None = None,
        longitude: float | None = None,
    ) -> "SiteConfig":
        return cls(
            site_id=site_id,
            rated_power_mw=template.rated_power_mw * scale_factor,
            rated_energy_mwh=template.rated_energy_mwh * scale_factor,
            distance_from_hub_miles=distance_from_hub_miles,
            n_enclosures=max(1, round(template.n_enclosures * scale_factor)),
            n_pcs_units=max(1, round(template.n_pcs_units * scale_factor)),
            n_hvac_units=max(1, round(template.n_hvac_units * scale_factor)),
            n_bms_enclosure_units=max(1, round(template.n_bms_enclosure_units * scale_factor)),
            n_battery_modules=max(1, round(template.n_battery_modules * scale_factor)),
            n_mv_feeders=max(1, round(template.n_mv_feeders * scale_factor)),
            n_main_transformers=max(1, round(template.n_main_transformers * max(1.0, scale_factor))),
            n_site_controllers=template.n_site_controllers,
            latitude=latitude,
            longitude=longitude,
        )

    def unit_count_for(self, subsystem_name: str) -> int:
        mapping = {
            "pcs": self.n_pcs_units,
            "hvac": self.n_hvac_units,
            "bms": self.n_bms_enclosure_units,
            "battery_module": self.n_battery_modules,
            "mv_feeder": self.n_mv_feeders,
            "main_transformer": self.n_main_transformers,
            "site_controller": self.n_site_controllers,
        }
        if subsystem_name not in mapping:
            raise KeyError(f"Unknown subsystem: {subsystem_name}")
        return mapping[subsystem_name]


@dataclass(frozen=True)
class SubsystemSpec:
    name: str
    weibull_shape: float
    annual_hazard_base: float
    climate_sensitive: bool
    remote_reset_prob: float
    triage_hours: float
    wrench_hours: float
    tech_tier: str  # "field" or "hv"
    part_unit_cost_usd: float
    oem_lead_time_days_mean: float
    oem_lead_time_days_cv: float
    capacity_impact_mode: str
    provenance: str


@dataclass(frozen=True)
class PMConfig:
    annual_pm_hours_per_enclosure: float
    annual_pm_consumables_per_enclosure_usd: float
    annual_pm_site_downtime_euh_hours: float
    major_pm_interval_years: int
    major_pm_extra_hours_per_enclosure: float
    major_pm_hv_crew_hours: float
    major_pm_consumables_per_enclosure_usd: float
    major_pm_extra_site_downtime_euh_hours: float
    # PM blocks yield to waiting CM for at most this many days past their scheduled date; after that they
    # outrank waiting CM for the next free technician and may be worked at any hour within the hour caps
    # (PM is never dropped).
    max_pm_deferral_days: float = 30.0


@dataclass(frozen=True)
class SparesPolicyConfig:
    site_stock_pct_of_units: Dict[str, float]
    hub_stock_units: Dict[str, int]
    hub_transfer_hours: float
    annual_carrying_cost_rate: float
    expedite_freight_pct: float
    oem_parts_warranty_years: int


@dataclass(frozen=True)
class ContractConfig:
    guaranteed_availability: float
    excused_pm_cap_hours_per_year: float
    ld_mode: str  # "revenue_exposure" or "ltsa_fee_multiplier"
    revenue_ld_rate_usd_per_mwh: float
    annual_ltsa_fee_usd_per_kw_yr: float
    ltsa_ld_multiplier: float
    annual_ld_cap_pct_of_fee: float
    severe_breach_availability_floor: float
    dispatch_policy: str  # "fifo", "mw_weighted", "ld_risk_aware"
    ld_priority_alpha: float
    ld_warning_buffer: float


@dataclass(frozen=True)
class FinancialConfig:
    real_discount_rate: float
    real_labor_escalation_rate: float
    real_parts_escalation_rate: float
    roc_fte_per_gwh: float
    roc_min_fte: float
    warehouse_fixed_cost_usd_yr: float
    software_scada_usd_per_mw_yr: float
    include_pnnl_yr10_pcs_overhaul: bool
    pnnl_yr10_pcs_overhaul_usd_per_kw: float
    reference_turnkey_capex_usd_per_kwh: float
    nrel_atb_fom_usd_per_kw_yr: float
    pnnl_routine_fom_usd_per_kw_yr: float


@dataclass(frozen=True)
class FleetClusterConfig:
    cluster_name: str
    sites: List[SiteConfig]
    n_field_techs: int
    n_hv_techs: int

    @property
    def total_power_mw(self) -> float:
        return sum(s.rated_power_mw for s in self.sites)

    @property
    def total_energy_mwh(self) -> float:
        return sum(s.rated_energy_mwh for s in self.sites)

    @property
    def total_energy_kwh(self) -> float:
        return self.total_energy_mwh * 1000.0

    @property
    def total_power_kw(self) -> float:
        return self.total_power_mw * 1000.0


@dataclass(frozen=True)
class ScenarioConfig:
    scenario_name: str
    horizon_years: int
    site_template: SiteTemplate
    subsystems: Dict[str, SubsystemSpec]
    preventive_maintenance: PMConfig
    spares_policy: SparesPolicyConfig
    contract: ContractConfig
    financials: FinancialConfig


def load_configs(
    region_path: str | Path,
    scenario_path: str | Path,
) -> tuple[RegionConfig, ScenarioConfig]:
    with open(region_path, "r", encoding="utf-8") as f:
        r_raw = json.load(f)
    with open(scenario_path, "r", encoding="utf-8") as f:
        s_raw = json.load(f)

    region = RegionConfig(**r_raw)
    subsystems = {
        name: SubsystemSpec(name=name, **spec)
        for name, spec in s_raw["subsystems"].items()
    }
    scenario = ScenarioConfig(
        scenario_name=s_raw["scenario_name"],
        horizon_years=s_raw["horizon_years"],
        site_template=SiteTemplate(**s_raw["site_template"]),
        subsystems=subsystems,
        preventive_maintenance=PMConfig(**s_raw["preventive_maintenance"]),
        spares_policy=SparesPolicyConfig(**s_raw["spares_policy"]),
        contract=ContractConfig(**s_raw["contract"]),
        financials=FinancialConfig(**s_raw["financials"]),
    )
    return region, scenario
