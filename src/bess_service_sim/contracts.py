"""Contractual capacity-weighted availability and dual-mode Liquidated Damages (LD) engine."""

from __future__ import annotations

from dataclasses import dataclass

from .reliability import HOURS_PER_YEAR
from .schemas import ContractConfig, SiteConfig


@dataclass(frozen=True)
class AnnualSiteContractResult:
    site_id: str
    year_index: int
    forced_euh_hours: float
    planned_pm_euh_hours: float
    excused_pm_hours: float
    pm_overrun_hours: float
    availability: float
    shortfall: float
    ld_payout_usd: float
    ld_capped: bool
    severe_breach: bool


def evaluate_site_year_contract(
    site: SiteConfig,
    year_index: int,
    forced_euh_hours: float,
    planned_pm_euh_hours: float,
    contract: ContractConfig,
    period_hours: float = HOURS_PER_YEAR,
) -> AnnualSiteContractResult:
    """Compute exact capacity-weighted availability and asymmetric LD payout."""
    excused_pm = min(planned_pm_euh_hours, contract.excused_pm_cap_hours_per_year)
    pm_overrun = max(0.0, planned_pm_euh_hours - contract.excused_pm_cap_hours_per_year)
    denom = max(1.0, period_hours - excused_pm)
    effective_unavailable = max(0.0, forced_euh_hours + pm_overrun)
    availability = max(0.0, min(1.0, 1.0 - (effective_unavailable / denom)))

    shortfall = max(0.0, contract.guaranteed_availability - availability)
    annual_ltsa_fee = site.rated_power_mw * 1000.0 * contract.annual_ltsa_fee_usd_per_kw_yr
    ld_cap_usd = annual_ltsa_fee * contract.annual_ld_cap_pct_of_fee

    if shortfall <= 0.0:
        raw_ld = 0.0
    elif contract.ld_mode == "revenue_exposure":
        raw_ld = site.rated_power_mw * shortfall * period_hours * contract.revenue_ld_rate_usd_per_mwh
    elif contract.ld_mode == "ltsa_fee_multiplier":
        raw_ld = annual_ltsa_fee * (shortfall / contract.guaranteed_availability) * contract.ltsa_ld_multiplier
    else:
        raise ValueError(f"Unsupported ld_mode: {contract.ld_mode}")

    if ld_cap_usd > 0.0 and raw_ld > ld_cap_usd:
        ld_payout = ld_cap_usd
        ld_capped = True
    else:
        ld_payout = raw_ld
        ld_capped = False

    severe_breach = availability < contract.severe_breach_availability_floor
    return AnnualSiteContractResult(
        site_id=site.site_id,
        year_index=year_index,
        forced_euh_hours=forced_euh_hours,
        planned_pm_euh_hours=planned_pm_euh_hours,
        excused_pm_hours=excused_pm,
        pm_overrun_hours=pm_overrun,
        availability=availability,
        shortfall=shortfall,
        ld_payout_usd=ld_payout,
        ld_capped=ld_capped,
        severe_breach=severe_breach,
    )
