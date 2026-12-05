"""Two-echelon (on-site + regional hub + OEM) spare-parts inventory tracker."""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .schemas import FleetClusterConfig, ScenarioConfig, SubsystemSpec


@dataclass(frozen=True)
class SpareAllocationResult:
    parts_wait_hours: float
    direct_part_cost_usd: float
    expedite_freight_usd: float
    source_echelon: str  # "site", "hub", or "oem_stockout"


def _sample_lognormal_hours(mean_days: float, cv: float, rng: random.Random) -> float:
    mean_hr = max(1.0, mean_days * 24.0)
    if cv <= 0.0:
        return mean_hr
    sigma2 = math.log(1.0 + cv * cv)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean_hr) - 0.5 * sigma2
    return rng.lognormvariate(mu, sigma)


class TwoEchelonSparesInventory:
    """Tracks on-site and regional hub spare-parts base stock with asynchronous replenishment."""

    def __init__(
        self,
        cluster: FleetClusterConfig,
        scenario: ScenarioConfig,
    ) -> None:
        self.policy = scenario.spares_policy
        self.subsystems = scenario.subsystems
        self.site_stock: Dict[Tuple[str, str], int] = {}
        self.site_target: Dict[Tuple[str, str], int] = {}
        self.hub_stock: Dict[str, int] = {}
        self.hub_target: Dict[str, int] = {}
        # Min-heap of (arrival_hour, location_type, site_id_or_empty, subsystem_name)
        self._in_transit: List[Tuple[float, str, str, str]] = []

        for sub_name in self.subsystems:
            hub_qty = int(self.policy.hub_stock_units.get(sub_name, 0))
            self.hub_stock[sub_name] = hub_qty
            self.hub_target[sub_name] = hub_qty

        for site in cluster.sites:
            for sub_name in self.subsystems:
                pct = float(self.policy.site_stock_pct_of_units.get(sub_name, 0.0))
                units = site.unit_count_for(sub_name)
                qty = int(math.floor(units * pct + 1e-9))
                self.site_stock[(site.site_id, sub_name)] = qty
                self.site_target[(site.site_id, sub_name)] = qty

    def annual_carrying_cost_usd(self) -> float:
        """Annual holding cost on initial base-stock valuation (site + hub)."""
        total_inventory_value = 0.0
        for (_, sub_name), qty in self.site_target.items():
            total_inventory_value += qty * self.subsystems[sub_name].part_unit_cost_usd
        for sub_name, qty in self.hub_target.items():
            total_inventory_value += qty * self.subsystems[sub_name].part_unit_cost_usd
        return total_inventory_value * self.policy.annual_carrying_cost_rate

    def _receive_arrivals_up_to(self, current_hour: float) -> None:
        while self._in_transit and self._in_transit[0][0] <= current_hour:
            _, loc_type, site_id, sub_name = heapq.heappop(self._in_transit)
            if loc_type == "site":
                self.site_stock[(site_id, sub_name)] += 1
            else:
                self.hub_stock[sub_name] += 1

    def request_part(
        self,
        current_hour: float,
        year_index: int,
        site_id: str,
        spec: SubsystemSpec,
        rng: random.Random,
    ) -> SpareAllocationResult:
        self._receive_arrivals_up_to(current_hour)
        sub_name = spec.name
        lead_hours = _sample_lognormal_hours(
            spec.oem_lead_time_days_mean,
            spec.oem_lead_time_days_cv,
            rng,
        )
        in_warranty = year_index <= self.policy.oem_parts_warranty_years
        part_cost = 0.0 if in_warranty else spec.part_unit_cost_usd

        # Echelon 1: On-site critical spare
        if self.site_stock[(site_id, sub_name)] > 0:
            self.site_stock[(site_id, sub_name)] -= 1
            # Replenish site from hub if available, else order from OEM
            if self.hub_stock[sub_name] > 0:
                self.hub_stock[sub_name] -= 1
                heapq.heappush(
                    self._in_transit,
                    (current_hour + self.policy.hub_transfer_hours, "site", site_id, sub_name),
                )
                heapq.heappush(
                    self._in_transit,
                    (current_hour + lead_hours, "hub", "", sub_name),
                )
            else:
                heapq.heappush(
                    self._in_transit,
                    (current_hour + lead_hours, "site", site_id, sub_name),
                )
            return SpareAllocationResult(
                parts_wait_hours=0.0,
                direct_part_cost_usd=part_cost,
                expedite_freight_usd=0.0,
                source_echelon="site",
            )

        # Echelon 2: Regional hub shared pool
        if self.hub_stock[sub_name] > 0:
            self.hub_stock[sub_name] -= 1
            heapq.heappush(
                self._in_transit,
                (current_hour + lead_hours, "hub", "", sub_name),
            )
            return SpareAllocationResult(
                parts_wait_hours=self.policy.hub_transfer_hours,
                direct_part_cost_usd=part_cost,
                expedite_freight_usd=0.0,
                source_echelon="hub",
            )

        # Echelon 3: OEM stockout emergency order
        expedite = spec.part_unit_cost_usd * self.policy.expedite_freight_pct
        return SpareAllocationResult(
            parts_wait_hours=lead_hours,
            direct_part_cost_usd=part_cost,
            expedite_freight_usd=expedite,
            source_echelon="oem_stockout",
        )
