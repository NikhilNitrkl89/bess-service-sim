"""EIA-860M utility-scale BESS ingestion, Haversine road routing, and regional hub clustering."""

from __future__ import annotations

import math
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .schemas import FleetClusterConfig, SiteConfig, SiteTemplate

EARTH_RADIUS_MILES = 3958.7613
DEFAULT_ROAD_CIRCUITY = 1.22  # Standard U.S. road-network circuity multiplier over great-circle distance
_CELL_REF_RE = re.compile(r"^([A-Z]+)")
_XML_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


@dataclass(frozen=True)
class EIABESSPlant:
    plant_id: str
    plant_name: str
    entity_id: str
    entity_name: str
    state: str
    county: str
    balancing_authority: str
    nameplate_mw: float
    nameplate_mwh: float
    duration_hours: float
    latitude: float
    longitude: float
    earliest_operating_year: int | None
    generator_count: int


@dataclass(frozen=True)
class ServiceHubCluster:
    hub_id: str
    hub_latitude: float
    hub_longitude: float
    anchor_site_name: str
    plants: List[EIABESSPlant]
    mean_road_distance_miles: float
    max_road_distance_miles: float
    total_mw: float
    total_mwh: float


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _parse_float(val: str) -> Optional[float]:
    s = val.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_int(val: str) -> Optional[int]:
    f = _parse_float(val)
    return int(round(f)) if f is not None else None


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * math.asin(min(1.0, math.sqrt(a)))


def road_distance_miles(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    circuity_factor: float = DEFAULT_ROAD_CIRCUITY,
) -> float:
    return haversine_miles(lat1, lon1, lat2, lon2) * circuity_factor


def load_eia860m_operating_bess(
    xlsx_path: str | Path,
    min_mw: float = 10.0,
    require_mwh: bool = False,
    fallback_duration_hours: float = 2.0,
) -> List[EIABESSPlant]:
    """Stream-parse official EIA-860M Operating sheet and aggregate battery plants (Prime Mover = BA).

    Uses pure Python stdlib (zipfile + ElementTree) for zero-dependency reproducibility.
    """
    path = Path(xlsx_path)
    if not path.exists():
        raise FileNotFoundError(f"EIA-860M workbook not found: {path}")

    with zipfile.ZipFile(path, "r") as zf:
        # Load shared strings table
        ns_map = {"m": _XML_NS}
        ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        shared_strings = ["".join(si.itertext()) for si in ss_root.findall("m:si", ns_map)]

        # Locate Operating sheet (sheet1.xml in EIA-860M)
        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in rels_root
            if "Id" in rel.attrib and "Target" in rel.attrib
        }
        target_sheet = "worksheets/sheet1.xml"
        r_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        for s_elem in wb_root.findall(".//m:sheet", ns_map):
            if s_elem.attrib.get("name", "").strip().lower() == "operating":
                rid = s_elem.attrib.get(r_ns)
                if rid and rid in rid_to_target:
                    target_sheet = rid_to_target[rid].lstrip("/")
                break
        if not target_sheet.startswith("xl/"):
            target_sheet = "xl/" + target_sheet

        header_idx: Dict[str, int] = {}
        plant_accum: Dict[str, Dict[str, object]] = {}

        v_tag = f"{{{_XML_NS}}}v"
        is_tag = f"{{{_XML_NS}}}is"

        with zf.open(target_sheet) as sf:
            for _, elem in ET.iterparse(sf, events=("end",)):
                if not elem.tag.endswith("}row"):
                    continue

                row_dict: Dict[int, str] = {}
                for cell in elem:
                    ref = cell.attrib.get("r", "")
                    m = _CELL_REF_RE.match(ref)
                    if not m:
                        continue
                    col_i = _col_letters_to_index(m.group(1))
                    ctype = cell.attrib.get("t")
                    if ctype == "inlineStr":
                        is_el = cell.find(is_tag)
                        val = "".join(is_el.itertext()) if is_el is not None else ""
                    else:
                        v_el = cell.find(v_tag)
                        if v_el is None or v_el.text is None:
                            val = ""
                        elif ctype == "s":
                            val = shared_strings[int(v_el.text)]
                        else:
                            val = v_el.text
                    row_dict[col_i] = val
                elem.clear()

                if not header_idx:
                    vals_lower = {c: v.strip() for c, v in row_dict.items()}
                    if "Entity Name" in vals_lower.values() and "Prime Mover Code" in vals_lower.values():
                        header_idx = {v: c for c, v in vals_lower.items()}
                    continue

                pm = row_dict.get(header_idx.get("Prime Mover Code", -1), "").strip()
                es = row_dict.get(header_idx.get("Energy Source Code", -1), "").strip()
                if pm != "BA" and es != "MWH":
                    continue

                lat = _parse_float(row_dict.get(header_idx.get("Latitude", -1), ""))
                lon = _parse_float(row_dict.get(header_idx.get("Longitude", -1), ""))
                mw = _parse_float(row_dict.get(header_idx.get("Nameplate Capacity (MW)", -1), ""))
                mwh = _parse_float(row_dict.get(header_idx.get("Nameplate Energy Capacity (MWh)", -1), ""))
                if lat is None or lon is None or mw is None or mw <= 0.0:
                    continue
                if require_mwh and (mwh is None or mwh <= 0.0):
                    continue

                plant_id = row_dict.get(header_idx.get("Plant ID", -1), "").strip()
                if not plant_id:
                    continue

                op_yr = _parse_int(row_dict.get(header_idx.get("Operating Year", -1), ""))
                mwh_eff = mwh if (mwh is not None and mwh > 0.0) else (mw * fallback_duration_hours)

                if plant_id not in plant_accum:
                    plant_accum[plant_id] = {
                        "plant_id": plant_id,
                        "plant_name": row_dict.get(header_idx.get("Plant Name", -1), "").strip(),
                        "entity_id": row_dict.get(header_idx.get("Entity ID", -1), "").strip(),
                        "entity_name": row_dict.get(header_idx.get("Entity Name", -1), "").strip(),
                        "state": row_dict.get(header_idx.get("Plant State", -1), "").strip(),
                        "county": row_dict.get(header_idx.get("County", -1), "").strip(),
                        "ba": row_dict.get(header_idx.get("Balancing Authority Code", -1), "").strip(),
                        "mw": mw,
                        "mwh": mwh_eff,
                        "lat": lat,
                        "lon": lon,
                        "op_yr": op_yr,
                        "gen_count": 1,
                    }
                else:
                    rec = plant_accum[plant_id]
                    rec["mw"] = float(rec["mw"]) + mw
                    rec["mwh"] = float(rec["mwh"]) + mwh_eff
                    rec["gen_count"] = int(rec["gen_count"]) + 1
                    prev_yr = rec["op_yr"]
                    if op_yr is not None and (prev_yr is None or op_yr < int(prev_yr)):
                        rec["op_yr"] = op_yr

    plants: List[EIABESSPlant] = []
    for rec in plant_accum.values():
        mw_tot = float(rec["mw"])
        mwh_tot = float(rec["mwh"])
        if mw_tot < min_mw:
            continue
        plants.append(
            EIABESSPlant(
                plant_id=str(rec["plant_id"]),
                plant_name=str(rec["plant_name"]),
                entity_id=str(rec["entity_id"]),
                entity_name=str(rec["entity_name"]),
                state=str(rec["state"]),
                county=str(rec["county"]),
                balancing_authority=str(rec["ba"]),
                nameplate_mw=mw_tot,
                nameplate_mwh=mwh_tot,
                duration_hours=mwh_tot / max(1e-9, mw_tot),
                latitude=float(rec["lat"]),
                longitude=float(rec["lon"]),
                earliest_operating_year=rec["op_yr"] if rec["op_yr"] is None else int(rec["op_yr"]),
                generator_count=int(rec["gen_count"]),
            )
        )

    plants.sort(key=lambda p: p.nameplate_mwh, reverse=True)
    return plants


def cluster_plants_into_hubs(
    plants: Sequence[EIABESSPlant],
    n_hubs: int,
    circuity_factor: float = DEFAULT_ROAD_CIRCUITY,
    max_iterations: int = 30,
) -> List[ServiceHubCluster]:
    """Capacity-weighted k-medoids (PAM-style) hub placement minimizing MWh-weighted road distance."""
    if not plants:
        return []
    k = max(1, min(n_hubs, len(plants)))

    # Deterministic k-means++ style initialization seeded by largest-MWh plant first
    medoids: List[int] = [0]
    while len(medoids) < k:
        best_idx = -1
        best_score = -1.0
        for i, p in enumerate(plants):
            if i in medoids:
                continue
            min_d = min(
                road_distance_miles(p.latitude, p.longitude, plants[m].latitude, plants[m].longitude, circuity_factor)
                for m in medoids
            )
            score = min_d * p.nameplate_mwh
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx < 0:
            break
        medoids.append(best_idx)

    assignments: List[int] = [0] * len(plants)
    for _ in range(max_iterations):
        # Assign each plant to nearest medoid
        changed = False
        for i, p in enumerate(plants):
            nearest_c = min(
                range(len(medoids)),
                key=lambda c: road_distance_miles(
                    p.latitude, p.longitude, plants[medoids[c]].latitude, plants[medoids[c]].longitude, circuity_factor
                ),
            )
            if assignments[i] != nearest_c:
                assignments[i] = nearest_c
                changed = True

        # Recompute optimal medoid within each cluster minimizing MWh-weighted road distance
        new_medoids = list(medoids)
        for c in range(len(medoids)):
            members = [i for i, a in enumerate(assignments) if a == c]
            if not members:
                continue
            best_m = min(
                members,
                key=lambda cand: sum(
                    plants[j].nameplate_mwh
                    * road_distance_miles(
                        plants[cand].latitude,
                        plants[cand].longitude,
                        plants[j].latitude,
                        plants[j].longitude,
                        circuity_factor,
                    )
                    for j in members
                ),
            )
            new_medoids[c] = best_m

        if new_medoids == medoids and not changed:
            break
        medoids = new_medoids

    hubs: List[ServiceHubCluster] = []
    for c, m_idx in enumerate(medoids):
        member_plants = [plants[i] for i, a in enumerate(assignments) if a == c]
        if not member_plants:
            continue
        anchor = plants[m_idx]
        dists = [
            road_distance_miles(anchor.latitude, anchor.longitude, p.latitude, p.longitude, circuity_factor)
            for p in member_plants
        ]
        hubs.append(
            ServiceHubCluster(
                hub_id=f"HUB_{c+1:02d}",
                hub_latitude=anchor.latitude,
                hub_longitude=anchor.longitude,
                anchor_site_name=f"{anchor.plant_name} ({anchor.county}, {anchor.state})",
                plants=member_plants,
                mean_road_distance_miles=sum(dists) / len(dists),
                max_road_distance_miles=max(dists),
                total_mw=sum(p.nameplate_mw for p in member_plants),
                total_mwh=sum(p.nameplate_mwh for p in member_plants),
            )
        )

    hubs.sort(key=lambda h: h.total_mwh, reverse=True)
    return hubs


def hub_to_fleet_cluster_config(
    hub: ServiceHubCluster,
    template: SiteTemplate,
    n_field_techs: int,
    n_hv_techs: int = 1,
    cluster_name: Optional[str] = None,
    circuity_factor: float = DEFAULT_ROAD_CIRCUITY,
    min_local_dispatch_miles: float = 10.0,
) -> FleetClusterConfig:
    """Convert a real EIA ServiceHubCluster into a runnable FleetClusterConfig."""
    sites: List[SiteConfig] = []
    for p in hub.plants:
        scale = p.nameplate_mwh / max(1e-9, template.rated_energy_mwh)
        dist = max(
            min_local_dispatch_miles,
            road_distance_miles(hub.hub_latitude, hub.hub_longitude, p.latitude, p.longitude, circuity_factor),
        )
        # Preserve actual MW and MWh while scaling enclosure/component counts proportionally to energy/power
        n_encl = max(1, round(template.n_enclosures * scale))
        n_pcs = max(1, round(template.n_pcs_units * (p.nameplate_mw / max(1e-9, template.rated_power_mw))))
        n_feeders = max(1, round(template.n_mv_feeders * (p.nameplate_mw / max(1e-9, template.rated_power_mw))))
        n_mpt = max(1, round(p.nameplate_mw / 150.0))
        sites.append(
            SiteConfig(
                site_id=f"EIA_{p.plant_id}",
                rated_power_mw=p.nameplate_mw,
                rated_energy_mwh=p.nameplate_mwh,
                distance_from_hub_miles=dist,
                n_enclosures=n_encl,
                n_pcs_units=n_pcs,
                n_hvac_units=n_encl,
                n_bms_enclosure_units=n_encl,
                n_battery_modules=max(16, n_encl * 16),
                n_mv_feeders=n_feeders,
                n_main_transformers=n_mpt,
                n_site_controllers=template.n_site_controllers,
                latitude=p.latitude,
                longitude=p.longitude,
            )
        )

    return FleetClusterConfig(
        cluster_name=cluster_name or f"{hub.hub_id} ({len(sites)} sites, {hub.total_mwh:.0f} MWh)",
        sites=sites,
        n_field_techs=n_field_techs,
        n_hv_techs=n_hv_techs,
    )
