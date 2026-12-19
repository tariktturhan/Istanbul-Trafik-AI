"""Official per-trim fuel and CO2 values loaded from ``data/vehicle_catalog.json``.

Only entries with a printed combined consumption are served: the mobile
picker needs L/100 km to estimate fuel, so CO2-only rows (e.g. Renault Duster)
are kept in the file but not offered for selection.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parents[2] / "data" / "vehicle_catalog.json"


@dataclass(frozen=True, slots=True)
class CatalogVehicle:
    brand: str
    model: str
    trim: str
    fuel_type: str
    engine_cc: int | None
    combined_l_per_100km_min: float
    combined_l_per_100km_max: float
    co2_g_per_km_min: float | None
    co2_g_per_km_max: float | None
    source: str
    source_url: str


@lru_cache(maxsize=1)
def load_catalog(path: Path = CATALOG_PATH) -> tuple[CatalogVehicle, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    vehicles: list[CatalogVehicle] = []
    for row in payload["vehicles"]:
        if row.get("combined_l_per_100km_min") is None or row.get("combined_l_per_100km_max") is None:
            continue
        vehicles.append(
            CatalogVehicle(
                brand=row["brand"],
                model=row["model"],
                trim=row["trim"],
                fuel_type=row["fuel_type"],
                engine_cc=row.get("engine_cc"),
                combined_l_per_100km_min=float(row["combined_l_per_100km_min"]),
                combined_l_per_100km_max=float(row["combined_l_per_100km_max"]),
                co2_g_per_km_min=_optional_float(row.get("co2_g_per_km_min")),
                co2_g_per_km_max=_optional_float(row.get("co2_g_per_km_max")),
                source=row["source"],
                source_url=row["source_url"],
            )
        )
    return tuple(vehicles)


def _optional_float(value: object) -> float | None:
    return None if value is None else float(value)
