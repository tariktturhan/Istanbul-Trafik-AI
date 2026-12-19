"""Official vehicle catalog (brand, model, trim) with combined fuel and CO2 values."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.services.vehicle_catalog import load_catalog

router = APIRouter(tags=["vehicles"])


class CatalogEntry(BaseModel):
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


class CatalogResponse(BaseModel):
    vehicles: list[CatalogEntry] = Field(default_factory=list)


@router.get(
    "/catalog",
    response_model=CatalogResponse,
    summary="Official brand/model/trim values for vehicles with a printed combined consumption",
)
async def vehicle_catalog() -> CatalogResponse:
    return CatalogResponse(vehicles=[CatalogEntry(**asdict(entry)) for entry in load_catalog()])
