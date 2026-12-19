"""Pydantic contracts for ``POST /fuel/estimate``."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.services.fuel import CO2_KG_PER_LITRE, CURVE_NOTE, EMISSION_NOTE


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VehicleIn(_Schema):
    fuel_type: Literal["benzin", "dizel", "hibrit", "lpg", "elektrik"]
    consumption_per_100km: float = Field(
        gt=0.0,
        le=60.0,
        description="Rated consumption: L/100 km for fuel vehicles, kWh/100 km for elektrik.",
    )


class FuelSegmentIn(_Schema):
    coordinates: list[list[float]] = Field(
        min_length=2,
        max_length=5000,
        description="GeoJSON positions [lon, lat] along the stretch.",
    )
    speed_kmh: float = Field(ge=0.0, le=300.0, description="Predicted speed on this stretch (km/h).")


class FuelEstimateRequest(_Schema):
    vehicle: VehicleIn
    segments: list[FuelSegmentIn] = Field(min_length=1, max_length=5000)


class FuelEstimateResponse(BaseModel):
    distance_km: float
    fuel_litres: float
    energy_kwh: float
    consumption_per_100km: float = Field(description="Realised L/100 km (kWh/100 km for elektrik) on this trip.")
    co2_kg: float
    co2_g_per_km: float
    co2_factor_kg_per_litre: float | None = Field(description="Null for electric vehicles (no tailpipe).")
    curve_note: str = CURVE_NOTE
    emission_note: str = EMISSION_NOTE
    emission_factors: dict[str, float] = Field(default_factory=lambda: dict(CO2_KG_PER_LITRE))
