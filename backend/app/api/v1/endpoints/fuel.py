"""Fuel and CO2 estimate for a driven route (no model or network calls)."""

from __future__ import annotations

from fastapi import APIRouter

from app.schemas.fuel import FuelEstimateRequest, FuelEstimateResponse
from app.services.fuel import (
    CO2_KG_PER_LITRE,
    DrivenSegment,
    VehicleSpec,
    estimate_trip,
    polyline_length_km,
)

router = APIRouter(tags=["fuel"])


@router.post(
    "/estimate",
    response_model=FuelEstimateResponse,
    summary="Fuel use and tailpipe CO2 for a route's segments",
)
async def estimate_fuel(payload: FuelEstimateRequest) -> FuelEstimateResponse:
    """Scales the vehicle's rated consumption per segment by its speed, then totals litres and CO2."""
    vehicle = VehicleSpec(
        fuel_type=payload.vehicle.fuel_type,
        consumption_per_100km=payload.vehicle.consumption_per_100km,
    )
    segments = [
        DrivenSegment(length_km=polyline_length_km(segment.coordinates), speed_kmh=segment.speed_kmh)
        for segment in payload.segments
    ]
    estimate = estimate_trip(vehicle, segments)
    factor = None if vehicle.fuel_type == "elektrik" else CO2_KG_PER_LITRE[vehicle.fuel_type]
    return FuelEstimateResponse(
        distance_km=estimate.distance_km,
        fuel_litres=estimate.fuel_litres,
        energy_kwh=estimate.energy_kwh,
        consumption_per_100km=estimate.consumption_per_100km,
        co2_kg=estimate.co2_kg,
        co2_g_per_km=estimate.co2_g_per_km,
        co2_factor_kg_per_litre=factor,
    )
