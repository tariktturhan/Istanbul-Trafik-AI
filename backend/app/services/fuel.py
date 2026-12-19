"""Fuel, energy and tailpipe CO2 estimates for a driven route.

Two ingredients, both kept explicit so they can be audited and replaced:

* ``CO2_KG_PER_LITRE`` - tailpipe emission factors per litre of fuel. These are
  approximate values derived from the IPCC 2006 Guidelines default emission
  factors and typical fuel densities. Electricity has no tailpipe CO2.
* ``consumption_at_speed`` - litres (kWh) per 100 km at a segment's average
  speed, split into two parts:

  - a distance part (rolling, drivetrain, aerodynamic drag), which grows
    mildly with speed through ``AERO_SHARE``;
  - a time part, the idle/auxiliary rate ``IDLE_RATE_PER_HOUR`` divided by speed,
    which is what makes crawling traffic expensive per kilometre.

  The two parts are anchored so that at ``REFERENCE_SPEED_KMH`` (the WLTP class 3
  cycle average, 23.26 km in 1800 s, stops included) the result equals the
  rated combined figure. The rated WLTP value already contains urban stop-and-go
  driving, so the curve only adds what is slower than that cycle on average.

  Idle rates and ``AERO_SHARE`` are rounded assumptions, not measured data for
  a specific vehicle; validate against real fuel logs before treating as exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal

FuelType = Literal["benzin", "dizel", "hibrit", "lpg", "elektrik"]

CO2_KG_PER_LITRE: Final[dict[str, float]] = {
    "benzin": 2.31,
    "hibrit": 2.31,  # hybrids burn petrol; the electric share is not modelled
    "dizel": 2.68,
    "lpg": 1.51,
}

# WLTP class 3 cycle average speed (stops included): the rated combined value is measured here.
REFERENCE_SPEED_KMH: Final = 46.5
MIN_SPEED_KMH: Final = 5.0
MAX_SPEED_KMH: Final = 130.0

# Fuel (L/h) or electric auxiliary energy (kWh/h) used per hour regardless of distance.
# Assumptions: ~0.6 L/h is a typical idle figure for a small petrol engine; diesel idles
# leaner; LPG needs more litres for the same energy; hybrids stop the engine when standing.
IDLE_RATE_PER_HOUR: Final[dict[str, float]] = {
    "benzin": 0.6,
    "dizel": 0.5,
    "lpg": 0.8,
    "hibrit": 0.15,
    "elektrik": 0.5,
}
# Share of the distance part that scales with (v / reference)**2 (aerodynamic drag).
AERO_SHARE: Final = 0.05
# The distance part never drops below this share of the rated figure (tiny rated values).
_MIN_DISTANCE_SHARE: Final = 0.5

CURVE_NOTE: Final = (
    "Hiz etkisi yaklasik bir modeldir: resmi birlesik tuketim WLTP ortalama hizina (46,5 km/sa) "
    "sabitlenir, daha yavas trafikte rolanti payi, yuksek hizda hava direnci payi eklenir. "
    "Rolanti oranlari varsayimdir; olculmus veriyle dogrulanmadan kesin deger olarak kullanilmamalidir."
)
EMISSION_NOTE: Final = (
    "CO2 faktorleri IPCC 2006 varsayilan degerlerine dayanan yaklasik degerlerdir; "
    "yalnizca egzoz (tailpipe) emisyonu hesaplanir, uretim ve yakit zinciri dahil degildir."
)


@dataclass(frozen=True, slots=True)
class VehicleSpec:
    fuel_type: FuelType
    consumption_per_100km: float
    """Rated consumption: litres per 100 km, or kWh per 100 km for ``elektrik``."""


@dataclass(frozen=True, slots=True)
class DrivenSegment:
    length_km: float
    speed_kmh: float


@dataclass(frozen=True, slots=True)
class FuelEstimate:
    distance_km: float
    fuel_litres: float
    energy_kwh: float
    consumption_per_100km: float
    co2_kg: float
    co2_g_per_km: float


def consumption_at_speed(vehicle: VehicleSpec, speed_kmh: float) -> float:
    """Litres (kWh for ``elektrik``) per 100 km for a segment driven at average ``speed_kmh``."""
    v = min(max(speed_kmh, MIN_SPEED_KMH), MAX_SPEED_KMH)
    rated_per_km = vehicle.consumption_per_100km / 100.0
    idle_per_hour = IDLE_RATE_PER_HOUR[vehicle.fuel_type]
    distance_per_km = max(rated_per_km - idle_per_hour / REFERENCE_SPEED_KMH, _MIN_DISTANCE_SHARE * rated_per_km)
    drag = 1.0 + AERO_SHARE * ((v / REFERENCE_SPEED_KMH) ** 2 - 1.0)
    return (distance_per_km * drag + idle_per_hour / v) * 100.0


def speed_consumption_factor(vehicle: VehicleSpec, speed_kmh: float) -> float:
    """Multiplier on the rated figure at ``speed_kmh`` (1.0 at the WLTP reference speed)."""
    return consumption_at_speed(vehicle, speed_kmh) / vehicle.consumption_per_100km


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    return 2 * radius_km * math.asin(min(1.0, math.sqrt(a)))


def polyline_length_km(coordinates: list[list[float]]) -> float:
    """Length of a GeoJSON line given as ``[lon, lat]`` positions."""
    total = 0.0
    for (lon1, lat1), (lon2, lat2) in zip(coordinates, coordinates[1:], strict=False):
        total += haversine_km(lat1, lon1, lat2, lon2)
    return total


def estimate_trip(vehicle: VehicleSpec, segments: list[DrivenSegment]) -> FuelEstimate:
    distance_km = 0.0
    fuel_litres = 0.0
    energy_kwh = 0.0
    for segment in segments:
        if segment.length_km <= 0:
            continue
        used = segment.length_km * consumption_at_speed(vehicle, segment.speed_kmh) / 100.0
        distance_km += segment.length_km
        if vehicle.fuel_type == "elektrik":
            energy_kwh += used
        else:
            fuel_litres += used

    co2_kg = 0.0
    if vehicle.fuel_type != "elektrik":
        co2_kg = fuel_litres * CO2_KG_PER_LITRE[vehicle.fuel_type]

    # Shown per 100 km as the average actually used on this trip, not the rated figure.
    if distance_km > 0:
        realised = (energy_kwh if vehicle.fuel_type == "elektrik" else fuel_litres) / distance_km * 100.0
    else:
        realised = 0.0
    co2_g_per_km = co2_kg * 1000.0 / distance_km if distance_km > 0 else 0.0
    return FuelEstimate(
        distance_km=round(distance_km, 3),
        fuel_litres=round(fuel_litres, 3),
        energy_kwh=round(energy_kwh, 3),
        consumption_per_100km=round(realised, 2),
        co2_kg=round(co2_kg, 3),
        co2_g_per_km=round(co2_g_per_km, 1),
    )
