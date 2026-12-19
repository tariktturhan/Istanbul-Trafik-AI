from __future__ import annotations

import math

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.endpoints.fuel import router as fuel_router
from app.services.fuel import (
    CO2_KG_PER_LITRE,
    REFERENCE_SPEED_KMH,
    DrivenSegment,
    VehicleSpec,
    consumption_at_speed,
    estimate_trip,
    haversine_km,
    polyline_length_km,
    speed_consumption_factor,
)

I20 = VehicleSpec(fuel_type="benzin", consumption_per_100km=6.3)  # Hyundai i20 1.2 MPI, official combined


@pytest.fixture()
def client() -> TestClient:
    app = FastAPI()
    app.include_router(fuel_router, prefix="/fuel")
    return TestClient(app)


@pytest.mark.parametrize("fuel", ["benzin", "dizel", "hibrit", "lpg", "elektrik"])
def test_rated_value_is_returned_at_wltp_reference_speed(fuel: str) -> None:
    vehicle = VehicleSpec(fuel_type=fuel, consumption_per_100km=16.0 if fuel == "elektrik" else 6.0)
    assert speed_consumption_factor(vehicle, REFERENCE_SPEED_KMH) == pytest.approx(1.0)


def test_crawling_traffic_is_costlier_but_not_absurd() -> None:
    # Tuzla Sahil case: 9 km/h average used to give 28.7 L/100 km with the old 1/v curve.
    crawl = consumption_at_speed(I20, 9.0)
    assert 10.0 < crawl < 13.0
    # D-100 case at 26 km/h.
    assert 6.8 < consumption_at_speed(I20, 26.0) < 7.6


def test_consumption_falls_with_speed_then_rises_on_the_motorway() -> None:
    speeds = [5, 10, 20, 30, 46.5, 60]
    values = [consumption_at_speed(I20, s) for s in speeds]
    assert values == sorted(values, reverse=True)
    motorway = consumption_at_speed(I20, 120.0)
    assert I20.consumption_per_100km < motorway < 1.3 * I20.consumption_per_100km


def test_speed_is_clamped_to_the_floor() -> None:
    assert consumption_at_speed(I20, 0.0) == consumption_at_speed(I20, 5.0)


def test_hybrid_suffers_less_from_stop_and_go_than_petrol() -> None:
    hybrid = VehicleSpec(fuel_type="hibrit", consumption_per_100km=6.3)
    assert speed_consumption_factor(hybrid, 9.0) < speed_consumption_factor(I20, 9.0)


def test_petrol_trip_totals_match_rated_consumption_at_reference_speed() -> None:
    vehicle = VehicleSpec(fuel_type="benzin", consumption_per_100km=6.0)
    estimate = estimate_trip(vehicle, [DrivenSegment(length_km=50.0, speed_kmh=REFERENCE_SPEED_KMH)])

    assert estimate.distance_km == pytest.approx(50.0)
    assert estimate.fuel_litres == pytest.approx(3.0)
    assert estimate.consumption_per_100km == pytest.approx(6.0)
    assert estimate.co2_kg == pytest.approx(3.0 * CO2_KG_PER_LITRE["benzin"], rel=1e-3)
    assert estimate.co2_g_per_km == pytest.approx(estimate.co2_kg * 1000 / 50.0, rel=1e-3)


def test_diesel_emits_more_co2_per_litre_than_petrol() -> None:
    segment = [DrivenSegment(length_km=100.0, speed_kmh=REFERENCE_SPEED_KMH)]
    petrol = estimate_trip(VehicleSpec("benzin", 5.0), segment)
    diesel = estimate_trip(VehicleSpec("dizel", 5.0), segment)
    assert diesel.fuel_litres == pytest.approx(petrol.fuel_litres)
    assert diesel.co2_kg > petrol.co2_kg


def test_electric_has_energy_but_no_tailpipe_co2() -> None:
    estimate = estimate_trip(
        VehicleSpec("elektrik", 16.0), [DrivenSegment(length_km=40.0, speed_kmh=REFERENCE_SPEED_KMH)]
    )
    assert estimate.fuel_litres == 0.0
    assert estimate.energy_kwh == pytest.approx(6.4)
    assert estimate.co2_kg == 0.0
    assert estimate.co2_g_per_km == 0.0


def test_zero_length_segments_are_ignored() -> None:
    estimate = estimate_trip(VehicleSpec("benzin", 6.0), [DrivenSegment(0.0, 30.0)])
    assert estimate.distance_km == 0.0
    assert estimate.fuel_litres == 0.0
    assert estimate.co2_g_per_km == 0.0


def test_haversine_known_distance() -> None:
    # One degree of latitude is about 111.2 km.
    assert haversine_km(41.0, 29.0, 42.0, 29.0) == pytest.approx(111.2, rel=0.01)


def test_polyline_length_sums_consecutive_points() -> None:
    line = [[29.0, 41.0], [29.0, 41.5], [29.0, 42.0]]
    assert polyline_length_km(line) == pytest.approx(haversine_km(41.0, 29.0, 42.0, 29.0), rel=1e-6)


def test_endpoint_returns_totals_and_factor(client: TestClient) -> None:
    body = {
        "vehicle": {"fuel_type": "benzin", "consumption_per_100km": 6.0},
        "segments": [
            {"coordinates": [[29.0, 41.0], [29.0, 41.0 + 0.09]], "speed_kmh": 60.0},
            {"coordinates": [[29.0, 41.09], [29.0, 41.18]], "speed_kmh": 20.0},
        ],
    }
    response = client.post("/fuel/estimate", json=body)
    assert response.status_code == 200
    data = response.json()
    assert data["distance_km"] == pytest.approx(20.0, rel=0.02)
    assert data["co2_factor_kg_per_litre"] == CO2_KG_PER_LITRE["benzin"]
    assert data["fuel_litres"] > 1.2  # the slow stretch pushes the average above the rated 6 L
    assert data["consumption_per_100km"] > 6.0
    assert math.isfinite(data["co2_g_per_km"])


def test_endpoint_electric_factor_is_null(client: TestClient) -> None:
    body = {
        "vehicle": {"fuel_type": "elektrik", "consumption_per_100km": 16.0},
        "segments": [{"coordinates": [[29.0, 41.0], [29.0, 41.1]], "speed_kmh": 60.0}],
    }
    data = client.post("/fuel/estimate", json=body).json()
    assert data["co2_factor_kg_per_litre"] is None
    assert data["co2_kg"] == 0.0


@pytest.mark.parametrize(
    "vehicle",
    [
        {"fuel_type": "uranyum", "consumption_per_100km": 6.0},
        {"fuel_type": "benzin", "consumption_per_100km": 0},
        {"fuel_type": "benzin", "consumption_per_100km": 500},
    ],
)
def test_endpoint_rejects_invalid_vehicle(client: TestClient, vehicle: dict) -> None:
    body = {"vehicle": vehicle, "segments": [{"coordinates": [[29.0, 41.0], [29.0, 41.1]], "speed_kmh": 60.0}]}
    assert client.post("/fuel/estimate", json=body).status_code == 422


def test_endpoint_rejects_single_point_segment(client: TestClient) -> None:
    body = {
        "vehicle": {"fuel_type": "benzin", "consumption_per_100km": 6.0},
        "segments": [{"coordinates": [[29.0, 41.0]], "speed_kmh": 60.0}],
    }
    assert client.post("/fuel/estimate", json=body).status_code == 422
