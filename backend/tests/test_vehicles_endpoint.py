from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.endpoints import vehicles

ELECTRIC_TYPES = {"elektrik"}


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(vehicles.router, prefix="/vehicles")
    return TestClient(app)


def test_catalog_endpoint_returns_vehicles() -> None:
    response = _client().get("/vehicles/catalog")
    assert response.status_code == 200
    vehicles_payload = response.json()["vehicles"]
    assert len(vehicles_payload) > 0


def test_every_served_vehicle_has_combined_consumption_and_required_fields() -> None:
    vehicles_payload = _client().get("/vehicles/catalog").json()["vehicles"]
    required = {
        "brand",
        "model",
        "trim",
        "fuel_type",
        "engine_cc",
        "combined_l_per_100km_min",
        "combined_l_per_100km_max",
        "co2_g_per_km_min",
        "co2_g_per_km_max",
        "source",
        "source_url",
    }
    for entry in vehicles_payload:
        assert required <= entry.keys(), entry
        assert entry["combined_l_per_100km_min"] is not None, entry["model"]
        assert entry["combined_l_per_100km_max"] is not None, entry["model"]
        assert entry["combined_l_per_100km_min"] <= entry["combined_l_per_100km_max"]


def test_catalog_excludes_electric_and_co2_only_rows() -> None:
    vehicles_payload = _client().get("/vehicles/catalog").json()["vehicles"]
    assert all(entry["fuel_type"] not in ELECTRIC_TYPES for entry in vehicles_payload)
    assert all(entry["model"] != "Duster" for entry in vehicles_payload)


def test_catalog_includes_known_toyota_trim() -> None:
    vehicles_payload = _client().get("/vehicles/catalog").json()["vehicles"]
    match = [v for v in vehicles_payload if v["brand"] == "Toyota" and v["model"] == "C-HR"]
    assert match, "Toyota C-HR should be served"
