"""Frozen handover model xgb_v003_traffic_only: contract, fixture parity and traffic-only serving."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import BACKEND_DIR, Settings
from app.data.synthetic import make_synthetic_inputs
from app.main import create_app
from app.models.handover import (
    FeatureContractError,
    HandoverTrafficOnlyModel,
    load_feature_contract,
    verify_registry,
)
from app.models.tabular_models import XGBoostTrafficModel
from app.pipeline.feature_engineering import TrafficFeaturePipeline
from app.schemas.traffic import LocationPredictRequest, PredictionResponse, XAIExplainResponse
from app.services.inference import VALUE_COLUMNS, TrafficHistoryStore, TrafficInferenceService
from app.services.weather import StaticWeatherProvider

REGISTRY = BACKEND_DIR / "models" / "xgb_v003_traffic_only"
FIXTURES = Path(__file__).parent / "fixtures" / "handover_v003"
META = json.loads((FIXTURES / "fixture_meta.json").read_text(encoding="utf-8"))
REFERENCE_TIME = pd.Timestamp(META["reference_time"])
REFERENCE = META["experiment_reference_predictions_v003"]
TOLERANCE = 1e-3
API = "/api/v1"

pytestmark = pytest.mark.skipif(not (REGISTRY / "manifest.json").is_file(), reason="handover registry not installed")


def _fixture_frames() -> dict[str, pd.DataFrame]:
    raw = pd.read_csv(FIXTURES / "history_demo_20241112.csv", parse_dates=["DATE_TIME"])
    frames: dict[str, pd.DataFrame] = {}
    for geohash, group in raw.groupby("geohash"):
        frame = pd.DataFrame(
            {
                "avg_speed": group["AVERAGE_SPEED"].to_numpy(dtype=float),
                "min_speed": np.nan,
                "max_speed": np.nan,
                "vehicle_count": group["NUMBER_OF_VEHICLES"].to_numpy(dtype=float),
            },
            index=pd.DatetimeIndex(group["DATE_TIME"]),
        )
        frames[str(geohash)] = frame[list(VALUE_COLUMNS)].sort_index()
    return frames


@pytest.fixture(scope="module")
def handover() -> HandoverTrafficOnlyModel:
    model = HandoverTrafficOnlyModel(REGISTRY)
    model.warm_up()
    return model


@pytest.fixture(scope="module")
def frames() -> dict[str, pd.DataFrame]:
    return _fixture_frames()


# ---------------------------------------------------------------------- #
# Contract ingestion
# ---------------------------------------------------------------------- #
def test_feature_contract_schema() -> None:
    contract = load_feature_contract(REGISTRY)
    assert contract.model == "xgb_v003_traffic_only"
    assert contract.n_features == 41
    assert contract.features[:2] == ("hour", "dayofweek")
    assert contract.speed_lags_h == (1, 2, 3, 6, 12, 24, 168)
    assert contract.vehicle_lags_h == (1, 24)
    assert contract.rolling_windows_h == (3, 6, 24)
    assert contract.target_aligned_lags == ("speed_target_daily_lag", "speed_target_weekly_lag")
    assert contract.cell_features == (
        "cell_lat", "cell_lon", "cell_train_speed_mean",
        "cell_train_speed_p15", "cell_train_speed_p85", "cell_train_vehicles_mean",
    )
    assert contract.weather_features == ()
    assert "Europe/Istanbul" in contract.time_semantics["timezone"]

    info = verify_registry(REGISTRY, contract)
    assert info == {
        "model_version": "xgb_v003_traffic_only",
        "n_features": 41,
        "n_cells": 2458,
        "horizons_h": [1, 3, 6],
        "history_hours_required": 168,
    }


def test_tampered_contract_is_rejected(tmp_path: Path) -> None:
    registry = tmp_path / "xgb_v003_traffic_only"
    registry.mkdir()
    for name in ("manifest.json", "feature_contract.json", "cell_encoding.parquet", "cell_encoding.csv"):
        src = REGISTRY / name
        if src.is_file():
            shutil.copy(src, registry / name)
    contract = json.loads((registry / "feature_contract.json").read_text(encoding="utf-8"))

    contract["features"][9]["name"] = "weather_precipitation"
    (registry / "feature_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    with pytest.raises(FeatureContractError, match="weather"):
        load_feature_contract(registry)

    contract["features"][9]["name"] = "speed_t"
    contract["features"][9]["description"] = "edited"
    (registry / "feature_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    load_feature_contract(registry)
    with pytest.raises(FeatureContractError, match="SHA-256"):
        verify_registry(registry)


# ---------------------------------------------------------------------- #
# Fixture parity (acceptance criterion of the handover: |Δ| < 1e-3)
# ---------------------------------------------------------------------- #
def test_predictions_match_frozen_reference(handover: HandoverTrafficOnlyModel, frames: dict[str, pd.DataFrame]) -> None:
    for geohash, frame in frames.items():
        records = handover.predict(geohash, frame, REFERENCE_TIME)
        assert sorted(records) == [1, 3, 6]
        for h, record in records.items():
            assert record["status"].startswith("ok"), record
            assert abs(record["pred_speed_kmh"] - REFERENCE[f"h{h}"][geohash]) < TOLERANCE
        assert records[1]["history_coverage_168h"] == pytest.approx(META["coverage_168h"][geohash], abs=1e-3)


def test_native_shap_is_additive(handover: HandoverTrafficOnlyModel, frames: dict[str, pd.DataFrame]) -> None:
    contrib = handover.contributions("sxk8zb", frames["sxk8zb"], REFERENCE_TIME, horizon=1)
    assert len(contrib.feature_names) == 41
    assert contrib.prediction == pytest.approx(REFERENCE["h1"]["sxk8zb"], abs=TOLERANCE)
    assert contrib.base_value + contrib.contributions.sum() == pytest.approx(contrib.prediction, abs=0.01)


def test_geohash_and_corridor_requests_both_succeed(
    handover_client: TestClient, frames: dict[str, pd.DataFrame]
) -> None:
    payload = _request("sxk8zb", frames)
    direct = handover_client.post(f"{API}/predict", json=payload)
    corridor = handover_client.post(f"{API}/predict", json={**payload, "location_id": "D100_KARTAL_D1"})
    assert direct.status_code == 200, direct.text
    assert corridor.status_code == 200, corridor.text

    LocationPredictRequest.model_validate(payload)
    LocationPredictRequest.model_validate({**payload, "location_id": "D100_KARTAL_D1"})
    direct_body = PredictionResponse.model_validate(direct.json())
    corridor_body = PredictionResponse.model_validate(corridor.json())
    assert direct_body.location_id == "sxk8zb"
    assert corridor_body.location_id == "D100_KARTAL_D1"
    assert direct_body.model_name == corridor_body.model_name == "XGBoost v003 (Traffic-Only)"
    assert corridor_body.weather_source == "none" and corridor_body.traffic_only_fallback is True
    assert [p.predicted_speed for p in corridor_body.predictions] == [
        p.predicted_speed for p in direct_body.predictions
    ]

    hyphen = handover_client.post(f"{API}/predict", json={**payload, "location_id": "d100-kartal-d1"})
    assert hyphen.status_code == 200
    assert hyphen.json()["predictions"] == corridor.json()["predictions"]

    w1 = float(frames["sxk8zb"].loc[REFERENCE_TIME, "vehicle_count"])
    w2 = float(frames["sxkb8x"].loc[REFERENCE_TIME, "vehicle_count"])
    both = handover_client.post(f"{API}/predict", json={**payload, "location_id": "D100_KARTAL"})
    assert both.status_code == 200, both.text
    expected_h1 = (REFERENCE["h1"]["sxk8zb"] * w1 + REFERENCE["h1"]["sxkb8x"] * w2) / (w1 + w2)
    assert both.json()["predictions"][0]["predicted_speed"] == pytest.approx(expected_h1, abs=0.051)

    explain = handover_client.post(f"{API}/explain", json={**payload, "location_id": "D100_KARTAL_D1"})
    assert explain.status_code == 200, explain.text
    body_x = XAIExplainResponse.model_validate(explain.json())
    assert body_x.predicted_speed == pytest.approx(REFERENCE["h1"]["sxk8zb"], abs=0.06)
    assert body_x.summary_text.endswith(".")
    assert body_x.top_factors

    tem = handover_client.post(f"{API}/predict", json={**payload, "location_id": "TEM_MAHMUTBEY_T1"})
    assert tem.status_code == 200, tem.text
    assert tem.json()["predictions"][0]["predicted_speed"] == pytest.approx(REFERENCE["h1"]["sxk3xg"], abs=0.051)


def test_unknown_cell_is_not_supported(handover: HandoverTrafficOnlyModel) -> None:
    assert handover.supports("sxk8zb")
    assert not handover.supports("unknown-sensor")
    assert not handover.supports("sx7cwt")  # ineligible cell


# ---------------------------------------------------------------------- #
# Serving: handover-only API and traffic-only fallback
# ---------------------------------------------------------------------- #
def _settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        model_artifacts_dir=tmp_path / "artifacts",
        serving_use_live_weather=False,
        ispark_use_mock=True,
        ispark_worker_enabled=False,
        ispark_database_url=f"sqlite:///{(tmp_path / 'ispark.db').as_posix()}",
        handover_preload=False,
    )


def _request(geohash: str, frames: dict[str, pd.DataFrame], **extra: object) -> dict[str, object]:
    current = frames[geohash].loc[REFERENCE_TIME]
    return {
        "location_id": geohash,
        "current_speed": float(current["avg_speed"]),
        "vehicle_count": float(current["vehicle_count"]),
        "timestamp": REFERENCE_TIME.isoformat(),
        **extra,
    }


@pytest.fixture(scope="module")
def handover_client(
    tmp_path_factory: pytest.TempPathFactory, handover: HandoverTrafficOnlyModel, frames: dict[str, pd.DataFrame]
) -> Iterator[TestClient]:
    settings = _settings(tmp_path_factory.mktemp("handover_api"))
    service = TrafficInferenceService(
        None,
        settings=settings,
        history=TrafficHistoryStore(frames),
        weather_provider=StaticWeatherProvider(),
        handover=handover,
    )
    with TestClient(create_app(settings, inference_service=service)) as client:
        yield client


def test_api_serves_handover_without_weather(handover_client: TestClient, frames: dict[str, pd.DataFrame]) -> None:
    for geohash in ("sxk8zb", "sx7cwy"):
        response = handover_client.post(f"{API}/predict", json=_request(geohash, frames))
        assert response.status_code == 200, response.text
        body = PredictionResponse.model_validate(response.json())
        assert body.model_name == "XGBoost v003 (Traffic-Only)"
        assert body.traffic_only_fallback is True and body.weather_source == "none"
        for item in body.predictions:
            assert item.predicted_speed == pytest.approx(REFERENCE[f"h{item.horizon[:-1]}"][geohash], abs=0.051)

    explain = handover_client.post(f"{API}/explain", json=_request("sxk8zb", frames))
    assert explain.status_code == 200, explain.text
    body_x = XAIExplainResponse.model_validate(explain.json())
    assert body_x.predicted_speed == pytest.approx(REFERENCE["h1"]["sxk8zb"], abs=0.01)
    assert body_x.top_factors and body_x.summary_text.endswith(".")

    health = handover_client.get(f"{API}/health").json()
    assert health["model_loaded"] is True
    assert health["model_name"] == "XGBoost v003 (Traffic-Only)"
    assert health["traffic_only"]["handover"]["cells"] == 2458

    unknown = handover_client.post(f"{API}/predict", json={"location_id": "unknown-sensor", "current_speed": 40})
    assert unknown.status_code == 422
    assert handover_client.post(f"{API}/predict", params={"model": "ensemble"}, json=_request("sxk8zb", frames)).status_code == 503


def test_weather_model_falls_back_to_handover_without_live_weather(
    tmp_path: Path, handover: HandoverTrafficOnlyModel, frames: dict[str, pd.DataFrame]
) -> None:
    settings = _settings(tmp_path)
    pipeline = TrafficFeaturePipeline(settings)
    traffic, weather = make_synthetic_inputs(days=12)
    matrix = pipeline.build_ablation_matrices(traffic, weather).full
    model = XGBoostTrafficModel(n_estimators=20, n_jobs=1).fit(matrix.X, matrix.y)

    service = TrafficInferenceService(
        model,
        model_name="XGBoost",
        settings=settings,
        history=TrafficHistoryStore(frames),
        weather_provider=StaticWeatherProvider(),
        pipeline=pipeline,
        handover=handover,
    )
    with TestClient(create_app(settings, inference_service=service)) as client:
        fallback = client.post(f"{API}/predict", json=_request("sxk8zb", frames)).json()
        assert fallback["model_name"] == "XGBoost v003 (Traffic-Only)"
        assert fallback["traffic_only_fallback"] is True
        assert fallback["predictions"][0]["predicted_speed"] == pytest.approx(REFERENCE["h1"]["sxk8zb"], abs=0.051)

        weather_override = {"temperature_2m": 12.0, "precipitation": 2.0}
        with_weather = client.post(f"{API}/predict", json=_request("sxk8zb", frames, weather=weather_override)).json()
        assert with_weather["model_name"] == "XGBoost"
        assert with_weather["weather_source"] == "request" and with_weather["traffic_only_fallback"] is False

        # Not a v003 cell and no Experiment-A model: weather model with default weather.
        other = client.post(f"{API}/predict", json={"location_id": "unknown-sensor", "current_speed": 40.0}).json()
        assert other["model_name"] == "XGBoost" and other["weather_source"] == "default"
