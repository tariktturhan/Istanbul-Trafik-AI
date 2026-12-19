from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.data.ispark_client import IsparkClient, IsparkFetchResult, IsparkRecord
from app.data.parking_repository import ParkingSnapshotRepository
from app.data.synthetic import make_synthetic_inputs
from app.data.weather_client import RetryPolicy
from app.main import create_app
from app.models.lstm_model import LSTMConfig
from app.pipeline.benchmark import BenchmarkConfig, BenchmarkHarness
from app.pipeline.feature_engineering import TrafficFeaturePipeline
from app.schemas.parking import ParkingLiveResponse
from app.schemas.traffic import BenchmarkSummaryResponse, PredictionResponse, XAIExplainResponse
from app.workers.parking_worker import DataQualityFlag, ParkingSnapshotWorker, evaluate_quality

API = "/api/v1"
ORIGIN = "2024-03-13T18:00:00"
STATUS_LABELS = {"Akıcı Trafik", "Orta Yoğunluk", "Yoğun Trafik", "Çok Yoğun Trafik"}
RADAR_CATEGORIES = ["Genel", "Yoğun Saat", "Yağışlı Hava", "Hafta Sonu", "Sakin Saat"]


def _sqlite_url(path: Path) -> str:
    return f"sqlite:///{path.as_posix()}"


def _offline_settings(root: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "data_dir": root / "data",
        "model_artifacts_dir": root / "artifacts",
        "serving_use_live_weather": False,
        "ispark_use_mock": True,
        "ispark_worker_enabled": False,
        "ispark_database_url": _sqlite_url(root / "ispark.db"),
        "handover_model_enabled": False,
        **overrides,
    }
    return Settings(**values)


# ---------------------------------------------------------------------- #
# Fixtures: train a tiny Phase-2 benchmark, then boot the API on it
# ---------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("api")
    traffic, weather = make_synthetic_inputs()
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True)
    traffic.to_csv(raw_dir / "ibb_hourly_traffic.csv", index=False)

    ablation = TrafficFeaturePipeline(lag_hours=(1, 2, 3, 24), rolling_windows=(3, 6)).build_ablation_matrices(
        traffic, weather
    )
    run_dir = root / "artifacts" / "benchmarks" / "run_test"
    BenchmarkHarness(
        ablation,
        config=BenchmarkConfig(
            output_dir=run_dir,
            random_forest_params={"n_estimators": 25, "n_jobs": 1},
            xgboost_params={"n_estimators": 80, "n_jobs": 1},
            xgboost_early_stopping_rounds=10,
            lstm_config=LSTMConfig(sequence_length=6, hidden_size=8, max_epochs=2, patience=1, device="cpu"),
        ),
    ).run()
    return _offline_settings(root, benchmark_report_path=run_dir / "report.json")


@pytest.fixture(scope="module")
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def location_id(client: TestClient) -> str:
    inference = client.app.state.services.inference  # type: ignore[attr-defined]
    assert inference is not None, "model should be loaded from the benchmark report"
    return inference.history.locations()[0]


# ---------------------------------------------------------------------- #
# Prediction & XAI
# ---------------------------------------------------------------------- #
def test_predict_returns_multi_horizon_card(client: TestClient, location_id: str) -> None:
    response = client.post(
        f"{API}/predict", json={"location_id": location_id, "current_speed": 32.0, "timestamp": ORIGIN}
    )
    assert response.status_code == 200, response.text
    body = PredictionResponse.model_validate(response.json())

    assert [p.horizon for p in body.predictions] == ["1h", "3h", "6h"]
    for item in body.predictions:
        assert item.predicted_speed >= 0
        assert 0.0 <= item.congestion_index <= 100.0
        assert item.status in STATUS_LABELS
    assert body.current_speed == 32.0
    assert body.reference_speed > 0
    assert body.trend in {"improving", "stable", "worsening"}
    assert body.history_coverage == pytest.approx(1.0)
    # No live weather (offline settings): Experiment-A traffic-only model.
    assert body.model_name in {"RF (Traffic-Only)", "XGBoost (Traffic-Only)"}
    assert body.traffic_only_fallback is True and body.weather_source == "none"

    weather = {"temperature_2m": 12.0, "precipitation": 0.0}
    with_weather = client.post(
        f"{API}/predict",
        json={"location_id": location_id, "current_speed": 32.0, "timestamp": ORIGIN, "weather": weather},
    ).json()
    assert with_weather["model_name"] in {"RF", "XGBoost"}
    assert with_weather["weather_source"] == "request" and with_weather["traffic_only_fallback"] is False


def test_predict_with_weighted_ensemble(client: TestClient, location_id: str) -> None:
    inference = client.app.state.services.inference  # type: ignore[attr-defined]
    assert inference.ensemble is not None
    assert set(inference.ensemble.weights) == {"random_forest", "xgboost", "lstm"}
    assert sum(inference.ensemble.weights.values()) == pytest.approx(1.0)

    payload = {
        "location_id": location_id,
        "current_speed": 32.0,
        "timestamp": ORIGIN,
        "weather": {"temperature_2m": 12.0, "precipitation": 1.5},
    }
    response = client.post(f"{API}/predict", params={"model": "ensemble"}, json=payload)
    assert response.status_code == 200, response.text
    body = PredictionResponse.model_validate(response.json())
    assert body.model_name == "Ensemble"
    assert [p.horizon for p in body.predictions] == ["1h", "3h", "6h"]
    assert all(p.predicted_speed >= 0 for p in body.predictions)

    best = client.post(f"{API}/predict", params={"model": "best"}, json=payload).json()
    assert best["model_name"] in {"RF", "XGBoost"}
    assert client.post(f"{API}/predict", params={"model": "nope"}, json=payload).status_code == 422
    assert client.get(f"{API}/health").json()["available_models"] == ["best", "ensemble"]

    no_weather = {k: v for k, v in payload.items() if k != "weather"}
    fallback = client.post(f"{API}/predict", params={"model": "ensemble"}, json=no_weather).json()
    assert fallback["model_name"] == "Ensemble (Traffic-Only)"
    assert fallback["traffic_only_fallback"] is True


def test_predict_cold_start_location_and_weather_override(client: TestClient) -> None:
    response = client.post(
        f"{API}/predict",
        json={
            "location_id": "unknown-sensor",
            "current_speed": 45.0,
            "timestamp": ORIGIN,
            "weather": {"temperature_2m": 9.5, "precipitation": 4.0},
            "language": "en",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["history_coverage"] == 0.0
    assert len(body["predictions"]) == 3


def test_predict_rejects_invalid_payload(client: TestClient) -> None:
    response = client.post(f"{API}/predict", json={"location_id": "x", "current_speed": -5})
    assert response.status_code == 422


def test_explain_returns_factor_breakdown(client: TestClient, location_id: str) -> None:
    payload = {"location_id": location_id, "current_speed": 32.0, "timestamp": ORIGIN}
    response = client.post(f"{API}/explain", params={"top_k": 4}, json=payload)
    assert response.status_code == 200, response.text
    body = XAIExplainResponse.model_validate(response.json())

    assert 1 <= len(body.top_factors) <= 4
    impacts = [abs(f.impact) for f in body.top_factors]
    assert impacts == sorted(impacts, reverse=True)
    for factor in body.top_factors:
        assert factor.factor
        assert factor.direction == ("increase" if factor.impact > 0 else "decrease")
    assert body.summary_text.endswith(".")

    one_hour = client.post(f"{API}/predict", json=payload).json()["predictions"][0]["predicted_speed"]
    assert body.predicted_speed == pytest.approx(one_hour, abs=0.06)


# ---------------------------------------------------------------------- #
# Benchmark
# ---------------------------------------------------------------------- #
def test_benchmark_metrics_match_chart_schema(client: TestClient) -> None:
    response = client.get(f"{API}/benchmark/metrics")
    assert response.status_code == 200, response.text
    body = BenchmarkSummaryResponse.model_validate(response.json())

    assert set(body.mae_scores) == {"Persistence", "RF", "XGBoost", "LSTM"}
    assert all(v > 0 for v in body.mae_scores.values())
    assert body.best_model in body.mae_scores
    assert [r.category for r in body.radar_metrics] == RADAR_CATEGORIES
    assert body.radar_metric == "skill"
    for row in body.radar_metrics:
        for value in (row.RF, row.XGBoost, row.LSTM):
            assert value is None or 0.0 <= value <= 100.0
    general = body.radar_metrics[0]
    assert None not in (general.RF, general.XGBoost, general.LSTM)
    assert set(body.weather_gain_pct) == {"Persistence", "RF", "XGBoost", "LSTM"}


def test_benchmark_metrics_variant_and_raw_mae(client: TestClient) -> None:
    body = client.get(f"{API}/benchmark/metrics", params={"variant": "no_weather", "radar_metric": "mae"}).json()
    assert body["variant"] == "no_weather"
    assert body["radar_metrics"][0]["RF"] > 0
    assert client.get(f"{API}/benchmark/metrics", params={"variant": "nope"}).status_code == 404


# ---------------------------------------------------------------------- #
# Parking
# ---------------------------------------------------------------------- #
def test_parking_live_returns_facilities(client: TestClient) -> None:
    response = client.get(f"{API}/parking/live")
    assert response.status_code == 200, response.text
    body = ParkingLiveResponse.model_validate(response.json())

    assert body.count == len(body.facilities) == 10
    assert body.source == "mock"
    for facility in body.facilities:
        assert 0 <= facility.empty_capacity <= facility.capacity
        expected = 100.0 * (facility.capacity - facility.empty_capacity) / facility.capacity
        assert facility.occupancy_rate == pytest.approx(expected, abs=0.01)

    filtered = client.get(f"{API}/parking/live", params={"district": "fatih"}).json()
    assert filtered["count"] == 2
    assert {f["district"] for f in filtered["facilities"]} == {"FATİH"}


def test_cors_allows_expo_dev_origin(client: TestClient) -> None:
    response = client.options(
        f"{API}/benchmark/metrics",
        headers={"Origin": "http://localhost:8081", "Access-Control-Request-Method": "GET"},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] in {"*", "http://localhost:8081"}


def test_health_reports_components(client: TestClient) -> None:
    body = client.get(f"{API}/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["history_locations"] == 2
    assert body["traffic_only"]["benchmark_model"] in {"RF (Traffic-Only)", "XGBoost (Traffic-Only)"}
    assert body["traffic_only"]["handover"] is None


def test_endpoints_degrade_without_model(tmp_path: Path) -> None:
    with TestClient(create_app(_offline_settings(tmp_path))) as offline:
        predict = offline.post(f"{API}/predict", json={"location_id": "x", "current_speed": 30})
        assert predict.status_code == 503
        metrics = offline.get(f"{API}/benchmark/metrics")
        assert metrics.status_code == 200, metrics.text
        scores = metrics.json()["mae_scores"]
        assert scores["XGBoost"] == pytest.approx(4.27)
        assert scores["RF"] == pytest.approx(4.91)
        assert scores["LSTM"] == pytest.approx(4.58)
        assert scores["Persistence"] == pytest.approx(6.82)
        assert offline.get(f"{API}/health").json()["model_loaded"] is False
        assert offline.get(f"{API}/parking/live").status_code == 200


# ---------------------------------------------------------------------- #
# ISPARK collector
# ---------------------------------------------------------------------- #
def _record(**overrides: Any) -> IsparkRecord:
    values: dict[str, Any] = {
        "park_id": 1,
        "name": "Test Otoparkı",
        "latitude": 41.01,
        "longitude": 28.97,
        "capacity": 100,
        "empty_capacity": 40,
        "district": "FATİH",
        "park_type": "AÇIK OTOPARK",
        "is_open": True,
        "observed_at": datetime.now(timezone.utc),
        **overrides,
    }
    return IsparkRecord(**values)


class _FakeIsparkClient:
    def __init__(self, records: list[IsparkRecord]) -> None:
        self.records = records

    async def fetch_live(self) -> IsparkFetchResult:
        return IsparkFetchResult(self.records, "live", datetime.now(timezone.utc))

    async def aclose(self) -> None:
        return None


def test_quality_flags() -> None:
    now = datetime.now(timezone.utc)
    max_age = timedelta(minutes=60)
    cases = [
        (_record(), DataQualityFlag.VALID),
        (_record(latitude=None), DataQualityFlag.MISSING_COORDINATES),
        (_record(latitude=10.0), DataQualityFlag.OUT_OF_BOUNDS),
        (_record(capacity=0), DataQualityFlag.INVALID_CAPACITY),
        (_record(empty_capacity=150), DataQualityFlag.INVALID_EMPTY_CAPACITY),
        (_record(empty_capacity=-1), DataQualityFlag.INVALID_EMPTY_CAPACITY),
        (_record(observed_at=now - timedelta(hours=2)), DataQualityFlag.STALE_TIMESTAMP),
        (_record(observed_at=now + timedelta(hours=1)), DataQualityFlag.FUTURE_TIMESTAMP),
    ]
    for record, expected in cases:
        assert evaluate_quality(record, now=now, max_age=max_age) is expected


def test_worker_persists_only_valid_records(tmp_path: Path) -> None:
    repository = ParkingSnapshotRepository(_sqlite_url(tmp_path / "worker.db"))
    records = [_record(park_id=1), _record(park_id=2, capacity=0), _record(park_id=3, empty_capacity=500)]
    worker = ParkingSnapshotWorker(_FakeIsparkClient(records), repository)  # type: ignore[arg-type]

    first = asyncio.run(worker.run_once())
    assert (first.fetched, first.valid, first.saved) == (3, 1, 1)
    assert first.rejected == {"invalid_capacity": 1, "invalid_empty_capacity": 1}
    assert asyncio.run(worker.run_once()).saved == 0

    latest = repository.latest_snapshots()
    assert [s.park_id for s in latest] == [1]
    assert latest[0].occupancy_rate == pytest.approx(60.0)
    assert latest[0].observed_at.tzinfo is not None
    repository.dispose()


def test_worker_start_stop_lifecycle(tmp_path: Path) -> None:
    repository = ParkingSnapshotRepository(_sqlite_url(tmp_path / "loop.db"))
    worker = ParkingSnapshotWorker(
        _FakeIsparkClient([_record()]), repository, interval_seconds=0.05  # type: ignore[arg-type]
    )

    async def scenario() -> None:
        await worker.start()
        assert worker.is_running
        await asyncio.sleep(0.2)
        await worker.stop()

    asyncio.run(scenario())
    assert not worker.is_running
    assert worker.last_stats is not None and worker.last_stats.error is None
    assert repository.count() == 1
    repository.dispose()


def test_ispark_client_parses_live_payload(tmp_path: Path) -> None:
    payload = [
        {
            "parkID": 42,
            "parkName": "Sultanahmet Otoparkı",
            "lat": "41,0054",
            "lng": "28.9768",
            "capacity": "120",
            "emptyCapacity": 30,
            "district": "FATİH",
            "parkType": "AÇIK OTOPARK",
            "isOpen": 1,
        }
    ]

    async def run() -> IsparkFetchResult:
        http = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)))
        client = IsparkClient(_offline_settings(tmp_path, ispark_use_mock=False), http_client=http)
        result = await client.fetch_live()
        await http.aclose()
        return result

    result = asyncio.run(run())
    assert result.source == "live" and result.error is None
    record = result.records[0]
    assert (record.park_id, record.capacity, record.empty_capacity) == (42, 120, 30)
    assert record.latitude == pytest.approx(41.0054)
    assert record.is_open is True


def test_ispark_client_falls_back_to_mock_when_offline(tmp_path: Path) -> None:
    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network unreachable", request=request)

    async def run() -> IsparkFetchResult:
        http = httpx.AsyncClient(transport=httpx.MockTransport(offline))
        client = IsparkClient(
            _offline_settings(tmp_path, ispark_use_mock=False),
            http_client=http,
            retry_policy=RetryPolicy(max_retries=0),
        )
        result = await client.fetch_live()
        await http.aclose()
        return result

    result = asyncio.run(run())
    assert result.source == "mock"
    assert result.error is not None
    assert len(result.records) == 10
    assert all(0 <= r.empty_capacity <= r.capacity for r in result.records if r.capacity and r.empty_capacity is not None)
