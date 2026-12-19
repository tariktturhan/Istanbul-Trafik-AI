from __future__ import annotations

import asyncio
from datetime import date

import httpx
import numpy as np
import pandas as pd
import pytest

from app.data.parking_repository import (
    ParkingSnapshot,
    ParkingSnapshotRepository,
    corridor_parking_occupancy,
    filter_sensor_snapshots,
    is_sensor_park_type,
    stuck_full_facilities,
)
from app.data.weather_client import (
    OpenMeteoClient,
    RetryPolicy,
    WeatherAPIError,
    afetch_historical_weather,
    fetch_historical_weather,
)
from app.core.config import BACKEND_DIR
from app.pipeline.feature_engineering import (
    NAIVE_TIMESTAMP_ASSUMPTION,
    TrafficFeaturePipeline,
    load_historical_weather,
    to_local_naive,
    weather_alignment_report,
)
from app.pipeline.splitters import (
    ChronologicalSplitError,
    chronological_split,
    validate_chronological_order,
)

HOURS = 24 * 14


def _traffic(hours: int = HOURS, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01", periods=hours, freq="h")
    rows = []
    for loc, (lat, lon) in enumerate([(41.01, 28.97), (41.05, 29.01)]):
        speed = 50 + 10 * np.sin(np.arange(hours) / 3) + rng.normal(0, 1, hours) + loc
        rows.append(
            pd.DataFrame(
                {
                    "timestamp": ts,
                    "latitude": lat,
                    "longitude": lon,
                    "avg_speed": speed,
                    "min_speed": speed - 5,
                    "max_speed": speed + 5,
                    "vehicle_count": rng.integers(50, 500, hours),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _weather(hours: int = HOURS) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=hours, freq="h")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "temperature_2m": np.linspace(0, 10, hours),
            "precipitation": np.where(np.arange(hours) % 10 == 0, 1.0, 0.0),
            "rain": 0.0,
            "weather_code": 3,
            "wind_speed_10m": 10.0,
        }
    )


def test_lags_and_target_are_exact_hour_offsets() -> None:
    raw = _traffic().drop(index=[5, 6])
    frame = TrafficFeaturePipeline().build(raw)
    loc = frame[frame["location_id"] == frame["location_id"].iloc[0]].set_index("timestamp")

    t = pd.Timestamp("2024-01-08 12:00")
    assert loc.loc[t, "avg_speed_lag_1h"] == loc.loc[t - pd.Timedelta(hours=1), "avg_speed"]
    assert loc.loc[t, "avg_speed_lag_168h"] == loc.loc[t - pd.Timedelta(hours=168), "avg_speed"]
    assert loc.loc[t, "target_avg_speed_t_plus_1h"] == loc.loc[t + pd.Timedelta(hours=1), "avg_speed"]
    assert pd.isna(loc.loc[pd.Timestamp("2024-01-01 06:00"), "avg_speed"])


def test_rolling_features_use_only_past_points() -> None:
    raw = _traffic()
    frame = TrafficFeaturePipeline().build(raw)
    loc_id = frame["location_id"].iloc[0]
    loc = frame[frame["location_id"] == loc_id].set_index("timestamp")
    t = pd.Timestamp("2024-01-05 10:00")
    window = loc.loc[t - pd.Timedelta(hours=3) : t - pd.Timedelta(hours=1), "avg_speed"]
    assert loc.loc[t, "avg_speed_roll_mean_3h"] == pytest.approx(window.mean())

    perturbed = raw.copy()
    future = perturbed["timestamp"] >= t
    perturbed.loc[future, ["avg_speed", "vehicle_count"]] *= 100
    frame_p = TrafficFeaturePipeline().build(perturbed)
    pipe = TrafficFeaturePipeline()
    cols = [*pipe.lag_feature_names(), *pipe.rolling_feature_names()]
    before = frame["timestamp"] <= t
    pd.testing.assert_frame_equal(frame.loc[before, cols], frame_p.loc[before, cols])


def test_ablation_matrices_share_rows() -> None:
    ablation = TrafficFeaturePipeline().build_ablation_matrices(_traffic(), _weather())
    assert ablation.full.X.index.equals(ablation.no_weather.X.index)
    assert ablation.weather_feature_names
    assert not any(c.startswith("weather_") for c in ablation.no_weather.feature_names)
    assert not ablation.full.X.isna().any().any()


def test_chronological_split_is_ordered_and_purged() -> None:
    frame = TrafficFeaturePipeline().build(_traffic())
    split = chronological_split(frame, gap_hours=1)
    assert split.train["timestamp"].max() < split.validation["timestamp"].min()
    assert split.validation["timestamp"].max() < split.test["timestamp"].min()
    assert split.validation["timestamp"].min() - split.train["timestamp"].max() > pd.Timedelta(hours=1)
    assert set(split.train["timestamp"]).isdisjoint(split.test["timestamp"])


def test_validation_rejects_overlap() -> None:
    ts = pd.Series(pd.date_range("2024-01-01", periods=10, freq="h"))
    with pytest.raises(ChronologicalSplitError):
        validate_chronological_order(ts[:6], ts[5:8], ts[8:])
    with pytest.raises(ChronologicalSplitError):
        validate_chronological_order(ts[4:], ts[:2], ts[2:4])


def test_weather_client_retries_then_parses() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": True, "reason": "busy"})
        return httpx.Response(
            200,
            json={
                "hourly": {
                    "time": ["2024-01-01T00:00", "2024-01-01T01:00"],
                    "temperature_2m": [1.0, 2.0],
                    "precipitation": [0.0, 0.2],
                    "rain": [0.0, 0.2],
                    "weather_code": [3, 61],
                    "wind_speed_10m": [8.0, 9.5],
                }
            },
        )

    async def run() -> pd.DataFrame:
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async with OpenMeteoClient(
            http_client=http, retry_policy=RetryPolicy(max_retries=2, backoff_base_seconds=0.01)
        ) as client:
            result = await client.fetch_historical(date(2024, 1, 1), date(2024, 1, 1))
        await http.aclose()
        return result

    df = asyncio.run(run())
    assert calls["n"] == 2
    assert list(df.columns) == [
        "timestamp", "temperature_2m", "precipitation", "rain", "weather_code", "wind_speed_10m",
    ]
    assert len(df) == 2


def test_weather_client_does_not_retry_client_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": True, "reason": "bad variable"})

    async def run() -> None:
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async with OpenMeteoClient(http_client=http) as client:
            await client.fetch_forecast()
        await http.aclose()

    with pytest.raises(WeatherAPIError, match="bad variable"):
        asyncio.run(run())


# ---------------------------------------------------------------------- #
# Historical weather helper
# ---------------------------------------------------------------------- #
def _archive_handler(seen: list[httpx.Request]):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        params = request.url.params
        times = pd.date_range(params["start_date"], pd.Timestamp(params["end_date"]) + pd.Timedelta(hours=23), freq="h")
        times = times.delete(30)  # 2024-01-02 06:00 UTC missing upstream
        n = len(times)
        return httpx.Response(
            200,
            json={
                "hourly": {
                    "time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
                    "temperature_2m": list(np.linspace(5, 10, n)),
                    "precipitation": [0.2] * n,
                    "rain": [0.2] * n,
                    "weather_code": [61] * n,
                    "wind_speed_10m": [12.5] * n,
                }
            },
        )

    return handler


def test_fetch_historical_weather_returns_local_hourly_grid() -> None:
    seen: list[httpx.Request] = []

    async def run() -> pd.DataFrame:
        http = httpx.AsyncClient(transport=httpx.MockTransport(_archive_handler(seen)))
        frame = await afetch_historical_weather(
            "2024-01-02", date(2024, 1, 3), variables=("temperature_2m", "precipitation", "rain", "weathercode", "windspeed_10m"),
            http_client=http,
        )
        await http.aclose()
        return frame

    df = asyncio.run(run())
    params = seen[0].url.params
    assert params["timezone"] == "UTC"
    assert params["start_date"] == "2024-01-01" and params["end_date"] == "2024-01-03"
    assert (float(params["latitude"]), float(params["longitude"])) == (40.9, 29.2)
    assert params["hourly"] == "temperature_2m,precipitation,rain,weather_code,wind_speed_10m"

    assert list(df.columns) == ["timestamp", "temperature_2m", "precipitation", "rain", "weather_code", "wind_speed_10m"]
    assert str(df["timestamp"].dt.tz) == "Europe/Istanbul"
    assert len(df) == 48 and df["timestamp"].is_monotonic_increasing and df["timestamp"].is_unique
    assert df["timestamp"].iloc[0] == pd.Timestamp("2024-01-02 00:00", tz="Europe/Istanbul")
    assert str(df["weather_code"].dtype) == "Int64"
    assert df["wind_speed_10m"].dropna().eq(12.5).all()
    by_ts = df.set_index("timestamp")
    # Local midnight is 21:00 UTC of the previous day (index 21 of the UTC series).
    assert by_ts.at[pd.Timestamp("2024-01-02 00:00", tz="Europe/Istanbul"), "temperature_2m"] == pytest.approx(
        np.linspace(5, 10, 71)[21]
    )
    # The hour missing upstream stays NaN instead of shifting later values.
    assert by_ts.loc[pd.Timestamp("2024-01-02 09:00", tz="Europe/Istanbul")].isna().all()

    pipeline_frame = TrafficFeaturePipeline().build(_traffic(hours=24 * 4), df)
    assert pipeline_frame["weather_temperature_2m"].notna().any()


def test_fetch_historical_weather_refuses_running_loop() -> None:
    async def run() -> None:
        fetch_historical_weather("2024-01-01", "2024-01-01")

    with pytest.raises(RuntimeError, match="afetch_historical_weather"):
        asyncio.run(run())


# ---------------------------------------------------------------------- #
# Rain features
# ---------------------------------------------------------------------- #
def test_is_raining_and_rain_x_peak() -> None:
    weather = _weather()
    weather.loc[weather.index % 10 == 5, "precipitation"] = 0.1  # exactly at the threshold -> raining
    frame = TrafficFeaturePipeline().build(_traffic(), weather)
    precip = frame["weather_precipitation"]
    known = precip.notna()
    np.testing.assert_array_equal(frame.loc[known, "weather_is_raining"], (precip[known] >= 0.1).astype(float))
    assert (frame.loc[precip == 0.1, "weather_is_raining"] == 1.0).all()

    lead = frame["weather_precipitation_lead_1h"]
    rows = lead.notna()
    expected = (lead[rows] >= 0.1).astype(float) * frame.loc[rows, "is_rush_hour"]
    np.testing.assert_array_equal(frame.loc[rows, "weather_rain_x_peak"], expected)
    assert frame["weather_rain_x_peak"].max() == 1.0

    ablation = TrafficFeaturePipeline().build_ablation_matrices(_traffic(), weather)
    assert {"weather_is_raining", "weather_rain_x_peak", "weather_wind_speed_10m"} <= set(ablation.weather_feature_names)
    assert not set(ablation.weather_feature_names) & set(ablation.no_weather.feature_names)


def test_historical_weather_csv_aligns_to_naive_istanbul() -> None:
    archive = BACKEND_DIR / "data" / "historical_weather_2024_2025jan.csv"
    if not archive.is_file():
        pytest.skip("historical weather CSV not installed")
    weather = load_historical_weather([archive])
    assert list(weather.columns) == [
        "timestamp", "temperature_2m", "precipitation", "rain", "weather_code", "wind_speed_10m",
    ]
    assert weather["timestamp"].dt.tz is None
    assert weather["timestamp"].iloc[0] == pd.Timestamp("2024-01-01 00:00")
    assert weather["timestamp"].is_monotonic_increasing and weather["timestamp"].is_unique

    raw = pd.read_csv(archive, parse_dates=["timestamp"])
    local = to_local_naive(raw["timestamp"], "Europe/Istanbul")
    pd.testing.assert_series_equal(weather["timestamp"], local.dt.floor("h"), check_names=False)

    traffic = _traffic()
    report = weather_alignment_report(traffic, weather)
    assert report["assumption"] == NAIVE_TIMESTAMP_ASSUMPTION
    assert report["coverage"] == 1.0
    assert report["timezone"] == "Europe/Istanbul"

    matrices = TrafficFeaturePipeline().build_experiment_matrices(traffic, weather)
    assert matrices.full.X.index.equals(matrices.no_weather.X.index)
    assert "weather_temperature_2m" in matrices.full.feature_names
    assert "weather_temperature_2m" not in matrices.no_weather.feature_names


# ---------------------------------------------------------------------- #
# ISPARK filtering & corridor occupancy
# ---------------------------------------------------------------------- #
def _snapshot_frame(rows: list[tuple[int, str, float, float, int, float, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["park_id", "park_type", "latitude", "longitude", "capacity", "occupancy_rate", "observed_at"]
    ).assign(observed_at=lambda d: pd.to_datetime(d["observed_at"], utc=True))


def test_sensor_park_type_filter() -> None:
    assert is_sensor_park_type("KAPALI OTOPARK")
    assert is_sensor_park_type("AÇIK OTOPARK")
    assert is_sensor_park_type("Katlı Otopark")
    assert not is_sensor_park_type("YOL ÜSTÜ")
    assert not is_sensor_park_type("YOLÜSTÜ OTOPARK")
    assert not is_sensor_park_type(None)
    assert not is_sensor_park_type("BİLİNMEYEN")


def test_stuck_full_sensors_need_a_long_window() -> None:
    hours = pd.date_range("2024-01-02 06:00", periods=10, freq="h", tz="UTC")
    long_full = [(1, "KAPALI OTOPARK", 41.0, 29.0, 100, 100.0, str(t)) for t in hours]
    short_full = [(2, "KAPALI OTOPARK", 41.0, 29.0, 100, 100.0, str(t)) for t in hours[:3]]
    varying = [(3, "KAPALI OTOPARK", 41.0, 29.0, 100, 100.0 - i, str(t)) for i, t in enumerate(hours)]
    roadside = [(4, "YOL ÜSTÜ", 41.0, 29.0, 20, 50.0, str(hours[0]))]
    no_capacity = [(5, "AÇIK OTOPARK", 41.0, 29.0, 0, 0.0, str(hours[0]))]
    frame = _snapshot_frame([*long_full, *short_full, *varying, *roadside, *no_capacity])

    assert stuck_full_facilities(frame) == {1}
    assert set(filter_sensor_snapshots(frame)["park_id"]) == {2, 3}


def test_corridor_parking_occupancy_is_capacity_weighted_within_radius() -> None:
    snapshots = _snapshot_frame(
        [
            (1, "KAPALI OTOPARK", 41.0105, 28.9705, 100, 50.0, "2024-01-02T07:15Z"),
            (1, "KAPALI OTOPARK", 41.0105, 28.9705, 100, 70.0, "2024-01-02T07:45Z"),
            (2, "AÇIK OTOPARK", 41.0120, 28.9720, 300, 90.0, "2024-01-02T07:20Z"),
            (3, "AÇIK OTOPARK", 41.2000, 29.2000, 500, 10.0, "2024-01-02T07:20Z"),
        ]
    )
    segments = pd.DataFrame({"location_id": ["a", "far"], "latitude": [41.01, 40.80], "longitude": [28.97, 28.60]})
    out = corridor_parking_occupancy(snapshots, segments, radius_m=500)

    assert list(out["location_id"]) == ["a"]
    row = out.iloc[0]
    assert row["timestamp"] == pd.Timestamp("2024-01-02 10:00")  # 07:xx UTC -> 10:00 Istanbul
    assert row["parking_occupancy_rate"] == pytest.approx((60.0 * 100 + 90.0 * 300) / 400)
    assert (row["parking_facility_count"], row["parking_capacity"]) == (2.0, 400.0)


def test_repository_corridor_occupancy_roundtrip(tmp_path) -> None:
    repo = ParkingSnapshotRepository(f"sqlite:///{(tmp_path / 'p.db').as_posix()}")
    observed = pd.Timestamp("2024-01-02T07:15Z").to_pydatetime()

    def snap(park_id: int, park_type: str, occupancy: float) -> ParkingSnapshot:
        return ParkingSnapshot(
            park_id=park_id, name=f"P{park_id}", district="FATİH", park_type=park_type,
            latitude=41.0105, longitude=28.9705, capacity=100, empty_capacity=int(100 - occupancy),
            occupancy_rate=occupancy, observed_at=observed, collected_at=observed,
            source="live", data_quality_flag="valid",
        )

    repo.save_snapshots([snap(1, "KAPALI OTOPARK", 40.0), snap(2, "YOL ÜSTÜ", 100.0)])
    assert len(repo.snapshot_frame()) == 2
    assert list(repo.sensor_snapshot_frame()["park_id"]) == [1]
    segments = pd.DataFrame({"location_id": ["a"], "latitude": [41.01], "longitude": [28.97]})
    out = repo.corridor_occupancy(segments, radius_m=500)
    assert out["parking_occupancy_rate"].tolist() == [40.0]
    repo.dispose()


def test_pipeline_merges_parking_features() -> None:
    snapshots = _snapshot_frame(
        [
            (1, "KAPALI OTOPARK", 41.0105, 28.9705, 100, 50.0, "2024-01-02T07:15Z"),
            (1, "KAPALI OTOPARK", 41.0105, 28.9705, 100, 70.0, "2024-01-02T08:15Z"),
            (9, "YOL ÜSTÜ", 41.0105, 28.9705, 50, 100.0, "2024-01-02T07:15Z"),
        ]
    )
    pipe = TrafficFeaturePipeline(include_parking=True, parking_radius_m=500)
    ablation = pipe.build_ablation_matrices(_traffic(), _weather(), parking=snapshots)
    parking_cols = pipe.parking_feature_names()
    assert set(parking_cols) <= set(ablation.no_weather.feature_names)
    assert not set(parking_cols) & set(ablation.weather_feature_names)
    assert not ablation.full.X.isna().any().any()

    frame = pipe.build(_traffic(), _weather(), snapshots)
    loc = frame[frame["location_id"] == "41.01_28.97"].set_index("timestamp")
    assert loc.loc[pd.Timestamp("2024-01-02 10:00"), "parking_occupancy_rate"] == 50.0
    assert loc.loc[pd.Timestamp("2024-01-02 11:00"), "parking_occupancy_change_1h"] == 20.0
    assert loc["parking_data_available"].sum() == 2
    other = frame[frame["location_id"] != "41.01_28.97"]
    assert (other["parking_data_available"] == 0).all() and (other["parking_occupancy_rate"] == 0).all()

    no_data = TrafficFeaturePipeline(include_parking=True).build(_traffic(), _weather())
    assert (no_data[parking_cols] == 0).all().all()

