"""Diurnal blending of recent speed lags for look-ahead (route horizon) forecasts."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from app.core.config import BACKEND_DIR, Settings
from app.models.diurnal import blend_alpha, blend_recent_lags, diurnal_factor, target_baseline
from app.models.handover import HandoverTrafficOnlyModel
from app.services.geohash import decode_center
from app.services.inference import VALUE_COLUMNS, TrafficHistoryStore, TrafficInferenceService
from app.services.routing_service import build_route_from_geometry
from app.services.weather import StaticWeatherProvider

IST = ZoneInfo("Europe/Istanbul")
REGISTRY = BACKEND_DIR / "models" / "xgb_v003_traffic_only"
FIXTURES = Path(__file__).parent / "fixtures" / "handover_v003"


def _frame(index: pd.DatetimeIndex, speeds: list[float] | np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"avg_speed": np.asarray(speeds, dtype=float), "vehicle_count": 10.0}, index=index)


def test_alpha_decays_with_the_horizon() -> None:
    assert blend_alpha(0) == 0.0
    assert blend_alpha(-2) == 0.0
    assert blend_alpha(1) == pytest.approx(0.22)
    assert blend_alpha(3) == pytest.approx(0.66)
    assert blend_alpha(6) == pytest.approx(0.85)
    assert blend_alpha(12) == pytest.approx(0.85)


def test_diurnal_factor_bands() -> None:
    assert all(0.92 <= diurnal_factor(h, 1) <= 0.98 for h in range(0, 6))
    assert all(0.50 <= diurnal_factor(h, 1) <= 0.65 for h in (7, 8, 9, 17, 18, 19))
    assert all(0.78 <= diurnal_factor(h, 1) <= 0.88 for h in (10, 11, 12, 13, 20, 21, 22))
    assert diurnal_factor(8, 6) > diurnal_factor(8, 1)  # Sunday morning is not a rush


def test_now_is_left_untouched() -> None:
    index = pd.date_range("2024-11-05 00:00", "2024-11-12 19:00", freq="h")
    frame = _frame(index, np.full(len(index), 13.0))
    assert blend_recent_lags(frame, index[-1], 1, 0, 80.0) is frame


def test_recent_rush_lags_blend_toward_the_target_hour_profile() -> None:
    # A week where 02:00 runs at 70 km/h and everything else at 30; the last day is a 13 km/h jam.
    index = pd.date_range("2024-11-05 00:00", "2024-11-12 19:00", freq="h")
    speeds = np.where(index.hour == 2, 70.0, 30.0)
    speeds[index > pd.Timestamp("2024-11-11 19:00")] = 13.0
    frame = _frame(index, speeds)
    reference = pd.Timestamp("2024-11-12 19:00")

    blended = blend_recent_lags(frame, reference, 7, 6, None)  # target 2024-11-13 02:00
    alpha = 0.85
    expected = (1 - alpha) * 13.0 + alpha * 70.0
    assert blended.loc[reference, "avg_speed"] == pytest.approx(expected)
    assert blended.loc[reference - pd.Timedelta(hours=3), "avg_speed"] == pytest.approx(expected)
    # Older hours and the target-aligned daily lag are not touched.
    assert blended.loc[pd.Timestamp("2024-11-10 12:00"), "avg_speed"] == 30.0
    daily = pd.Timestamp("2024-11-12 02:00")
    assert blended.loc[daily, "avg_speed"] == frame.loc[daily, "avg_speed"]
    assert frame.loc[reference, "avg_speed"] == 13.0  # input not mutated


def test_baseline_falls_back_to_free_flow_times_the_diurnal_factor() -> None:
    index = pd.date_range("2024-11-12 18:00", "2024-11-12 19:00", freq="h")
    frame = _frame(index, [13.0, 13.0])
    target = pd.Timestamp("2024-11-13 02:00")
    assert target_baseline(frame, index[-1], target, 80.0) == pytest.approx(80.0 * diurnal_factor(2, 2))
    blended = blend_recent_lags(frame, index[-1], 7, 6, 80.0)
    assert blended["avg_speed"].iloc[-1] == pytest.approx(0.15 * 13.0 + 0.85 * 80.0 * diurnal_factor(2, 2))
    assert blend_recent_lags(frame, index[-1], 7, 6, None) is frame  # nothing to blend toward


# ---------------------------------------------------------------------- #
# Real xgb_v003: a 19:45 route scored now vs +6 h (01:45)
# ---------------------------------------------------------------------- #
def _fixture_store() -> TrafficHistoryStore:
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
    return TrafficHistoryStore(frames)


@pytest.mark.skipif(not (REGISTRY / "manifest.json").is_file(), reason="handover registry not installed")
def test_corridor_blending_is_opt_in() -> None:
    handover = HandoverTrafficOnlyModel(REGISTRY)
    store = _fixture_store()
    reference = pd.Timestamp("2024-11-12 17:00")
    history = store.history("sxk8zb", before=reference + pd.Timedelta(hours=1))
    frozen = handover.predict("sxk8zb", history, reference)
    again = handover.predict("sxk8zb", history, reference, diurnal_blend=False)
    blended = handover.predict("sxk8zb", history, reference, diurnal_blend=True)
    assert {h: r["pred_speed_kmh"] for h, r in frozen.items()} == {h: r["pred_speed_kmh"] for h, r in again.items()}
    assert sorted(blended) == [1, 3, 6]
    assert any(abs(blended[h]["pred_speed_kmh"] - frozen[h]["pred_speed_kmh"]) > 0.1 for h in (1, 3, 6))


@pytest.mark.skipif(not (REGISTRY / "manifest.json").is_file(), reason="handover registry not installed")
def test_evening_route_clears_up_six_hours_later(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[1]
    settings = Settings(
        data_dir=root / "data",
        handover_model_dir=REGISTRY,
        serving_use_live_weather=False,
        ispark_worker_enabled=False,
        ispark_use_mock=True,
        # The ablation below re-scores the same hour with another alpha.
        route_speed_cache_ttl_seconds=0,
    )
    service = TrafficInferenceService(
        None,
        settings=settings,
        history=_fixture_store(),
        weather_provider=StaticWeatherProvider(),
        handover=HandoverTrafficOnlyModel(REGISTRY),
    )
    # Kadıköy → D-100 Kartal fixture cells (with stored history) → Kartal; most cells have none.
    waypoints = [(40.990, 29.040), decode_center("sxk8zb"), decode_center("sxkb8x"), (40.890, 29.190)]
    line: list[list[float]] = []
    for (lat0, lon0), (lat1, lon1) in zip(waypoints, waypoints[1:]):
        for step in range(40):
            line.append([lon0 + (lon1 - lon0) * step / 40, lat0 + (lat1 - lat0) * step / 40])
    line.append([waypoints[-1][1], waypoints[-1][0]])

    departure = datetime(2024, 11, 12, 19, 45, tzinfo=IST)
    now = build_route_from_geometry(service, line, departure)
    later = build_route_from_geometry(
        service, line, departure + pd.Timedelta(hours=6), routing_mode="direct", lead_hours=6
    )

    assert all(stop.prediction_source.startswith("XGBoost v003") for stop in now.stops + later.stops)
    assert later.predicted_duration_minutes < now.predicted_duration_minutes * 0.85
    assert len(now.stops) == len(later.stops) and len(now.stops) >= 4
    for a, b in zip(now.stops[1:], later.stops[1:]):
        assert b.predicted_speed_kmh > a.predicted_speed_kmh, (a.name, a.predicted_speed_kmh, b.predicted_speed_kmh)
        assert b.estimated_arrival_min < a.estimated_arrival_min

    # Without blending the carried-forward rush lags keep 01:45 as slow as 19:45.
    monkeypatch.setattr("app.models.diurnal.ALPHA_PER_HOUR", 0.0)
    unblended = build_route_from_geometry(service, line, departure + pd.Timedelta(hours=6), lead_hours=6)
    assert unblended.predicted_duration_minutes > later.predicted_duration_minutes * 1.2
    print(
        f"\n19:45 now: {now.predicted_duration_minutes} min, +6h (01:45): {later.predicted_duration_minutes} min\n"
        + "\n".join(
            f"  {a.name:<14} {a.geohash} {a.predicted_speed_kmh:6.1f} → {b.predicted_speed_kmh:6.1f} km/h"
            for a, b in zip(now.stops, later.stops)
        )
    )
