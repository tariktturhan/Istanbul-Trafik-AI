"""Serving history keeps the last N hours per location; pre-filtering must not change that."""

from __future__ import annotations

import pandas as pd

from app.core.config import Settings
from app.pipeline.feature_engineering import TrafficFeaturePipeline
from app.services.inference import TrafficHistoryStore, _within_history_window


def _ibb_rows(geohash: str, start: str, hours: int) -> pd.DataFrame:
    stamps = pd.date_range(start, periods=hours, freq="h")
    return pd.DataFrame(
        {
            "DATE_TIME": stamps.strftime("%Y-%m-%d %H:%M:%S"),
            "LATITUDE": 41.0,
            "LONGITUDE": 29.0,
            "GEOHASH": geohash,
            "MINIMUM_SPEED": 10,
            "MAXIMUM_SPEED": 90,
            "AVERAGE_SPEED": range(hours),
            "NUMBER_OF_VEHICLES": 5,
        }
    )


def test_window_is_per_location_so_a_sensor_that_stopped_early_keeps_its_last_hours() -> None:
    # sxk9aa reports for 100 h; sxk9bb stops 60 h earlier. Each keeps its own last 24 h.
    raw = pd.concat([_ibb_rows("sxk9aa", "2025-01-01", 100), _ibb_rows("sxk9bb", "2025-01-01", 40)])
    store = TrafficHistoryStore.from_frame(raw, TrafficFeaturePipeline(Settings()), max_hours=24)

    late = store.history("sxk9aa", before=pd.Timestamp("2030-01-01"))
    early = store.history("sxk9bb", before=pd.Timestamp("2030-01-01"))
    assert len(late) == 24 and late["avg_speed"].iloc[-1] == 99
    assert len(early) == 24 and early["avg_speed"].iloc[0] == 16 and early["avg_speed"].iloc[-1] == 39


def test_prefilter_drops_only_rows_outside_every_window() -> None:
    raw = pd.concat([_ibb_rows("sxk9aa", "2025-01-01", 100), _ibb_rows("sxk9bb", "2025-01-01", 40)])
    renamed = raw.rename(columns={"DATE_TIME": "timestamp", "GEOHASH": "geohash"})
    kept = _within_history_window(renamed, 24)
    # 24 h window plus one spare hour per location.
    assert (kept["geohash"] == "sxk9aa").sum() == 25
    assert (kept["geohash"] == "sxk9bb").sum() == 25


def test_prefilter_leaves_frames_without_timestamps_alone() -> None:
    frame = pd.DataFrame({"geohash": ["a"], "avg_speed": [1.0]})
    assert _within_history_window(frame, 24) is frame
