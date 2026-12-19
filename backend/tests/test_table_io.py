"""CSV-first table loading for App Control–blocked parquet engines."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from app.core.config import BACKEND_DIR
from app.services.table_io import read_table, resolve_table_path, sibling_csv

REGISTRY = BACKEND_DIR / "models" / "xgb_v003_traffic_only"
PARQUET = REGISTRY / "cell_encoding.parquet"
CSV = REGISTRY / "cell_encoding.csv"

pytestmark = pytest.mark.skipif(not CSV.is_file(), reason="cell_encoding.csv not exported yet")


def test_resolve_prefers_csv_beside_parquet() -> None:
    assert sibling_csv(PARQUET) == CSV
    assert resolve_table_path(PARQUET) == CSV


def test_read_table_loads_csv_without_parquet_engine(tmp_path: Path) -> None:
    frame = pd.DataFrame({"geohash": ["sxk8zb"], "cell_lat": [41.0], "cell_lon": [29.0]})
    parquet = tmp_path / "demo.parquet"
    csv_path = tmp_path / "demo.csv"
    # Only CSV exists — must not attempt a real parquet read.
    frame.to_csv(csv_path, index=False)
    loaded = read_table(parquet, columns=["geohash", "cell_lat"])
    assert list(loaded.columns) == ["geohash", "cell_lat"]
    assert loaded.iloc[0]["geohash"] == "sxk8zb"


def test_registry_csv_matches_expected_shape() -> None:
    frame = read_table(PARQUET)
    assert len(frame) == 2458
    assert "geohash" in frame.columns and "cell_train_speed_p85" in frame.columns
