"""Corridor id resolution (no frozen model required)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.services.corridors import CorridorCatalog, corridor_key, weighted_mean


def test_builtin_corridors_and_geohash_passthrough() -> None:
    catalog = CorridorCatalog()
    direct = catalog.resolve("SXK8ZB")
    assert direct.kind == "geohash" and direct.cells == ("sxk8zb",)

    for raw, cells in (
        ("D100_KARTAL_D1", ("sxk8zb",)),
        ("d100-kartal-d2", ("sxkb8x",)),
        ("D100_KARTAL", ("sxk8zb", "sxkb8x")),
        ("TEM_MAHMUTBEY_T1", ("sxk3xg",)),
        ("tem-mahmutbey-t2", ("sxk98e",)),
        ("TEM_MAHMUTBEY", ("sxk3xg", "sxk98e")),
        ("d100-kartal-anadolu", ("sxk8zb",)),
        ("d100_kartal_anadolu", ("sxk8zb",)),
        ("tem-mahmutbey-avrupa", ("sxk3xg",)),
        ("tem_mahmutbey_avrupa", ("sxk3xg",)),
    ):
        resolved = catalog.resolve(raw)
        assert resolved.kind == "corridor", raw
        assert resolved.cells == cells
    assert catalog.resolve("unknown-sensor").kind == "other"
    assert corridor_key(" d100-kartal ") == "D100_KARTAL"


def test_mapping_file_overrides_builtin(tmp_path: Path) -> None:
    path = tmp_path / "corridors.json"
    path.write_text(
        json.dumps({"corridors": {"D100_KARTAL_D1": ["sxkb8x"], "CUSTOM_YOL": {"geohashes": ["sxk8zb"]}}}),
        encoding="utf-8",
    )
    catalog = CorridorCatalog.from_settings(
        Settings(
            data_dir=tmp_path / "empty",
            model_artifacts_dir=tmp_path / "artifacts",
            handover_model_dir=tmp_path / "no-registry",
            corridor_map_path=path,
            serving_use_live_weather=False,
            ispark_use_mock=True,
            ispark_worker_enabled=False,
            ispark_database_url=f"sqlite:///{(tmp_path / 'p.db').as_posix()}",
            handover_preload=False,
        )
    )
    assert catalog.resolve("D100_KARTAL_D1").cells == ("sxkb8x",)
    assert catalog.resolve("CUSTOM_YOL").cells == ("sxk8zb",)
    assert catalog.resolve("TEM_MAHMUTBEY_T1").cells == ("sxk3xg",)


def test_corridor_file_with_utf8_bom_loads(tmp_path: Path) -> None:
    path = tmp_path / "corridors.json"
    path.write_text(
        json.dumps({"d100-kartal-anadolu": ["sxk8zb"], "tem-mahmutbey-avrupa": ["sxk3xg"]}),
        encoding="utf-8-sig",
    )
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    catalog = CorridorCatalog.from_settings(
        Settings(
            data_dir=tmp_path / "empty",
            model_artifacts_dir=tmp_path / "artifacts",
            handover_model_dir=tmp_path / "no-registry",
            corridor_map_path=path,
            serving_use_live_weather=False,
            ispark_use_mock=True,
            ispark_worker_enabled=False,
            ispark_database_url=f"sqlite:///{(tmp_path / 'p.db').as_posix()}",
            handover_preload=False,
        )
    )
    assert catalog.resolve("d100-kartal-anadolu").cells == ("sxk8zb",)
    assert catalog.resolve("tem_mahmutbey_avrupa").cells == ("sxk3xg",)


def test_weighted_mean_falls_back_to_equal_weights() -> None:
    assert weighted_mean([10.0, 30.0], [1.0, 3.0]) == pytest.approx(25.0)
    assert weighted_mean([10.0, 30.0], [0.0, float("nan")]) == pytest.approx(20.0)
    with pytest.raises(ValueError):
        weighted_mean([float("nan")], [1.0])
