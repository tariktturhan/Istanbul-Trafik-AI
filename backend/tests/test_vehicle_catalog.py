from __future__ import annotations

import json
from pathlib import Path

import pytest

CATALOG = Path(__file__).resolve().parents[1] / "data" / "vehicle_catalog.json"
FUEL_TYPES = {"benzin", "dizel", "hibrit", "lpg", "elektrik"}


@pytest.fixture(scope="module")
def vehicles() -> list[dict]:
    payload = json.loads(CATALOG.read_text(encoding="utf-8"))
    return payload["vehicles"]


def test_catalog_has_toyota_rows_from_official_source(vehicles: list[dict]) -> None:
    toyota = [v for v in vehicles if v["brand"] == "Toyota"]
    assert len(toyota) == 32
    assert {v["source_url"] for v in toyota} == {
        "https://www.toyota.com.tr/content/dam/toyota/nmsc/turkey/yasal-bilgilendirme/yakit-ekonomisi-ve-co2-emisyonu.pdf"
    }


def test_known_toyota_row_matches_pdf(vehicles: list[dict]) -> None:
    match = [v for v in vehicles if v["brand"] == "Toyota" and v["model"] == "C-HR" and v["trim"] == "1.8 HYBRID FLAME e-CVT"]
    assert len(match) == 1
    assert match[0]["combined_l_per_100km_min"] == 4.7
    assert match[0]["co2_g_per_km_min"] == 105
    assert match[0]["fuel_type"] == "hibrit"


def test_every_entry_is_sourced_and_ranges_are_ordered(vehicles: list[dict]) -> None:
    for v in vehicles:
        assert v["source"] and v["source_url"].startswith("https://"), v["model"]
        assert v["fuel_type"] in FUEL_TYPES, v["model"]
        for key in ("combined_l_per_100km", "co2_g_per_km"):
            lo, hi = v[f"{key}_min"], v[f"{key}_max"]
            assert (lo is None) == (hi is None), (v["model"], key)
            if lo is not None:
                assert 0 < lo <= hi, (v["model"], key)
        assert v["combined_l_per_100km_min"] is not None or v["co2_g_per_km_min"] is not None, v["model"]


def test_duster_entries_have_co2_only(vehicles: list[dict]) -> None:
    duster = [v for v in vehicles if v["model"] == "Duster"]
    assert len(duster) == 4
    assert all(v["combined_l_per_100km_min"] is None for v in duster)
