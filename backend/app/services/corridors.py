"""Corridor id → frozen ``xgb_v003`` geohash cells.

Mobile clients send corridor ids (``D100_KARTAL_D1``, ``TEM_MAHMUTBEY``). The
frozen model only accepts a precision-6 geohash, so this catalog resolves the
id before inference. A 6-character geohash is returned unchanged.

Canonical cells are the handover demo inventory (verified by the frozen
reference predictions and present in ``cell_encoding.parquet``):

* D-100 Kartal — ``D1 = sxk8zb``, ``D2 = sxkb8x``
* TEM Mahmutbey — ``T1 = sxk3xg``, ``T2 = sxk98e``

A JSON file overrides or extends the built-in map. Looked up, in order, from
``settings.corridor_map_path``, ``data/corridors.json`` and
``<handover registry>/corridors.json``. The registry file is only read; the
frozen model artifacts are never written. Keys are matched case-insensitively
after ``-`` is turned into ``_``.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

GEOHASH_RE: Final = re.compile(r"^[0-9b-hjkmnp-z]{6}$")
Kind = Literal["geohash", "corridor", "other"]

# Direction cells from the handover demo fixture (cells.*.D1/D2/T1/T2).
BUILTIN_CORRIDORS: Final[dict[str, tuple[str, ...]]] = {
    "D100_KARTAL": ("sxk8zb", "sxkb8x"),
    "D100_KARTAL_D1": ("sxk8zb",),
    "D100_KARTAL_D2": ("sxkb8x",),
    "d100-kartal-anadolu": ("sxk8zb",),
    "d100_kartal_anadolu": ("sxk8zb",),
    "TEM_MAHMUTBEY": ("sxk3xg", "sxk98e"),
    "TEM_MAHMUTBEY_T1": ("sxk3xg",),
    "TEM_MAHMUTBEY_T2": ("sxk98e",),
    "tem-mahmutbey-avrupa": ("sxk3xg",),
    "tem_mahmutbey_avrupa": ("sxk3xg",),
}


@dataclass(frozen=True, slots=True)
class LocationResolution:
    """How a request ``location_id`` maps onto v003 cells."""

    location_id: str
    kind: Kind
    cells: tuple[str, ...]
    label: str | None = None


def corridor_key(value: str) -> str:
    """``d100-kartal-d1`` and ``D100_KARTAL_D1`` share one key."""
    return re.sub(r"[\s\-]+", "_", value.strip()).upper()


def weighted_mean(values: Sequence[float], weights: Sequence[float] | None = None) -> float:
    """Mean of finite values; positive finite weights, otherwise equal weights.

    Raises:
        ValueError: If no value is finite.
    """
    vals = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(vals)
    if not finite.any():
        raise ValueError("no finite values to aggregate")
    if weights is None:
        return float(vals[finite].mean())
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != vals.shape:
        raise ValueError(f"weights shape {w.shape} != values shape {vals.shape}")
    usable = finite & np.isfinite(w) & (w > 0)
    if not usable.any():
        return float(vals[finite].mean())
    return float(np.dot(vals[usable], w[usable]) / w[usable].sum())


class CorridorCatalog:
    """Built-in corridor map plus optional JSON overrides."""

    def __init__(self, mapping: Mapping[str, Sequence[str]] | None = None) -> None:
        self._corridors: dict[str, tuple[str, ...]] = {
            corridor_key(k): _cells(v) for k, v in {**BUILTIN_CORRIDORS, **dict(mapping or {})}.items()
        }

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> CorridorCatalog:
        settings = settings or get_settings()
        candidates: list[Path] = []
        if settings.corridor_map_path is not None:
            candidates.append(Path(settings.corridor_map_path))
        candidates.append(settings.data_dir / "corridors.json")
        candidates.append(settings.handover_model_dir / "corridors.json")
        mapping: dict[str, Sequence[str]] = {}
        for path in candidates:
            mapping.update(_read_map(path))
        return cls(mapping)

    def __len__(self) -> int:
        return len(self._corridors)

    def resolve(self, location_id: str) -> LocationResolution:
        """Geohash passthrough, known corridor, or an unresolved id."""
        raw = location_id.strip()
        lowered = raw.lower()
        if GEOHASH_RE.fullmatch(lowered):
            return LocationResolution(location_id=raw, kind="geohash", cells=(lowered,))
        cells = self._corridors.get(corridor_key(raw))
        if cells:
            return LocationResolution(location_id=raw, kind="corridor", cells=cells, label=corridor_key(raw))
        return LocationResolution(location_id=raw, kind="other", cells=())


def _cells(value: Sequence[str]) -> tuple[str, ...]:
    cells = tuple(dict.fromkeys(str(c).strip().lower() for c in value if str(c).strip()))
    bad = [c for c in cells if not GEOHASH_RE.fullmatch(c)]
    if bad:
        raise ValueError(f"corridor cells must be 6-character geohashes, got {bad}")
    if not cells:
        raise ValueError("a corridor needs at least one geohash")
    return cells


def _read_map(path: Path) -> dict[str, list[str]]:
    """``{"corridors": {id: [geohash, ...] | {"geohashes": [...]}}}`` or a bare object of the same shape."""
    if not path.is_file():
        return {}
    payload: Any = json.loads(path.read_text(encoding="utf-8-sig"))
    block = payload.get("corridors", payload) if isinstance(payload, dict) else None
    if not isinstance(block, dict):
        raise ValueError(f"{path} must be an object of corridor id → geohashes")
    mapping: dict[str, list[str]] = {}
    for key, spec in block.items():
        cells = spec.get("geohashes") if isinstance(spec, dict) else spec
        if not isinstance(cells, list):
            raise ValueError(f"{path}: corridor '{key}' must list geohashes")
        mapping[str(key)] = [str(c) for c in cells]
    logger.info("Loaded %d corridor mappings from %s", len(mapping), path)
    return mapping
