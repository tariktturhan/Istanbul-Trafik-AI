"""Frozen handover model ``xgb_v003_traffic_only`` (Experiment A: traffic-only baseline).

The registry directory (``models/xgb_v003_traffic_only``) is used exactly as
delivered: ``manifest.json`` (SHA-256 of every artifact), ``feature_contract.json``
(41 float32 features), ``cell_encoding.parquet`` (train-only per-geohash
statistics) and one booster per horizon (``xgb_h1/h3/h6.json``). Feature
construction and integrity checks are delegated to the vendored, unmodified
:mod:`traffic_inference` package so predictions stay bit-identical to the
handover reference fixture.

Differences from :class:`~app.pipeline.feature_engineering.TrafficFeaturePipeline`
(why the two feature sets are not interchangeable):

* calendar features describe the reference hour ``t`` (ours: the target hour);
* one direct model per horizon (ours: a t+1 model applied recursively);
* NaN is passed to XGBoost for missing history (ours: causal imputation);
* no weather inputs at all, so it needs no weather to serve.

Time semantics (contract, *unverified* upstream): ``DATE_TIME = t`` covers
``[t, t+1h)`` in naive Europe/Istanbul time; the forecast is issued at
``t + 1h`` and the target interval is ``[t+h, t+h+1h)``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from app.models.diurnal import blend_recent_lags
from app.services.table_io import read_table

logger = logging.getLogger(__name__)

HANDOVER_MODEL_VERSION: Final[str] = "xgb_v003_traffic_only"
HANDOVER_DISPLAY_NAME: Final[str] = "XGBoost v003 (Traffic-Only)"
CONTRACT_FILENAME: Final[str] = "feature_contract.json"
MANIFEST_FILENAME: Final[str] = "manifest.json"
CELL_ENCODING_FILENAME: Final[str] = "cell_encoding.parquet"
CELL_ENCODING_CSV_FILENAME: Final[str] = "cell_encoding.csv"
CELL_KEY: Final[str] = "geohash"
CONTRACT_DTYPE: Final[str] = "float32"
# Token-boundary match: ``rain`` must not fire on ``cell_train_*``.
_WEATHER_NAME_RE: Final = re.compile(
    r"(?:^|_)(?:weather|precip(?:itation)?|rain|temperature|wind|humidity)(?:_|$|ing|code)"
)
HISTORY_COLUMNS: Final[tuple[str, ...]] = ("geohash", "DATE_TIME", "AVERAGE_SPEED", "NUMBER_OF_VEHICLES")

_SPEED_LAG_RE: Final = re.compile(r"^speed_lag_(\d+)h$")
_VEHICLE_LAG_RE: Final = re.compile(r"^vehicles_lag_(\d+)h$")
_ROLL_RE: Final = re.compile(r"^speed_roll_mean_(\d+)h$")


class FeatureContractError(ValueError):
    """The handover registry violates its own feature contract."""


class HandoverPredictionError(RuntimeError):
    """The frozen model refused to predict (unknown/ineligible cell, missing reference hour, …)."""

    def __init__(self, status: str, message: str) -> None:
        super().__init__(f"{status}: {message}")
        self.status = status


# ---------------------------------------------------------------------- #
# Feature contract
# ---------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class FeatureContract:
    """Parsed ``feature_contract.json``.

    Attributes:
        features: Feature names in model input order (``features[].index``).
        groups: Contract group per feature (e.g. ``"geçmiş hız"``).
        speed_lags_h / vehicle_lags_h: Exact-hour lags ``t - k``.
        rolling_windows_h: Windows ``[t-w+1, t]`` of the speed statistics.
        target_aligned_lags: Seasonal lags anchored at the target hour (``t+h-24``, ``t+h-168``).
        cell_features: Columns taken from ``cell_encoding.parquet`` (keyed by geohash).
        time_semantics: Verbatim contract block (timestamps are naive Europe/Istanbul).
    """

    model: str
    status: str
    features: tuple[str, ...]
    groups: Mapping[str, str]
    speed_lags_h: tuple[int, ...]
    vehicle_lags_h: tuple[int, ...]
    rolling_windows_h: tuple[int, ...]
    target_aligned_lags: tuple[str, ...]
    cell_features: tuple[str, ...]
    time_semantics: Mapping[str, str]
    preprocessing: tuple[str, ...] = field(default_factory=tuple)

    @property
    def n_features(self) -> int:
        return len(self.features)

    @property
    def weather_features(self) -> tuple[str, ...]:
        return tuple(f for f in self.features if _WEATHER_NAME_RE.search(f.lower()))

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "status": self.status,
            "n_features": self.n_features,
            "features": list(self.features),
            "speed_lags_h": list(self.speed_lags_h),
            "vehicle_lags_h": list(self.vehicle_lags_h),
            "rolling_windows_h": list(self.rolling_windows_h),
            "target_aligned_lags": list(self.target_aligned_lags),
            "cell_features": list(self.cell_features),
            "weather_features": list(self.weather_features),
            "time_semantics": dict(self.time_semantics),
        }


def load_feature_contract(registry_dir: str | Path) -> FeatureContract:
    """Parse and validate ``feature_contract.json`` of a handover registry.

    Checks: contiguous unique indices matching ``n_features``, float32 dtype,
    no weather inputs (traffic-only contract), and lag terms that can be
    recovered from the feature names.

    Raises:
        FeatureContractError: On any contract violation or a missing file.
    """
    path = Path(registry_dir) / CONTRACT_FILENAME
    if not path.is_file():
        raise FeatureContractError(f"{path} not found")
    raw = json.loads(path.read_text(encoding="utf-8-sig"))

    entries = sorted(raw.get("features") or [], key=lambda f: int(f["index"]))
    indices = [int(f["index"]) for f in entries]
    if indices != list(range(len(entries))):
        raise FeatureContractError(f"feature indices must be 0..{len(entries) - 1} without gaps: {indices}")
    if int(raw.get("n_features", -1)) != len(entries):
        raise FeatureContractError(f"n_features={raw.get('n_features')} but {len(entries)} features listed")
    names = tuple(str(f["name"]) for f in entries)
    if len(set(names)) != len(names):
        raise FeatureContractError("duplicate feature names in contract")
    wrong_dtype = [f["name"] for f in entries if f.get("dtype") != CONTRACT_DTYPE]
    if wrong_dtype:
        raise FeatureContractError(f"features not declared {CONTRACT_DTYPE}: {wrong_dtype}")

    def lags(pattern: re.Pattern[str]) -> tuple[int, ...]:
        return tuple(sorted(int(m.group(1)) for n in names if (m := pattern.match(n))))

    contract = FeatureContract(
        model=str(raw.get("model", "")),
        status=str(raw.get("status", "")),
        features=names,
        groups={str(f["name"]): str(f.get("group", "")) for f in entries},
        speed_lags_h=lags(_SPEED_LAG_RE),
        vehicle_lags_h=lags(_VEHICLE_LAG_RE),
        rolling_windows_h=lags(_ROLL_RE),
        target_aligned_lags=tuple(n for n in names if n.startswith("speed_target_")),
        cell_features=tuple(n for n in names if n.startswith("cell_")),
        time_semantics=dict(raw.get("time_semantics") or {}),
        preprocessing=tuple(raw.get("preprocessing") or ()),
    )
    if contract.weather_features:
        raise FeatureContractError(f"traffic-only contract lists weather inputs {contract.weather_features}")
    if not contract.speed_lags_h or not contract.cell_features:
        raise FeatureContractError("contract has no speed lags or no cell-encoding features")
    return contract


def verify_registry(registry_dir: str | Path, contract: FeatureContract | None = None) -> dict[str, Any]:
    """Cheap integrity check (contract + cell encoding, not the ~150 MB boosters).

    Returns a summary with the number of encoded cells. Booster hashes are
    verified by :class:`traffic_inference.TrafficPredictor` when it loads.
    """
    from traffic_inference.predictor import CONFIG, MODEL_VERSION, _sha

    root = Path(registry_dir)
    contract = contract or load_feature_contract(root)
    manifest = json.loads((root / MANIFEST_FILENAME).read_text(encoding="utf-8-sig"))
    if manifest.get("model_version") != MODEL_VERSION or contract.model != MODEL_VERSION:
        raise FeatureContractError(f"unexpected model version {manifest.get('model_version')}/{contract.model}")
    if _sha(root / CONTRACT_FILENAME) != manifest["feature_contract_sha256"]:
        raise FeatureContractError("feature_contract.json SHA-256 does not match manifest")
    if _sha(root / CELL_ENCODING_FILENAME) != manifest["cell_encoding"]["sha256"]:
        raise FeatureContractError("cell_encoding.parquet SHA-256 does not match manifest")

    for label, expected, got in (
        ("speed_lags_h", CONFIG["speed_lags_h"], contract.speed_lags_h),
        ("vehicle_lags_h", CONFIG["vehicle_lags_h"], contract.vehicle_lags_h),
        ("rolling_windows_h", CONFIG["rolling_windows_h"], contract.rolling_windows_h),
    ):
        if tuple(sorted(expected)) != tuple(got):
            raise FeatureContractError(f"{label}: contract {got} != inference config {tuple(expected)}")

    # Prefer sibling CSV when App Control blocks pyarrow; parquet bytes still SHA-checked above.
    encoding = read_table(root / CELL_ENCODING_FILENAME)
    missing = [c for c in (CELL_KEY, *contract.cell_features) if c not in encoding.columns]
    if missing:
        raise FeatureContractError(f"cell_encoding is missing columns {missing}")
    if encoding[CELL_KEY].duplicated().any():
        raise FeatureContractError("cell_encoding has duplicate geohash keys")
    n_cells = int(manifest["cell_encoding"].get("n_cells", len(encoding)))
    if n_cells != len(encoding):
        raise FeatureContractError(f"manifest lists {n_cells} cells, encoding has {len(encoding)}")
    return {
        "model_version": MODEL_VERSION,
        "n_features": contract.n_features,
        "n_cells": len(encoding),
        "horizons_h": list(CONFIG["horizons_h"]),
        "history_hours_required": int(CONFIG["history_hours_required"]),
    }


# ---------------------------------------------------------------------- #
# Serving wrapper
# ---------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class HandoverContribution:
    """Native TreeSHAP for one prediction (``base_value + Σ contributions = prediction``)."""

    feature_names: tuple[str, ...]
    contributions: np.ndarray
    base_value: float
    prediction: float


class HandoverTrafficOnlyModel:
    """Serving adapter for ``xgb_v003_traffic_only``.

    The contract, manifest hashes and cell encoding are validated eagerly
    (cheap); the boosters (~150 MB JSON, slow to parse) are loaded lazily on
    first use or via :meth:`warm_up`.

    Args:
        registry_dir: Handover registry directory.
        holiday_policy: ``"warn"`` (default of the handover config) or ``"error"``.
    """

    display_name: Final[str] = HANDOVER_DISPLAY_NAME

    def __init__(self, registry_dir: str | Path, *, holiday_policy: str | None = None) -> None:
        from traffic_inference.predictor import CONFIG

        self.registry_dir = Path(registry_dir)
        self.contract = load_feature_contract(self.registry_dir)
        self.registry_info = verify_registry(self.registry_dir, self.contract)
        self.horizons: tuple[int, ...] = tuple(int(h) for h in CONFIG["horizons_h"])
        self.history_hours: int = int(CONFIG["history_hours_required"])
        encoding = read_table(
            self.registry_dir / CELL_ENCODING_FILENAME, columns=[CELL_KEY, "cell_train_speed_p85"]
        )
        ineligible = set(CONFIG["eligibility"]["ineligible_cells"])
        self._cells = frozenset(str(g) for g in encoding[CELL_KEY]) - ineligible
        self._free_flow: dict[str, float] = {
            str(cell): float(p85)
            for cell, p85 in zip(encoding[CELL_KEY], encoding["cell_train_speed_p85"])
            if math.isfinite(float(p85)) and float(p85) > 0
        }
        self.holiday_policy = holiday_policy
        self._predictor: Any = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._predictor is not None

    def supports(self, location_id: str) -> bool:
        """``True`` for eligible cells of the frozen 2,458-cell geohash inventory."""
        return location_id in self._cells

    def predict_many(
        self,
        frames: Mapping[str, pd.DataFrame],
        reference_time: pd.Timestamp,
        *,
        horizon: int = 1,
        lead_hours: float = 0,
    ) -> dict[str, float | None]:
        """One horizon for many cells. ``None`` when that cell is refused.

        Each frame is a history indexed like :meth:`predict` (``avg_speed`` and
        ``vehicle_count``, including the reference hour). ``lead_hours`` is how
        far the reference sits past the latest live observation; recent lags
        are blended toward the target-hour baseline accordingly (see
        :mod:`app.models.diurnal`).
        """
        from traffic_inference import DataFrameHistory

        if not frames:
            return {}
        origin = pd.Timestamp(reference_time)
        parts = [
            self._history_frame(cell, self._blend(cell, frame, origin, horizon, lead_hours), origin)
            for cell, frame in frames.items()
        ]
        combined = pd.concat(parts, ignore_index=True)
        records = self._get_predictor().predict(
            list(frames),
            reference_time=origin,
            horizons=[horizon],
            history=DataFrameHistory(combined),
        )
        out: dict[str, float | None] = {cell: None for cell in frames}
        for record in records:
            if int(record.get("horizon_h") or 0) != horizon:
                continue
            out[str(record["geohash"])] = _finite_speed(record.get("pred_speed_kmh"), record.get("status"))
        return out

    def warm_up(self) -> None:
        self._get_predictor()

    def predict(
        self,
        location_id: str,
        history: pd.DataFrame,
        reference_time: pd.Timestamp,
        horizons: Sequence[int] | None = None,
        *,
        diurnal_blend: bool = False,
    ) -> dict[int, dict[str, Any]]:
        """Direct multi-horizon forecast from the reference hour ``t``.

        With ``diurnal_blend`` each horizon ``h`` is scored on its own copy of
        the history whose recent lags are blended toward the hour ``t + h``
        (lead ``h``). Off by default: the plain call is the frozen reference.

        Args:
            location_id: Geohash (precision 6).
            history: Hourly rows indexed by naive local timestamp with
                ``avg_speed`` and ``vehicle_count``; must include ``t`` and
                should cover ``[t - 168h, t]`` (gaps become NaN features).
            reference_time: ``t``, the last fully observed hour.

        Returns:
            ``{horizon: prediction record}`` (see ``traffic_inference.Prediction``).

        Raises:
            HandoverPredictionError: If the model returns an ``error/...`` status.
        """
        from traffic_inference import DataFrameHistory

        t = pd.Timestamp(reference_time)
        wanted = list(horizons or self.horizons)
        batches = [(h,) for h in wanted] if diurnal_blend else [tuple(wanted)]
        records: list[dict[str, Any]] = []
        for batch in batches:
            frame = self._blend(location_id, history, t, batch[0], batch[0]) if diurnal_blend else history
            records.extend(
                self._get_predictor().predict(
                    [location_id],
                    reference_time=t,
                    horizons=list(batch),
                    history=DataFrameHistory(self._history_frame(location_id, frame, t)),
                )
            )
        out: dict[int, dict[str, Any]] = {}
        for record in records:
            if str(record["status"]).startswith("error"):
                raise HandoverPredictionError(record["status"], record.get("remediation") or "")
            out[int(record["horizon_h"])] = record
        return out

    def contributions(
        self,
        location_id: str,
        history: pd.DataFrame,
        reference_time: pd.Timestamp,
        *,
        horizon: int = 1,
        diurnal_blend: bool = False,
    ) -> HandoverContribution:
        """Native TreeSHAP (``pred_contribs``) of one horizon, as prescribed by the contract."""
        import xgboost as xgb

        predictor = self._get_predictor()
        t = pd.Timestamp(reference_time)
        self.predict(location_id, history, t, horizons=[horizon])  # status / cell validation
        if diurnal_blend:
            history = self._blend(location_id, history, t, horizon, horizon)
        frame = self._history_frame(location_id, history, t)
        grid = pd.date_range(t - pd.Timedelta(hours=self.history_hours), t, freq="h")
        rows = frame.set_index("DATE_TIME").reindex(grid)
        speed = rows["AVERAGE_SPEED"].astype("float32")
        vehicles = rows["NUMBER_OF_VEHICLES"].astype("float32")
        feats = predictor.features_for(speed, vehicles, t, location_id, horizon)
        x = np.array([[feats[n] for n in predictor.features]], dtype=np.float32)
        matrix = xgb.DMatrix(x, feature_names=predictor.features)
        booster = predictor.models[horizon]
        contribs = np.asarray(booster.predict(matrix, pred_contribs=True), dtype=np.float64)[0]
        prediction = float(booster.predict(matrix)[0])
        return HandoverContribution(
            feature_names=tuple(predictor.features),
            contributions=contribs[:-1],
            base_value=float(contribs[-1]),
            prediction=prediction,
        )

    # ------------------------------------------------------------------ #
    def _get_predictor(self) -> Any:
        with self._lock:
            if self._predictor is None:
                from traffic_inference import TrafficPredictor

                logger.info("Loading frozen %s boosters from %s", HANDOVER_MODEL_VERSION, self.registry_dir)
                self._predictor = TrafficPredictor(
                    registry_dir=self.registry_dir, holiday_policy=self.holiday_policy
                )
            return self._predictor

    def _blend(
        self, location_id: str, history: pd.DataFrame, t: pd.Timestamp, horizon: int, lead_hours: float
    ) -> pd.DataFrame:
        return blend_recent_lags(history, t, horizon, lead_hours, self._free_flow.get(location_id))

    def _history_frame(self, location_id: str, history: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
        start = t - pd.Timedelta(hours=self.history_hours)
        window = history.loc[(history.index >= start) & (history.index <= t)]
        frame = pd.DataFrame(
            {
                "geohash": location_id,
                "DATE_TIME": pd.DatetimeIndex(window.index),
                "AVERAGE_SPEED": window["avg_speed"].to_numpy(dtype=np.float64),
                "NUMBER_OF_VEHICLES": window["vehicle_count"].to_numpy(dtype=np.float64),
            }
        )
        return frame.dropna(subset=["AVERAGE_SPEED"])[list(HISTORY_COLUMNS)].reset_index(drop=True)


def _finite_speed(value: Any, status: Any) -> float | None:
    if str(status or "").startswith("error") or value is None:
        return None
    try:
        speed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(speed):
        return None
    return max(0.0, speed)


def load_handover_model(registry_dir: str | Path, *, holiday_policy: str | None = None) -> HandoverTrafficOnlyModel | None:
    """:class:`HandoverTrafficOnlyModel` or ``None`` if the registry is missing/invalid (logged)."""
    root = Path(registry_dir)
    if not (root / MANIFEST_FILENAME).is_file():
        logger.info("No handover registry at %s", root)
        return None
    try:
        model = HandoverTrafficOnlyModel(root, holiday_policy=holiday_policy)
    except Exception:  # noqa: BLE001 - a broken registry must not take down serving
        logger.exception("Handover registry %s could not be validated", root)
        return None
    logger.info("Handover %s registered (%s)", HANDOVER_MODEL_VERSION, model.registry_info)
    return model
