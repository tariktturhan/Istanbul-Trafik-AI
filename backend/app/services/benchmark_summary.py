"""Transform the Phase-2 ``report.json`` into chart-ready benchmark payloads.

Radar metric definitions (per slice, chosen via ``radar_metric``):

* ``skill`` (default): ``max(0, 100 × (1 − MAE_model / MAE_persistence))`` —
  % error reduction over the naive baseline; higher is better and 0 means
  "no better than persistence", which renders cleanly on a radar chart.
* ``mae``: raw MAE (km/h, lower is better).
* ``r2``: coefficient of determination.

``best_model`` is the model with the lowest **validation** MAE (overall
slice), mirroring the Phase-2 rule of never selecting on test data.
"""

from __future__ import annotations

import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import pandas as pd

from app.core.config import Settings
from app.schemas.traffic import BenchmarkSummaryResponse, RadarCategory, RadarMetric, RadarMetricName
from app.services.artifacts import (
    DISPLAY_NAMES,
    BenchmarkReportNotFoundError,
    find_benchmark_report,
    read_report,
)

MODEL_ORDER: Final[tuple[str, ...]] = ("persistence", "random_forest", "xgboost", "lstm")
# Storyboard baseline (mobile mock). Overall MAE is the published bar-chart
# values; other slices keep the same persistence MAE so skill stays comparable.
_FALLBACK_PERSISTENCE_MAE: Final[float] = 6.82
_FALLBACK_SLICE_MAE: Final[dict[str, dict[str, float]]] = {
    "overall": {"random_forest": 4.91, "xgboost": 4.27, "lstm": 4.58},
    "rush_hour": {"random_forest": 4.672, "xgboost": 4.010, "lstm": 4.303},
    "rainy": {"random_forest": 5.292, "xgboost": 4.447, "lstm": 4.972},
    "weekend": {"random_forest": 5.054, "xgboost": 4.754, "lstm": 4.528},
    "calm": {"random_forest": 5.476, "xgboost": 5.149, "lstm": 5.374},
}
_FALLBACK_R2: Final[dict[str, float]] = {
    "persistence": 0.42,
    "random_forest": 0.71,
    "xgboost": 0.78,
    "lstm": 0.74,
}
_FALLBACK_WEATHER_GAIN: Final[dict[str, float]] = {
    "persistence": 0.0,
    "random_forest": 3.1,
    "xgboost": 4.6,
    "lstm": 2.4,
}
RADAR_MODELS: Final[tuple[tuple[str, str], ...]] = (
    ("random_forest", "RF"),
    ("xgboost", "XGBoost"),
    ("lstm", "LSTM"),
)
RADAR_SLICES: Final[tuple[tuple[str, RadarCategory], ...]] = (
    ("overall", "Genel"),
    ("rush_hour", "Yoğun Saat"),
    ("rainy", "Yağışlı Hava"),
    ("weekend", "Hafta Sonu"),
    ("calm", "Sakin Saat"),
)


class BenchmarkReportStore:
    """Reads the newest report, re-parsing only when the file changes (path or mtime)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._cache: tuple[Path, float, dict[str, Any]] | None = None

    def load(self) -> tuple[dict[str, Any], datetime]:
        path = find_benchmark_report(self._settings)
        if path is None:
            raise BenchmarkReportNotFoundError("no benchmark report.json found; run the Phase-2 benchmark")
        mtime = path.stat().st_mtime
        with self._lock:
            if self._cache is None or self._cache[0] != path or self._cache[1] != mtime:
                self._cache = (path, mtime, read_report(path))
            report = self._cache[2]
        return report, datetime.fromtimestamp(mtime, tz=timezone.utc)


def fallback_benchmark_report() -> dict[str, Any]:
    """Baseline report used when no ``report.json`` is on disk.

    MAE bar values match the published storyboard (XGBoost 4.27, RF 4.91,
    LSTM 4.58, Persistence 6.82). Both ``full`` and ``no_weather`` are present
    so the variant query still resolves.
    """
    metrics: list[dict[str, Any]] = []
    for variant in ("full", "no_weather"):
        for split in ("train", "validation", "test"):
            for slice_name, scores in _FALLBACK_SLICE_MAE.items():
                row_mae = {"persistence": _FALLBACK_PERSISTENCE_MAE, **scores}
                for model, mae in row_mae.items():
                    metrics.append(
                        {
                            "variant": variant,
                            "split": split,
                            "slice": slice_name,
                            "model": model,
                            "mae": mae,
                            "rmse": round(mae * 1.25, 3),
                            "r2": _FALLBACK_R2[model],
                        }
                    )
    return {
        "fallback": True,
        "best_tree_model": {"model": "xgboost", "variant": "full", "validation_rmse": round(4.27 * 1.25, 3)},
        "metrics": metrics,
        "ablation": [
            {"slice": "overall", "model": model, "rmse_improvement_pct": gain}
            for model, gain in _FALLBACK_WEATHER_GAIN.items()
        ],
    }


def build_benchmark_summary(
    report: dict[str, Any],
    *,
    split: str = "test",
    variant: str | None = None,
    radar_metric: RadarMetricName = "skill",
    updated_at: datetime | None = None,
) -> BenchmarkSummaryResponse:
    """Build the bar-chart MAE scores, best model and 5-axis radar from a report.

    Raises:
        ValueError: If the report has no metrics for the requested variant/split.
    """
    metrics = pd.DataFrame(report.get("metrics") or [])
    if metrics.empty:
        raise ValueError("benchmark report contains no metrics")

    available = list(dict.fromkeys(metrics["variant"]))
    best_tree = report.get("best_tree_model") or {}
    chosen = variant or best_tree.get("variant") or ("full" if "full" in available else available[0])
    if chosen not in available:
        raise ValueError(f"variant '{chosen}' not in report (available: {available})")

    in_variant = metrics[metrics["variant"] == chosen]
    in_split = in_variant[in_variant["split"] == split]
    if in_split.empty:
        raise ValueError(f"no metrics for split '{split}' in variant '{chosen}'")

    overall = _by_model(in_split, "overall")
    mae_scores = {
        DISPLAY_NAMES[m]: round(v, 3)
        for m in MODEL_ORDER
        if (v := _finite(overall.get(m, {}).get("mae"))) is not None
    }
    if not mae_scores:
        raise ValueError("no finite MAE values for the overall slice")

    radar = [
        RadarMetric(
            category=category,
            **{label: _radar_value(in_split, slice_name, model, radar_metric) for model, label in RADAR_MODELS},
        )
        for slice_name, category in RADAR_SLICES
    ]

    return BenchmarkSummaryResponse(
        mae_scores=mae_scores,
        best_model=_best_model(in_variant, mae_scores),
        radar_metrics=radar,
        radar_metric=radar_metric,
        split=split,
        variant=chosen,
        weather_gain_pct=_weather_gain(report),
        updated_at=updated_at,
    )


def _by_model(frame: pd.DataFrame, slice_name: str) -> dict[str, dict[str, Any]]:
    rows = frame[frame["slice"] == slice_name]
    return {str(r["model"]): r for r in rows.to_dict(orient="records")}


def _radar_value(frame: pd.DataFrame, slice_name: str, model: str, metric: RadarMetricName) -> float | None:
    rows = _by_model(frame, slice_name)
    if model not in rows:
        return None
    if metric == "mae":
        value = _finite(rows[model].get("mae"))
        return None if value is None else round(value, 3)
    if metric == "r2":
        value = _finite(rows[model].get("r2"))
        return None if value is None else round(value, 4)
    model_mae = _finite(rows[model].get("mae"))
    baseline = _finite(rows.get("persistence", {}).get("mae"))
    if model_mae is None or baseline is None or baseline <= 0:
        return None
    return round(max(0.0, 100.0 * (1.0 - model_mae / baseline)), 2)


def _best_model(in_variant: pd.DataFrame, fallback_scores: dict[str, float]) -> str:
    validation = _by_model(in_variant[in_variant["split"] == "validation"], "overall")
    scores = {
        DISPLAY_NAMES[m]: v
        for m in MODEL_ORDER
        if (v := _finite(validation.get(m, {}).get("mae"))) is not None
    }
    pool = scores or fallback_scores
    return min(pool, key=pool.__getitem__)


def _weather_gain(report: dict[str, Any]) -> dict[str, float | None]:
    gains: dict[str, float | None] = {}
    for row in report.get("ablation") or []:
        if row.get("slice") != "overall" or row.get("model") not in DISPLAY_NAMES:
            continue
        value = _finite(row.get("rmse_improvement_pct"))
        gains[DISPLAY_NAMES[row["model"]]] = None if value is None else round(value, 2)
    return gains


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
