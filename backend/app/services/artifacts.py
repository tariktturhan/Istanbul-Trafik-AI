"""Locating Phase-2 benchmark outputs and loading the serving model."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Final

from app.core.config import Settings
from app.models.ensemble import ENSEMBLE_NAME, WeightedEnsembleModel
from app.models.tabular_models import SKLEARN_AVAILABLE, RandomForestTrafficModel, XGBoostTrafficModel

logger = logging.getLogger(__name__)

ENSEMBLE_DISPLAY_NAME: Final[str] = "Ensemble"
TRAFFIC_ONLY_VARIANT: Final[str] = "no_weather"
TRAFFIC_ONLY_SUFFIX: Final[str] = " (Traffic-Only)"

TreeModel = RandomForestTrafficModel | XGBoostTrafficModel
TREE_MODEL_CLASSES: Final[dict[str, type[TreeModel]]] = {
    "xgboost": XGBoostTrafficModel,
    **({"random_forest": RandomForestTrafficModel} if SKLEARN_AVAILABLE else {}),
}
DISPLAY_NAMES: Final[dict[str, str]] = {
    "persistence": "Persistence",
    "random_forest": "RF",
    "xgboost": "XGBoost",
    "lstm": "LSTM",
}


class ModelNotAvailableError(RuntimeError):
    """No usable trained model could be found or loaded."""


class BenchmarkReportNotFoundError(FileNotFoundError):
    """No benchmark ``report.json`` is available."""


def find_benchmark_report(settings: Settings) -> Path | None:
    """Explicit ``benchmark_report_path`` or the newest ``report.json`` under ``benchmark_dir``."""
    if settings.benchmark_report_path is not None:
        path = Path(settings.benchmark_report_path)
        return path if path.is_file() else None
    root = settings.benchmark_dir
    if not root.is_dir():
        return None
    candidates = [p for p in (root / "report.json", *root.glob("*/report.json")) if p.is_file()]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def read_report(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return payload


def load_serving_model(settings: Settings) -> tuple[TreeModel, str]:
    """Load the benchmark's best tree model (validation-selected); fall back to ``xgboost_model_path``.

    Returns:
        ``(model, display_name)``.

    Raises:
        ModelNotAvailableError: If no artifact can be loaded.
    """
    report_path = find_benchmark_report(settings)
    if report_path is not None:
        report = read_report(report_path)
        best = report.get("best_tree_model") or {}
        name, variant = best.get("model"), best.get("variant")
        model_cls = TREE_MODEL_CLASSES.get(str(name))
        if model_cls is None and str(name) == "random_forest" and not SKLEARN_AVAILABLE:
            logger.warning("Benchmark best model is RF but scikit-learn is unavailable; trying XGBoost/handover")
        elif model_cls is not None and variant:
            candidates: list[Path] = []
            recorded = (report.get("artifacts") or {}).get(f"{variant}/{name}")
            if recorded:
                candidates.append(Path(recorded))
            candidates.append(report_path.parent / str(variant) / f"{name}{model_cls.artifact_suffix}")
            for candidate in candidates:
                if candidate.is_file():
                    try:
                        logger.info("Serving model %s (%s) from %s", name, variant, candidate)
                        return model_cls.load(candidate), DISPLAY_NAMES[str(name)]
                    except ImportError as exc:
                        logger.warning("Could not load %s (%s): %s", name, candidate, exc)
                        break

    if settings.xgboost_model_path.is_file():
        logger.info("Serving fallback XGBoost model from %s", settings.xgboost_model_path)
        return XGBoostTrafficModel.load(settings.xgboost_model_path), DISPLAY_NAMES["xgboost"]

    raise ModelNotAvailableError(
        "no trained tree model found; run the Phase-2 benchmark or set TRAFIK_BENCHMARK_REPORT_PATH"
        + ("" if SKLEARN_AVAILABLE else " (scikit-learn unavailable — handover/XGBoost only)")
    )


def load_traffic_only_model(settings: Settings) -> tuple[TreeModel, str] | None:
    """Best tree model of the benchmark's ``no_weather`` variant (Experiment A), by validation RMSE.

    Used when no live weather is available. Returns ``None`` (logged) if the
    report has no such variant or the artifact cannot be loaded.
    """
    report_path = find_benchmark_report(settings)
    if report_path is None:
        return None
    report = read_report(report_path)
    if str((report.get("best_tree_model") or {}).get("variant")) == TRAFFIC_ONLY_VARIANT:
        return None  # the serving model already is traffic-only
    candidates = [
        m for m in report.get("metrics") or []
        if m.get("variant") == TRAFFIC_ONLY_VARIANT and m.get("split") == "validation"
        and m.get("slice") == "overall" and m.get("model") in TREE_MODEL_CLASSES and m.get("rmse") is not None
    ]
    if not candidates:
        return None
    name = str(min(candidates, key=lambda m: float(m["rmse"]))["model"])
    model_cls = TREE_MODEL_CLASSES[name]
    paths = [
        Path(p) for p in ((report.get("artifacts") or {}).get(f"{TRAFFIC_ONLY_VARIANT}/{name}"),) if p
    ] + [report_path.parent / TRAFFIC_ONLY_VARIANT / f"{name}{model_cls.artifact_suffix}"]
    for path in paths:
        if not path.is_file():
            continue
        try:
            model = model_cls.load(path)
        except Exception:  # noqa: BLE001 - the weather model keeps serving
            logger.exception("Failed to load traffic-only model from %s", path)
            return None
        logger.info("Traffic-only fallback %s loaded from %s", name, path)
        return model, f"{DISPLAY_NAMES[name]}{TRAFFIC_ONLY_SUFFIX}"
    return None


def load_serving_ensemble(settings: Settings, *, variant: str | None = None) -> WeightedEnsembleModel | None:
    """Load the benchmark's weighted ensemble for a variant (``None`` if unavailable).

    The variant defaults to that of ``best_tree_model`` (falling back to
    ``full``) so the ensemble consumes the same feature set as the standalone
    serving model. Load errors are logged, never raised: the standalone model
    keeps serving.
    """
    report_path = find_benchmark_report(settings)
    if report_path is None:
        return None
    report = read_report(report_path)
    variant = variant or str((report.get("best_tree_model") or {}).get("variant") or "full")
    candidates: list[Path] = []
    recorded = (report.get("artifacts") or {}).get(f"{variant}/{ENSEMBLE_NAME}")
    if recorded:
        candidates.append(Path(recorded))
    candidates.append(report_path.parent / variant / f"{ENSEMBLE_NAME}{WeightedEnsembleModel.artifact_suffix}")

    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            ensemble = WeightedEnsembleModel.load(candidate)
        except Exception:  # noqa: BLE001 - a broken ensemble must not take down standalone serving
            logger.exception("Failed to load ensemble from %s", candidate)
            return None
        logger.info("Ensemble (%s) loaded from %s: %s", variant, candidate, ensemble.weights)
        return ensemble
    logger.info("No ensemble artifact for variant '%s' next to %s", variant, report_path)
    return None
