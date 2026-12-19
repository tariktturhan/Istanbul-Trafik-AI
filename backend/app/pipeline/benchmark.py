"""End-to-end benchmarking: train, evaluate, slice, ablate, explain, serialise.

Experiments
-----------
* **A — Traffic-Only** (variant ``no_weather``): traffic + calendar features,
  the in-house counterpart of the frozen ``xgb_v003_traffic_only`` baseline.
* **B — Traffic + Weather** (variant ``full``): A plus Open-Meteo weather
  (temperature, precipitation, rain, weather code, wind, ``weather_is_raining``,
  ``weather_rain_x_peak``). With ``*_lead_*`` columns the target-hour weather
  is realized archive data, i.e. an oracle upper bound for forecast weather.

``BenchmarkConfig.experiments`` selects ``("A", "B")`` (default), ``("A",)`` or
``("B",)``. Every model (persistence, RF, XGBoost, LSTM and the weighted
ensemble) is reported with MAE, MSE, RMSE, R² (and MAPE) per experiment under
``report.json["experiments"]``.

Protocol
--------
1. Feature matrices come from :class:`TrafficFeaturePipeline` (Phase 1); the
   full and no-weather variants share identical rows.
2. Chronological masks (70/15/15 with purge gap) are computed once from the
   timestamps and applied to every variant, so all models see the same rows.
3. Each model is fit on train, monitored/early-stopped on validation, and
   predicted on every split. Sequence models receive all rows strictly
   before a split as look-back context.
4. Metrics are computed on the **intersection** of rows every model could
   predict (across all variants), making the comparison like-for-like.
5. Best tree model is selected on **validation** RMSE (never on test).
6. A weighted ensemble of RF/XGBoost/LSTM is blended per variant with
   inverse-MAE weights ``w_m = (1/MAE_m) / Σ_k (1/MAE_k)``. MAEs come from
   ``BenchmarkConfig.ensemble_weight_split`` (validation by default, so the
   test score of the blend stays an unbiased estimate) and the blend is
   evaluated on the same rows/slices as every other model.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from app.core.config import Settings, get_settings
from app.models.base import BaseTrafficModel, compute_regression_metrics
from app.models.ensemble import (
    BLEND_FORMULA,
    ENSEMBLE_MEMBERS,
    ENSEMBLE_NAME,
    WEIGHT_FORMULA,
    WeightedEnsembleModel,
    blend_predictions,
)
from app.models.explainer import TrafficXAIExplainer
from app.models.lstm_model import LSTMConfig, LSTMTrafficModel
from app.models.persistence import PersistenceBaselineModel
from app.models.tabular_models import RandomForestTrafficModel, XGBoostTrafficModel
from app.pipeline.feature_engineering import (
    LOCATION_COL,
    TIMESTAMP_COL,
    AblationMatrices,
    FeatureMatrix,
)
from app.pipeline.splitters import SplitBoundaries, SplitMasks, chronological_split_masks

logger = logging.getLogger(__name__)

MODEL_NAMES: Final[tuple[str, ...]] = ("persistence", "random_forest", "xgboost", "lstm")
TREE_MODELS: Final[tuple[str, ...]] = ("random_forest", "xgboost")
SPLITS: Final[tuple[str, ...]] = ("train", "validation", "test")
FULL: Final[str] = "full"
NO_WEATHER: Final[str] = "no_weather"
EXPLANATION_SAMPLE_ROWS: Final[int] = 500
METRIC_COLUMNS: Final[tuple[str, ...]] = ("n", "mae", "mse", "rmse", "r2", "mape")
EXPERIMENTS: Final[Mapping[str, Mapping[str, str]]] = {
    "A": {"id": "traffic_only", "variant": NO_WEATHER, "label": "Experiment A: Traffic-Only"},
    "B": {"id": "traffic_weather", "variant": FULL, "label": "Experiment B: Traffic + Weather"},
}
_EXPERIMENT_KEYS: Final[Mapping[str, str]] = {
    **{k: k for k in EXPERIMENTS},
    **{v["id"]: k for k, v in EXPERIMENTS.items()},
    **{v["variant"]: k for k, v in EXPERIMENTS.items()},
}


def resolve_experiments(names: Sequence[str]) -> tuple[str, ...]:
    """Normalise ``"A"``/``"traffic_only"``/``"no_weather"`` (and B equivalents) to ``("A", "B")`` keys."""
    keys: list[str] = []
    for name in names:
        key = _EXPERIMENT_KEYS.get(str(name)) or _EXPERIMENT_KEYS.get(str(name).upper())
        if key is None:
            raise ValueError(f"unknown experiment '{name}'; choose from {sorted(_EXPERIMENT_KEYS)}")
        if key not in keys:
            keys.append(key)
    if not keys:
        raise ValueError("at least one experiment is required")
    return tuple(sorted(keys))

BoolArray = npt.NDArray[np.bool_]
ModelFactory = Callable[[], BaseTrafficModel]


def attach_meta(matrix: FeatureMatrix) -> pd.DataFrame:
    """Feature frame plus ``location_id`` / ``timestamp`` columns (needed by sequence models)."""
    frame = matrix.X.copy()
    frame[LOCATION_COL] = matrix.location_ids.astype(str).to_numpy()
    frame[TIMESTAMP_COL] = pd.to_datetime(matrix.timestamps).to_numpy()
    return frame


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Benchmark settings.

    Attributes:
        output_dir: Artifact directory; defaults to
            ``settings.benchmark_dir / run_<timestamp>``.
        models: Subset/order of :data:`MODEL_NAMES` to run.
        experiments: Experiments to run (``"A"`` traffic-only, ``"B"`` traffic +
            weather). ``None`` keeps the legacy behaviour: both if
            ``run_ablation`` else B only.
        run_ablation: Also train every model on the no-weather matrix (used
            only when ``experiments`` is ``None``).
        save_artifacts: Write models, tables and report to ``output_dir``.
        rain_threshold_mm: Rainy-hour threshold; defaults to settings.
        random_forest_params / xgboost_params: Estimator overrides.
        xgboost_early_stopping_rounds: Early-stopping patience.
        lstm_config: LSTM hyper-parameters.
        ensemble: Blend the trained RF/XGBoost/LSTM models (needs >= 2 of them).
        ensemble_weight_split: Split whose overall MAE drives the inverse-MAE
            weights. Using ``"test"`` makes the blend's test metrics optimistic.
    """

    output_dir: Path | None = None
    models: tuple[str, ...] = MODEL_NAMES
    experiments: tuple[str, ...] | None = None
    run_ablation: bool = True
    save_artifacts: bool = True
    rain_threshold_mm: float | None = None
    random_forest_params: Mapping[str, Any] = field(default_factory=dict)
    xgboost_params: Mapping[str, Any] = field(default_factory=dict)
    xgboost_early_stopping_rounds: int = 100
    lstm_config: LSTMConfig = field(default_factory=LSTMConfig)
    ensemble: bool = True
    ensemble_weight_split: str = "validation"

    def __post_init__(self) -> None:
        unknown = set(self.models) - set(MODEL_NAMES)
        if unknown:
            raise ValueError(f"unknown models {sorted(unknown)}; choose from {MODEL_NAMES}")
        if not self.models:
            raise ValueError("at least one model is required")
        if self.ensemble_weight_split not in SPLITS:
            raise ValueError(f"ensemble_weight_split must be one of {SPLITS}")
        if self.experiments is not None:
            resolve_experiments(self.experiments)

    @property
    def selected_experiments(self) -> tuple[str, ...]:
        if self.experiments is not None:
            return resolve_experiments(self.experiments)
        return ("A", "B") if self.run_ablation else ("B",)

    @property
    def ensemble_members(self) -> tuple[str, ...]:
        """Configured models that take part in the blend (empty if fewer than two)."""
        members = tuple(m for m in ENSEMBLE_MEMBERS if m in self.models)
        return members if self.ensemble and len(members) >= 2 else ()


@dataclass(slots=True)
class BenchmarkReport:
    """Structured benchmark output.

    Attributes:
        metrics: Long table ``variant, model, split, slice, n, mae, mse, rmse, r2, coverage``.
        latency: ``variant, model, train_seconds, inference_seconds, inference_ms_per_row, ...``.
        ablation: Test-split full vs. no-weather comparison per model and slice.
        boundaries: Chronological split boundaries.
        best_tree_model: ``{"variant", "model", "validation_rmse"}`` or ``None``.
        models: Fitted models keyed by ``(variant, model_name)``.
        ensembles: Blended model per variant.
        ensemble: Blend metadata (formula, weight split, weights and member MAEs per variant).
        experiments: Per experiment (A/B): feature set and overall validation/test
            MAE, MSE, RMSE, R², MAPE of every model incl. the ensemble.
        explanation_sample: SHAP payload for the last test row of the best tree model.
        global_importance: Mean |SHAP| per UI factor on (a sample of) the test split.
        output_dir: Where artifacts were written (``None`` if not saved).
    """

    metrics: pd.DataFrame
    latency: pd.DataFrame
    ablation: pd.DataFrame
    boundaries: SplitBoundaries
    best_tree_model: dict[str, Any] | None
    models: dict[tuple[str, str], BaseTrafficModel]
    ensembles: dict[str, WeightedEnsembleModel] = field(default_factory=dict)
    ensemble: dict[str, Any] | None = None
    experiments: list[dict[str, Any]] = field(default_factory=list)
    explanation_sample: dict[str, Any] | None = None
    global_importance: list[dict[str, float | str]] | None = None
    output_dir: Path | None = None

    def comparison_table(
        self, *, split: str = "test", slice_name: str = "overall", metric: str = "rmse"
    ) -> pd.DataFrame:
        """Pivot ``model × variant`` for one split/slice/metric."""
        subset = self.metrics[(self.metrics["split"] == split) & (self.metrics["slice"] == slice_name)]
        return subset.pivot_table(index="model", columns="variant", values=metric, aggfunc="first")

    def model_entries(self) -> list[dict[str, Any]]:
        """One entry per ``(variant, model)`` with overall validation/test metrics."""
        overall = self.metrics[self.metrics["slice"] == "overall"]
        entries: list[dict[str, Any]] = []
        for (variant, model), rows in overall.groupby(["variant", "model"], sort=False):
            by_split = {
                str(r["split"]): {c: r[c] for c in METRIC_COLUMNS}
                for r in _records(rows[["split", *METRIC_COLUMNS]])
            }
            kind = "ensemble" if model == ENSEMBLE_NAME else "baseline" if model == "persistence" else "standalone"
            entry: dict[str, Any] = {
                "variant": variant,
                "experiment": EXPERIMENTS[_EXPERIMENT_KEYS[variant]]["id"] if variant in _EXPERIMENT_KEYS else None,
                "model": model,
                "type": kind,
                "validation": by_split.get("validation"),
                "test": by_split.get("test"),
            }
            if model == ENSEMBLE_NAME and variant in self.ensembles:
                entry["weights"] = self.ensembles[variant].weights
            entries.append(entry)
        return entries

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation (NaN → ``null``)."""
        return {
            "boundaries": self.boundaries.as_dict(),
            "best_tree_model": self.best_tree_model,
            "models": self.model_entries(),
            "experiments": self.experiments,
            "ensemble": self.ensemble,
            "metrics": _records(self.metrics),
            "latency": _records(self.latency),
            "ablation": _records(self.ablation),
            "explanation_sample": self.explanation_sample,
            "global_importance": self.global_importance,
            "output_dir": None if self.output_dir is None else str(self.output_dir),
        }


class BenchmarkHarness:
    """Trains and compares persistence, Random Forest, XGBoost and LSTM forecasters.

    Args:
        matrices: :class:`AblationMatrices` (full + no-weather) or a single
            :class:`FeatureMatrix` (ablation is then skipped).
        split_masks: Pre-computed chronological masks aligned with the matrix
            rows; computed from timestamps with settings defaults if omitted.
        config: :class:`BenchmarkConfig`.
        model_factories: Optional overrides ``name -> zero-arg factory``.
        settings: Application settings.
    """

    def __init__(
        self,
        matrices: AblationMatrices | FeatureMatrix,
        *,
        split_masks: SplitMasks | None = None,
        config: BenchmarkConfig | None = None,
        model_factories: Mapping[str, ModelFactory] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.config = config or BenchmarkConfig(lstm_config=LSTMConfig(seed=self.settings.random_seed))

        if isinstance(matrices, AblationMatrices):
            by_variant = {FULL: matrices.full, NO_WEATHER: matrices.no_weather}
            selected = {EXPERIMENTS[k]["variant"] for k in self.config.selected_experiments}
            self.variants: dict[str, FeatureMatrix] = {v: m for v, m in by_variant.items() if v in selected}
        else:
            self.variants = {matrices.name: matrices}

        primary = next(iter(self.variants.values()))
        for name, matrix in self.variants.items():
            if not matrix.X.index.equals(primary.X.index):
                raise ValueError(f"variant '{name}' rows are not aligned with '{primary.name}'")

        self.primary = primary
        self.split_masks = split_masks or chronological_split_masks(primary.timestamps)
        for split in SPLITS:
            if len(self._mask(split)) != len(primary.X):
                raise ValueError(f"{split} mask length does not match the feature matrix")

        self._factories: dict[str, ModelFactory] = {**self._default_factories(), **(model_factories or {})}
        self.rain_threshold_mm = (
            self.settings.rain_threshold_mm
            if self.config.rain_threshold_mm is None
            else self.config.rain_threshold_mm
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def run(self) -> BenchmarkReport:
        """Execute the full benchmark and return a :class:`BenchmarkReport`."""
        predictions: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        fitted: dict[tuple[str, str], BaseTrafficModel] = {}
        latency_rows: list[dict[str, Any]] = []

        for variant, matrix in self.variants.items():
            frame = attach_meta(matrix)
            parts = {s: (frame.loc[self._mask(s)], matrix.y.loc[self._mask(s)]) for s in SPLITS}
            histories = {
                s: frame.loc[frame[TIMESTAMP_COL] < parts[s][0][TIMESTAMP_COL].min()] for s in SPLITS
            }
            predictions[variant] = {}

            for name in self.config.models:
                model = self._factories[name]()
                logger.info("Training %s on '%s' features (%d columns)", name, variant, matrix.X.shape[1])
                started = time.perf_counter()
                model.fit(parts["train"][0], parts["train"][1], parts["validation"][0], parts["validation"][1])
                train_seconds = time.perf_counter() - started

                by_split: dict[str, np.ndarray] = {}
                inference_seconds = 0.0
                for split in SPLITS:
                    started = time.perf_counter()
                    by_split[split] = model.predict(parts[split][0], history=histories[split])
                    if split == "test":
                        inference_seconds = time.perf_counter() - started

                n_test = len(parts["test"][0])
                latency_rows.append(
                    {
                        "variant": variant,
                        "model": name,
                        "n_features": len(model.feature_names_),
                        "train_rows": len(parts["train"][0]),
                        "train_seconds": train_seconds,
                        "test_rows": n_test,
                        "inference_seconds": inference_seconds,
                        "inference_ms_per_row": 1000.0 * inference_seconds / max(n_test, 1),
                    }
                )
                predictions[variant][name] = by_split
                fitted[(variant, name)] = model

        common = self._common_masks(predictions)
        ensembles, ensemble_meta = self._blend_ensembles(predictions, fitted, common, latency_rows)
        metrics = self._metrics_table(predictions, common)
        if ensemble_meta is not None:
            self._attach_ensemble_metrics(ensemble_meta, metrics)
        latency = pd.DataFrame(latency_rows)
        ablation = self._ablation_table(metrics)
        best = self._select_best_tree_model(metrics)

        report = BenchmarkReport(
            metrics=metrics,
            latency=latency,
            ablation=ablation,
            boundaries=self.split_masks.boundaries,
            best_tree_model=best,
            models=fitted,
            ensembles=ensembles,
            ensemble=ensemble_meta,
            experiments=self._experiment_summaries(metrics),
        )
        if best is not None:
            self._attach_explanations(report, best, common["test"])
        if self.config.save_artifacts:
            report.output_dir = self._save(report)
        return report

    def condition_masks(self) -> dict[str, BoolArray]:
        """Row masks (over the whole matrix) for each evaluation slice.

        Conditions are read from the full matrix when available so that both
        ablation variants are sliced identically:

        * ``rush_hour`` / ``non_rush_hour``: ``is_rush_hour`` of the target hour.
        * ``rainy`` / ``dry``: target-hour precipitation (forecast proxy) if
          present, else current precipitation, vs. ``rain_threshold_mm``.
        * ``weekend`` / ``weekday``: ``is_weekend`` of the target hour.
        * ``calm``: non-rush, dry (when weather is known) working-day hours.
        """
        X = self.variants.get(FULL, self.primary).X
        n = len(X)
        masks: dict[str, BoolArray] = {"overall": np.ones(n, dtype=bool)}

        rush = _flag(X, "is_rush_hour")
        weekend = _flag(X, "is_weekend")
        if rush is not None:
            masks["rush_hour"], masks["non_rush_hour"] = rush, ~rush

        precip_col = self._precipitation_column(X)
        rainy: BoolArray | None = None
        if precip_col is not None:
            rainy = np.asarray(X[precip_col].to_numpy(dtype=np.float64) >= self.rain_threshold_mm)
            masks["rainy"], masks["dry"] = rainy, ~rainy

        if weekend is not None:
            masks["weekend"], masks["weekday"] = weekend, ~weekend

        calm = np.ones(n, dtype=bool)
        if rush is not None:
            calm &= ~rush
        if rainy is not None:
            calm &= ~rainy
        if weekend is not None:
            calm &= ~weekend
        masks["calm"] = calm
        return masks

    # ------------------------------------------------------------------ #
    # Metrics
    # ------------------------------------------------------------------ #
    def _common_masks(self, predictions: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]]) -> dict[str, BoolArray]:
        """Per split: rows every (variant, model) predicted with a finite value."""
        common: dict[str, BoolArray] = {}
        for split in SPLITS:
            arrays = [np.isfinite(p[split]) for models in predictions.values() for p in models.values()]
            common[split] = np.logical_and.reduce(arrays) if arrays else np.zeros(0, dtype=bool)
        return common

    def _metrics_table(
        self,
        predictions: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
        common: Mapping[str, BoolArray],
    ) -> pd.DataFrame:
        slices = self.condition_masks()
        rows: list[dict[str, Any]] = []
        for variant, models in predictions.items():
            y = self.variants[variant].y.to_numpy(dtype=np.float64)
            for split in SPLITS:
                split_mask = self._mask(split)
                y_split = y[split_mask]
                coverage = float(common[split].mean()) if len(common[split]) else 0.0
                for name, by_split in models.items():
                    for slice_name, slice_mask in slices.items():
                        selected = common[split] & slice_mask[split_mask]
                        if not selected.any():
                            continue
                        result = compute_regression_metrics(y_split[selected], by_split[split][selected])
                        rows.append(
                            {
                                "variant": variant,
                                "model": name,
                                "split": split,
                                "slice": slice_name,
                                **result.as_dict(),
                                "coverage": coverage,
                            }
                        )
        return pd.DataFrame(
            rows,
            columns=["variant", "model", "split", "slice", *METRIC_COLUMNS, "coverage"],
        )

    # ------------------------------------------------------------------ #
    # Ensemble
    # ------------------------------------------------------------------ #
    def _blend_ensembles(
        self,
        predictions: dict[str, dict[str, dict[str, np.ndarray]]],
        fitted: Mapping[tuple[str, str], BaseTrafficModel],
        common: Mapping[str, BoolArray],
        latency_rows: list[dict[str, Any]],
    ) -> tuple[dict[str, WeightedEnsembleModel], dict[str, Any] | None]:
        """Derive inverse-MAE weights per variant and add ``ensemble`` predictions in place.

        Member MAEs are measured on the weight split's common rows (overall
        slice), i.e. exactly the values reported in the metrics table.
        """
        members = self.config.ensemble_members
        if not members:
            return {}, None

        weight_split = self.config.ensemble_weight_split
        rows = common[weight_split]
        split_mask = self._mask(weight_split)
        ensembles: dict[str, WeightedEnsembleModel] = {}
        per_variant: dict[str, dict[str, Any]] = {}

        for variant, by_model in predictions.items():
            y = self.variants[variant].y.to_numpy(dtype=np.float64)[split_mask]
            maes = {
                m: compute_regression_metrics(y[rows], by_model[m][weight_split][rows]).mae for m in members
            }
            reported_maes = {m: _finite_or_none(v) for m, v in maes.items()}
            try:
                ensemble = WeightedEnsembleModel.from_mae(
                    {m: fitted[(variant, m)] for m in members},
                    maes,
                    metadata={
                        "variant": variant,
                        "weight_split": weight_split,
                        "weight_slice": "overall",
                        "member_mae": reported_maes,
                    },
                )
            except ValueError as exc:
                logger.warning("Skipping ensemble for '%s': %s", variant, exc)
                continue

            by_model[ENSEMBLE_NAME] = {
                split: blend_predictions({m: by_model[m][split] for m in ensemble.weights}, ensemble.weights)
                for split in SPLITS
            }
            ensembles[variant] = ensemble
            per_variant[variant] = {"weights": ensemble.weights, "member_mae": reported_maes}
            logger.info("Ensemble weights for '%s' (%s MAE): %s", variant, weight_split, ensemble.weights)

            member_latency = [r for r in latency_rows if r["variant"] == variant and r["model"] in ensemble.weights]
            n_test = int(self._mask("test").sum())
            inference_seconds = sum(r["inference_seconds"] for r in member_latency)
            latency_rows.append(
                {
                    "variant": variant,
                    "model": ENSEMBLE_NAME,
                    "n_features": len(ensemble.feature_names_),
                    "train_rows": int(self._mask("train").sum()),
                    "train_seconds": sum(r["train_seconds"] for r in member_latency),
                    "test_rows": n_test,
                    "inference_seconds": inference_seconds,
                    "inference_ms_per_row": 1000.0 * inference_seconds / max(n_test, 1),
                }
            )

        if not ensembles:
            return {}, None
        metadata = {
            "name": ENSEMBLE_NAME,
            "members": list(members),
            "weighting": "inverse_mae",
            "weight_formula": WEIGHT_FORMULA,
            "blend_formula": BLEND_FORMULA,
            "weight_split": weight_split,
            "weight_slice": "overall",
            "trained_horizon_hours": self.settings.forecast_horizon_hours,
            "serving_horizons_hours": list(self.settings.prediction_horizons_hours),
            "horizon_strategy": "members forecast t+1; longer horizons reuse the same weights at every recursive step",
            "variants": per_variant,
        }
        return ensembles, metadata

    @staticmethod
    def _attach_ensemble_metrics(metadata: dict[str, Any], metrics: pd.DataFrame) -> None:
        """Copy overall test metrics of the blend and its members into the ensemble metadata."""
        test = metrics[(metrics["split"] == "test") & (metrics["slice"] == "overall")]
        for variant, info in metadata["variants"].items():
            rows = test[test["variant"] == variant].set_index("model")
            if ENSEMBLE_NAME in rows.index:
                info["test_metrics"] = {
                    c: _finite_or_none(rows.at[ENSEMBLE_NAME, c]) for c in ("mae", "rmse", "mape", "r2")
                }
            info["member_test_mae"] = {
                m: _finite_or_none(rows.at[m, "mae"]) for m in info["weights"] if m in rows.index
            }

    def _experiment_summaries(self, metrics: pd.DataFrame) -> list[dict[str, Any]]:
        """Overall validation/test metrics of every model, grouped by experiment (A, B)."""
        overall = metrics[metrics["slice"] == "overall"]
        summaries: list[dict[str, Any]] = []
        for key, spec in EXPERIMENTS.items():
            matrix = self.variants.get(spec["variant"])
            if matrix is None:
                continue
            rows = overall[overall["variant"] == spec["variant"]]
            models: dict[str, dict[str, Any]] = {}
            for model, by_model in rows.groupby("model", sort=False):
                models[str(model)] = {
                    str(r["split"]): {c: r[c] for c in METRIC_COLUMNS}
                    for r in _records(by_model[["split", *METRIC_COLUMNS]])
                    if r["split"] in ("validation", "test")
                }
            weather_cols = [c for c in matrix.X.columns if c.startswith("weather_")]
            if not weather_cols:
                information = "none"
            elif any("_lead_" in c for c in weather_cols):
                information = "realized_target_hour_weather (oracle proxy for forecasts)"
            else:
                information = "observed_at_origin (causal)"
            summaries.append(
                {
                    "key": key,
                    "id": spec["id"],
                    "label": spec["label"],
                    "variant": spec["variant"],
                    "n_features": int(matrix.X.shape[1]),
                    "weather_features": weather_cols,
                    "weather_information": information,
                    "models": models,
                }
            )

        by_key = {s["key"]: s for s in summaries}
        if {"A", "B"} <= set(by_key):
            for model, splits in by_key["B"]["models"].items():
                base = (by_key["A"]["models"].get(model) or {}).get("test") or {}
                test = splits.get("test") or {}
                if base.get("mae") and test.get("mae") is not None:
                    splits["test_mae_change_vs_A_pct"] = 100.0 * (test["mae"] - base["mae"]) / base["mae"]
        return summaries

    @staticmethod
    def _ablation_table(metrics: pd.DataFrame) -> pd.DataFrame:
        """Test-split weather ablation; positive ``rmse_delta`` means weather helps."""
        columns = [
            "model", "slice", "n",
            "mae_full", "mae_no_weather", "rmse_full", "rmse_no_weather",
            "r2_full", "r2_no_weather", "rmse_delta", "rmse_improvement_pct",
        ]
        test = metrics[metrics["split"] == "test"]
        full = test[test["variant"] == FULL]
        base = test[test["variant"] == NO_WEATHER]
        if full.empty or base.empty:
            return pd.DataFrame(columns=columns)
        merged = full.merge(base, on=["model", "slice"], suffixes=("_full", "_no_weather"))
        merged["n"] = merged["n_full"]
        merged["rmse_delta"] = merged["rmse_no_weather"] - merged["rmse_full"]
        merged["rmse_improvement_pct"] = 100.0 * merged["rmse_delta"] / merged["rmse_no_weather"].replace(0, np.nan)
        return merged[columns].sort_values(["model", "slice"]).reset_index(drop=True)

    def _select_best_tree_model(self, metrics: pd.DataFrame) -> dict[str, Any] | None:
        variant = FULL if FULL in self.variants else next(iter(self.variants))
        candidates = metrics[
            (metrics["split"] == "validation")
            & (metrics["slice"] == "overall")
            & (metrics["variant"] == variant)
            & (metrics["model"].isin(TREE_MODELS))
        ].dropna(subset=["rmse"])
        if candidates.empty:
            return None
        best = candidates.loc[candidates["rmse"].idxmin()]
        return {"variant": variant, "model": str(best["model"]), "validation_rmse": float(best["rmse"])}

    # ------------------------------------------------------------------ #
    # Explanations & persistence
    # ------------------------------------------------------------------ #
    def _attach_explanations(self, report: BenchmarkReport, best: Mapping[str, Any], test_common: BoolArray) -> None:
        model = report.models[(best["variant"], best["model"])]
        if not isinstance(model, (RandomForestTrafficModel, XGBoostTrafficModel)):
            return
        X_test = self.variants[best["variant"]].X.loc[self._mask("test")].loc[test_common]
        if X_test.empty:
            return
        explainer = TrafficXAIExplainer(model)
        report.explanation_sample = explainer.explain_instance(X_test.iloc[[-1]]).model_dump()
        report.global_importance = explainer.global_importance(X_test.tail(EXPLANATION_SAMPLE_ROWS))

    def _save(self, report: BenchmarkReport) -> Path:
        output_dir = self.config.output_dir or (
            self.settings.benchmark_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}"
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        artifacts: dict[str, str] = {}
        for (variant, name), model in report.models.items():
            path = model.save(output_dir / variant / f"{name}{model.artifact_suffix}")
            artifacts[f"{variant}/{name}"] = str(path)
        for variant, ensemble in report.ensembles.items():
            path = ensemble.save(
                output_dir / variant / f"{ENSEMBLE_NAME}{ensemble.artifact_suffix}",
                member_paths={m: artifacts[f"{variant}/{m}"] for m in ensemble.members},
            )
            artifacts[f"{variant}/{ENSEMBLE_NAME}"] = str(path)

        report.metrics.to_csv(output_dir / "metrics.csv", index=False)
        report.latency.to_csv(output_dir / "latency.csv", index=False)
        report.ablation.to_csv(output_dir / "ablation.csv", index=False)

        payload = report.to_dict()
        for entry in payload["models"]:
            entry["artifact"] = artifacts.get(f"{entry['variant']}/{entry['model']}")
        payload["output_dir"] = str(output_dir)
        payload["artifacts"] = artifacts
        payload["feature_names"] = {v: list(m.X.columns) for v, m in self.variants.items()}
        payload["config"] = {
            "models": list(self.config.models),
            "experiments": list(self.config.selected_experiments),
            "run_ablation": self.config.run_ablation,
            "rain_threshold_mm": self.rain_threshold_mm,
            "rush_hours": list(self.settings.rush_hours),
            "ensemble": self.config.ensemble,
            "ensemble_weight_split": self.config.ensemble_weight_split,
        }
        (output_dir / "report.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        logger.info("Benchmark artifacts written to %s", output_dir)
        return output_dir

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _default_factories(self) -> dict[str, ModelFactory]:
        cfg = self.config
        return {
            "persistence": PersistenceBaselineModel,
            "random_forest": lambda: RandomForestTrafficModel(**cfg.random_forest_params),
            "xgboost": lambda: XGBoostTrafficModel(
                early_stopping_rounds=cfg.xgboost_early_stopping_rounds, **cfg.xgboost_params
            ),
            "lstm": lambda: LSTMTrafficModel(cfg.lstm_config),
        }

    def _mask(self, split: str) -> BoolArray:
        return {
            "train": self.split_masks.train,
            "validation": self.split_masks.validation,
            "test": self.split_masks.test,
        }[split]

    @staticmethod
    def _precipitation_column(X: pd.DataFrame) -> str | None:
        lead = sorted(c for c in X.columns if c.startswith("weather_precipitation_lead_"))
        if lead:
            return lead[0]
        return "weather_precipitation" if "weather_precipitation" in X.columns else None


def _flag(X: pd.DataFrame, column: str) -> BoolArray | None:
    if column not in X.columns:
        return None
    return np.asarray(X[column].to_numpy(dtype=np.float64) > 0.5)


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def _finite_or_none(value: Any) -> float | None:
    number = float(value)
    return number if np.isfinite(number) else None
