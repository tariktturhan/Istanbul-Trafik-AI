from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.data.synthetic import make_synthetic_inputs
from app.models.base import BaseTrafficModel, compute_regression_metrics
from app.models.ensemble import (
    ENSEMBLE_MEMBERS,
    ENSEMBLE_NAME,
    WeightedEnsembleModel,
    blend_predictions,
    inverse_mae_weights,
)
from app.models.explainer import (
    GROUP_LABELS,
    ExplanationResponse,
    TrafficXAIExplainer,
    describe_feature,
)
from app.models.lstm_model import LSTMConfig, LSTMTrafficModel, TimeSeriesSequenceDataset
from app.models.persistence import PersistenceBaselineModel
from app.models.tabular_models import (
    SKLEARN_AVAILABLE,
    RandomForestTrafficModel,
    XGBoostTrafficModel,
    require_sklearn,
)
from app.pipeline.benchmark import (
    MODEL_NAMES,
    TREE_MODELS,
    BenchmarkConfig,
    BenchmarkHarness,
    attach_meta,
)
from app.pipeline.feature_engineering import AblationMatrices, TrafficFeaturePipeline
from app.pipeline.splitters import SplitMasks, chronological_split_masks

RUSH_HOURS = (7, 8, 9, 17, 18, 19)
FAST_LSTM = LSTMConfig(
    sequence_length=6,
    hidden_size=8,
    num_layers=2,
    dropout=0.1,
    batch_size=64,
    max_epochs=3,
    patience=2,
    device="cpu",
)
FAST_FACTORIES: dict[str, Callable[[], BaseTrafficModel]] = {
    "persistence": PersistenceBaselineModel,
    "xgboost": lambda: XGBoostTrafficModel(early_stopping_rounds=10, n_estimators=80, n_jobs=1),
    "lstm": lambda: LSTMTrafficModel(FAST_LSTM),
}
if SKLEARN_AVAILABLE:
    FAST_FACTORIES["random_forest"] = lambda: RandomForestTrafficModel(n_estimators=25, n_jobs=1)
SplitFrames = dict[str, tuple[pd.DataFrame, pd.Series]]


def test_xgboost_and_app_import_survive_without_forcing_sklearn() -> None:
    """Presentation path: XGBoost class + FastAPI factory must load even if RF is gated."""
    assert XGBoostTrafficModel.name == "xgboost"
    assert XGBoostTrafficModel.artifact_suffix == ".json"
    if SKLEARN_AVAILABLE:
        assert require_sklearn() is not None
    else:
        with pytest.raises(ImportError, match="scikit-learn"):
            require_sklearn("unit-test")
    from app.main import create_app

    assert create_app().title


@pytest.fixture(scope="module")
def ablation() -> AblationMatrices:
    traffic, weather = make_synthetic_inputs(rush_hours=RUSH_HOURS)
    pipeline = TrafficFeaturePipeline(lag_hours=(1, 2, 3, 24), rolling_windows=(3, 6))
    return pipeline.build_ablation_matrices(traffic, weather)


@pytest.fixture(scope="module")
def masks(ablation: AblationMatrices) -> SplitMasks:
    return chronological_split_masks(ablation.full.timestamps, gap_hours=1)


@pytest.fixture(scope="module")
def frames(ablation: AblationMatrices, masks: SplitMasks) -> SplitFrames:
    X = attach_meta(ablation.full)
    y = ablation.full.y
    out: SplitFrames = {
        name: (X.loc[mask], y.loc[mask])
        for name, mask in (("train", masks.train), ("validation", masks.validation), ("test", masks.test))
    }
    test_start = out["test"][0]["timestamp"].min()
    out["history"] = (X.loc[X["timestamp"] < test_start], y.loc[X["timestamp"] < test_start])
    return out


@pytest.fixture(scope="module")
def fitted(frames: SplitFrames) -> dict[str, BaseTrafficModel]:
    (X_tr, y_tr), (X_va, y_va) = frames["train"], frames["validation"]
    return {name: factory().fit(X_tr, y_tr, X_va, y_va) for name, factory in FAST_FACTORIES.items()}


# ---------------------------------------------------------------------- #
# Models
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_predict_expected_shape(name: str, fitted: dict[str, BaseTrafficModel], frames: SplitFrames) -> None:
    X_te, y_te = frames["test"]
    history = frames["history"][0]
    preds = fitted[name].predict(X_te, history=history)

    assert preds.shape == (len(X_te),)
    assert np.isfinite(preds).all()
    metrics = fitted[name].evaluate(X_te, y_te, history=history)
    assert metrics.n == len(X_te)
    assert math.isfinite(metrics.rmse) and metrics.rmse >= 0


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_save_load_roundtrip(
    name: str, fitted: dict[str, BaseTrafficModel], frames: SplitFrames, tmp_path: Path
) -> None:
    model = fitted[name]
    X_te, history = frames["test"][0], frames["history"][0]
    path = model.save(tmp_path / name)
    restored = type(model).load(path)

    assert restored.feature_names_ == model.feature_names_
    np.testing.assert_allclose(
        restored.predict(X_te, history=history), model.predict(X_te, history=history), rtol=1e-5, atol=1e-4
    )


def test_persistence_returns_current_speed(fitted: dict[str, BaseTrafficModel], frames: SplitFrames) -> None:
    X_te = frames["test"][0]
    np.testing.assert_array_equal(fitted["persistence"].predict(X_te), X_te["avg_speed"].to_numpy())


def test_xgboost_early_stopping_is_recorded(fitted: dict[str, BaseTrafficModel]) -> None:
    model = fitted["xgboost"]
    assert isinstance(model, XGBoostTrafficModel)
    assert model.best_iteration_ is not None
    assert model.training_info_["rounds_trained"] >= model.best_iteration_ + 1


def test_regression_metrics_known_values() -> None:
    m = compute_regression_metrics([1.0, 2.0, 3.0, np.nan], [1.0, 2.0, 5.0, 4.0])
    assert m.n == 3
    assert m.mae == pytest.approx(2 / 3)
    assert m.mse == pytest.approx(4 / 3)
    assert m.rmse == pytest.approx(math.sqrt(4 / 3))
    assert m.r2 == pytest.approx(1 - 4 / 2)
    assert m.mape == pytest.approx(100 * (2 / 3) / 3)


# ---------------------------------------------------------------------- #
# LSTM sequences & leakage
# ---------------------------------------------------------------------- #
def _sequence_frame() -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=30, freq="h")
    hour_index = np.arange(30, dtype=float)
    a = pd.DataFrame({"location_id": "A", "timestamp": ts, "f": hour_index})
    b = pd.DataFrame({"location_id": "B", "timestamp": ts, "f": hour_index + 1000}).drop(index=10)
    frame = pd.concat([a, b], ignore_index=True)
    frame["target"] = frame["f"] + 0.5
    return frame.sample(frac=1.0, random_state=0).reset_index(drop=True)


def test_sequence_windows_are_causal_contiguous_and_location_bound() -> None:
    frame = _sequence_frame()
    ds = TimeSeriesSequenceDataset(
        frame[["f"]].to_numpy(),
        frame["location_id"].to_numpy(),
        frame["timestamp"],
        4,
        targets=frame["target"].to_numpy(),
    )
    # A: 30 rows -> 27 windows; B: segments of 10 and 19 rows -> 7 + 16 windows.
    assert len(ds) == 27 + 7 + 16

    start = pd.Timestamp("2024-01-01")
    for i in range(len(ds)):
        window, target = ds[i]
        row = frame.iloc[int(ds.row_indices[i])]
        window_ts = ds.window_timestamps(i)

        assert tuple(window.shape) == (4, 1)
        assert window_ts[-1] == row["timestamp"]
        assert (window_ts <= row["timestamp"]).all()
        assert (np.diff(window_ts.asi8) == pd.Timedelta(hours=1).value).all()

        offset = 1000.0 if row["location_id"] == "B" else 0.0
        expected = [(t - start) / pd.Timedelta(hours=1) + offset for t in window_ts]
        np.testing.assert_allclose(window[:, 0].numpy(), expected)
        assert target.item() == pytest.approx(row["target"])


def test_sequence_target_mask_restricts_sample_ends() -> None:
    frame = _sequence_frame()
    eligible = (frame["location_id"] == "A") & (frame["timestamp"] >= pd.Timestamp("2024-01-02 01:00"))
    ds = TimeSeriesSequenceDataset(
        frame[["f"]].to_numpy(),
        frame["location_id"].to_numpy(),
        frame["timestamp"],
        6,
        target_mask=eligible.to_numpy(),
    )
    assert len(ds) == int(eligible.sum())
    assert eligible.to_numpy()[ds.row_indices].all()


def test_lstm_predictions_ignore_future_rows(fitted: dict[str, BaseTrafficModel], frames: SplitFrames) -> None:
    model = fitted["lstm"]
    X_te, history = frames["test"][0], frames["history"][0]
    baseline = model.predict(X_te, history=history)

    cutoff = X_te["timestamp"].sort_values().iloc[len(X_te) // 2]
    perturbed = X_te.copy()
    future = perturbed["timestamp"] > cutoff
    perturbed.loc[future, model.feature_names_] = perturbed.loc[future, model.feature_names_] * 10 + 100
    altered = model.predict(perturbed, history=history)

    past = (~future).to_numpy()
    np.testing.assert_allclose(altered[past], baseline[past], rtol=1e-6, atol=1e-6)
    assert not np.allclose(altered[~past], baseline[~past])


def test_lstm_scaler_uses_train_split_only(fitted: dict[str, BaseTrafficModel], frames: SplitFrames) -> None:
    model = fitted["lstm"]
    assert isinstance(model, LSTMTrafficModel)
    X_tr, y_tr = frames["train"]
    np.testing.assert_allclose(model.feature_mean_, X_tr[model.feature_names_].mean().to_numpy(), rtol=1e-9)
    assert model.target_mean_ == pytest.approx(float(y_tr.mean()))


# ---------------------------------------------------------------------- #
# SHAP explainer
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("name", TREE_MODELS)
def test_explainer_produces_valid_payload(name: str, fitted: dict[str, BaseTrafficModel], frames: SplitFrames) -> None:
    model = fitted[name]
    assert isinstance(model, (RandomForestTrafficModel, XGBoostTrafficModel))
    explainer = TrafficXAIExplainer(model, top_k=4)
    row = frames["test"][0].iloc[[0]]

    payload = json.loads(explainer.explain_instance(row).model_dump_json())
    ExplanationResponse.model_validate(payload)
    assert set(payload) == {"base_value", "prediction", "factors", "summary"}

    factors = payload["factors"]
    assert 1 <= len(factors) <= 4
    assert len({f["feature"] for f in factors}) == len(factors)
    known_labels = {labels["tr"] for labels in GROUP_LABELS.values()}
    for factor in factors:
        assert set(factor) == {"feature", "impact", "direction"}
        assert factor["feature"] in known_labels
        assert factor["direction"] == ("increase" if factor["impact"] > 0 else "decrease")
    impacts = [abs(f["impact"]) for f in factors]
    assert impacts == sorted(impacts, reverse=True)
    assert isinstance(payload["summary"], str) and payload["summary"].endswith(".")

    prediction = float(model.predict(row)[0])
    assert payload["prediction"] == pytest.approx(prediction, abs=0.01)
    phi = explainer.shap_values(row)[0]
    assert explainer.base_value + phi.sum() == pytest.approx(prediction, abs=0.08)


def test_explainer_global_importance_and_type_guard(
    fitted: dict[str, BaseTrafficModel], frames: SplitFrames
) -> None:
    model = fitted["xgboost"]
    assert isinstance(model, XGBoostTrafficModel)
    importance = TrafficXAIExplainer(model).global_importance(frames["test"][0], top_k=5)
    assert 1 <= len(importance) <= 5
    values = [float(item["mean_abs_impact"]) for item in importance]
    assert values == sorted(values, reverse=True)

    with pytest.raises(TypeError):
        TrafficXAIExplainer(fitted["lstm"])  # type: ignore[arg-type]


def test_feature_label_mapping() -> None:
    assert describe_feature("is_rush_hour").label == "Yoğun Saat"
    assert describe_feature("avg_speed").label == "Son 1 Saat Hız"
    assert describe_feature("weather_precipitation_lead_1h").label == "Yağış Miktarı"
    assert describe_feature("hour_sin", language="en").label == "Time of Day"
    assert describe_feature("avg_speed_lag_3h", grouped=False).label == "3 Saat Önceki Hız"
    assert describe_feature("weather_rain_lead_1h", grouped=False).label == "Yağış Miktarı (Tahmin)"
    assert describe_feature("unknown_feature").label == "unknown_feature"


# ---------------------------------------------------------------------- #
# Benchmark
# ---------------------------------------------------------------------- #
def test_benchmark_runs_end_to_end(ablation: AblationMatrices, masks: SplitMasks, tmp_path: Path) -> None:
    config = BenchmarkConfig(
        output_dir=tmp_path / "bench",
        random_forest_params={"n_estimators": 25, "n_jobs": 1},
        xgboost_params={"n_estimators": 80, "n_jobs": 1},
        xgboost_early_stopping_rounds=10,
        lstm_config=FAST_LSTM,
    )
    report = BenchmarkHarness(ablation, split_masks=masks, config=config).run()

    metrics = report.metrics
    assert {"mae", "mse", "rmse", "r2"} <= set(metrics.columns)
    all_models = {*MODEL_NAMES, ENSEMBLE_NAME}
    overall = metrics[(metrics["split"] == "test") & (metrics["slice"] == "overall")]
    assert set(zip(overall["variant"], overall["model"])) == {
        (variant, model) for variant in ("full", "no_weather") for model in all_models
    }
    assert np.isfinite(overall[["mae", "rmse", "r2", "mape"]].to_numpy()).all()
    np.testing.assert_allclose(overall["rmse"], np.sqrt(overall["mse"]))
    assert {"overall", "rush_hour", "non_rush_hour", "dry", "calm"} <= set(
        metrics.loc[metrics["split"] == "test", "slice"]
    )

    ablation_table = report.ablation
    assert set(ablation_table["model"]) == all_models
    persistence_delta = ablation_table.loc[ablation_table["model"] == "persistence", "rmse_delta"]
    np.testing.assert_allclose(persistence_delta, 0.0, atol=1e-12)

    assert len(report.latency) == 2 * len(all_models)
    assert (report.latency[["train_seconds", "inference_seconds"]] >= 0).all().all()

    assert report.best_tree_model is not None and report.best_tree_model["model"] in TREE_MODELS
    assert report.explanation_sample is not None
    ExplanationResponse.model_validate(report.explanation_sample)
    assert report.comparison_table().shape == (len(all_models), 2)

    out = report.output_dir
    assert out is not None
    for relative in (
        "metrics.csv",
        "latency.csv",
        "ablation.csv",
        "report.json",
        "full/xgboost.json",
        "full/random_forest.joblib",
        "full/persistence.json",
        "full/ensemble.json",
        "no_weather/lstm.pt",
        "no_weather/ensemble.json",
    ):
        assert (out / relative).exists(), relative
    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert saved["best_tree_model"]["model"] in TREE_MODELS
    json.dumps(report.to_dict())

    by_key = {e["key"]: e for e in saved["experiments"]}
    assert set(by_key) == {"A", "B"}
    assert by_key["A"]["variant"] == "no_weather" and by_key["B"]["variant"] == "full"
    for spec in by_key.values():
        assert set(spec["models"]) == all_models
        for name in ("random_forest", "xgboost", "lstm", ENSEMBLE_NAME):
            test = spec["models"][name]["test"]
            assert set(test) >= {"n", "mae", "mse", "rmse", "r2"}
            assert all(math.isfinite(float(test[c])) for c in ("mae", "mse", "rmse", "r2"))

    # Ensemble: inverse validation-MAE weights, report entries and a loadable artifact.
    assert saved["ensemble"]["weight_split"] == "validation"
    validation = metrics[(metrics["split"] == "validation") & (metrics["slice"] == "overall")]
    for variant in ("full", "no_weather"):
        info = saved["ensemble"]["variants"][variant]
        val_mae = validation[validation["variant"] == variant].set_index("model")["mae"]
        inverse = {m: 1.0 / val_mae[m] for m in ENSEMBLE_MEMBERS}
        expected = {m: v / sum(inverse.values()) for m, v in inverse.items()}
        assert info["weights"] == pytest.approx(expected)
        assert set(info["test_metrics"]) == {"mae", "rmse", "mape", "r2"}

    entries = {(e["variant"], e["model"]): e for e in saved["models"]}
    assert set(entries) == {(v, m) for v in ("full", "no_weather") for m in all_models}
    blended = entries[("full", ENSEMBLE_NAME)]
    assert blended["type"] == "ensemble" and blended["artifact"].endswith("ensemble.json")
    assert blended["test"]["mae"] == pytest.approx(saved["ensemble"]["variants"]["full"]["test_metrics"]["mae"])

    X_full = attach_meta(ablation.full)
    X_te, history = X_full.loc[masks.test], X_full.loc[X_full["timestamp"] < X_full.loc[masks.test, "timestamp"].min()]
    restored = WeightedEnsembleModel.load(out / "full" / "ensemble.json")
    assert restored.weights == pytest.approx(report.ensembles["full"].weights)
    np.testing.assert_allclose(
        restored.predict(X_te, history=history),
        report.ensembles["full"].predict(X_te, history=history),
        rtol=1e-5,
        atol=1e-4,
    )


def test_inverse_mae_weights_and_blend() -> None:
    weights = inverse_mae_weights({"a": 1.0, "b": 2.0, "c": 4.0, "bad": float("nan")})
    assert weights == pytest.approx({"a": 4 / 7, "b": 2 / 7, "c": 1 / 7})
    assert inverse_mae_weights({"a": 0.0, "b": 3.0}) == {"a": 1.0, "b": 0.0}
    with pytest.raises(ValueError):
        inverse_mae_weights({"a": float("nan")})

    preds = {"a": np.array([10.0, np.nan]), "b": np.array([20.0, 30.0])}
    w = {"a": 0.75, "b": 0.25}
    np.testing.assert_allclose(blend_predictions(preds, w), [12.5, np.nan])
    np.testing.assert_allclose(blend_predictions(preds, w, renormalize=True), [12.5, 30.0])


def test_benchmark_without_ensemble(ablation: AblationMatrices, masks: SplitMasks) -> None:
    config = BenchmarkConfig(
        models=("persistence", "random_forest"),
        run_ablation=False,
        save_artifacts=False,
        random_forest_params={"n_estimators": 10, "n_jobs": 1},
    )
    report = BenchmarkHarness(ablation, split_masks=masks, config=config).run()
    assert report.ensemble is None and not report.ensembles
    assert ENSEMBLE_NAME not in set(report.metrics["model"])
