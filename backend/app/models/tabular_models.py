"""Tree-based tabular forecasters: Random Forest and XGBoost.

``scikit-learn`` is optional at import time: Windows Application Control can
block sklearn native DLLs (``_libsvm_sparse``, …). XGBoost and the frozen
``xgb_v003`` handover path must still load. Random Forest then fails only if
someone actually constructs or loads an RF artifact.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Final

import numpy as np
import pandas as pd
import xgboost as xgb

from app.core.config import get_settings
from app.models.base import BaseTrafficModel, FloatArray

logger = logging.getLogger(__name__)

try:
    from sklearn.ensemble import RandomForestRegressor as _RandomForestRegressor
except ImportError as _sklearn_exc:  # pragma: no cover - environment / App Control
    _RandomForestRegressor = None  # type: ignore[misc, assignment]
    SKLEARN_AVAILABLE = False
    SKLEARN_IMPORT_ERROR: BaseException | None = _sklearn_exc
    logger.warning(
        "scikit-learn unavailable (%s); Random Forest disabled, XGBoost/handover still usable",
        _sklearn_exc,
    )
else:
    SKLEARN_AVAILABLE = True
    SKLEARN_IMPORT_ERROR = None


def require_sklearn(action: str = "use Random Forest") -> Any:
    """Return ``RandomForestRegressor``, or raise a clear ``ImportError``."""
    if _RandomForestRegressor is None:
        raise ImportError(
            f"Cannot {action}: scikit-learn failed to import "
            f"({SKLEARN_IMPORT_ERROR or 'unknown error'}). "
            "Use the XGBoost / xgb_v003 handover serving path instead."
        ) from SKLEARN_IMPORT_ERROR
    return _RandomForestRegressor


class RandomForestTrafficModel(BaseTrafficModel):
    """``RandomForestRegressor`` with defaults suited to lag/rolling tabular features.

    Defaults favour generalisation over memorisation of highly autocorrelated
    rows: leaf-size regularisation, feature sub-sampling and row
    sub-sampling per tree (``max_samples``).

    Args:
        **params: Overrides for :data:`DEFAULT_PARAMS`.
    """

    name: ClassVar[str] = "random_forest"
    artifact_suffix: ClassVar[str] = ".joblib"
    DEFAULT_PARAMS: ClassVar[Mapping[str, Any]] = {
        "n_estimators": 300,
        "max_depth": 20,
        "min_samples_leaf": 5,
        "max_features": 0.5,
        "bootstrap": True,
        "max_samples": 0.8,
        "n_jobs": -1,
    }

    def __init__(self, **params: Any) -> None:
        super().__init__()
        rf_cls = require_sklearn("construct RandomForestTrafficModel")
        self.params: dict[str, Any] = {
            **self.DEFAULT_PARAMS,
            "random_state": get_settings().random_seed,
            **params,
        }
        self.estimator = rf_cls(**self.params)

    @property
    def explainable_estimator(self) -> Any:
        """Estimator passed to ``shap.TreeExplainer``."""
        self._check_fitted()
        return self.estimator

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> RandomForestTrafficModel:
        self._validate_xy(X_train, y_train)
        self._set_feature_names(X_train)
        self.estimator.fit(
            X_train[self.feature_names_].astype(np.float64), y_train.to_numpy(dtype=np.float64)
        )
        self.is_fitted_ = True
        if self._has_validation(X_val, y_val):
            assert X_val is not None and y_val is not None
            self.training_info_["validation"] = self.evaluate(X_val, y_val).as_dict()
        return self

    def predict(self, X: pd.DataFrame, *, history: pd.DataFrame | None = None) -> FloatArray:
        return np.asarray(self.estimator.predict(self.feature_frame(X)), dtype=np.float64)

    def feature_importances(self) -> pd.Series:
        """Impurity-based importances, sorted descending."""
        self._check_fitted()
        return pd.Series(self.estimator.feature_importances_, index=self.feature_names_).sort_values(
            ascending=False
        )

    def save(self, path: str | Path) -> Path:
        import joblib

        require_sklearn("save a Random Forest artifact")
        self._check_fitted()
        target = self._artifact_path(path)
        joblib.dump(
            {
                "model": self.name,
                "estimator": self.estimator,
                "feature_names": self.feature_names_,
                "params": self.params,
                "training_info": self.training_info_,
            },
            target,
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> RandomForestTrafficModel:
        import joblib

        require_sklearn("load a Random Forest artifact")
        payload = joblib.load(Path(path))
        if not isinstance(payload, dict) or payload.get("model") != cls.name:
            raise ValueError(f"{path} is not a {cls.name} artifact")
        model = cls(**payload["params"])
        model.estimator = payload["estimator"]
        model.feature_names_ = list(payload["feature_names"])
        model.training_info_ = dict(payload.get("training_info", {}))
        model.is_fitted_ = True
        return model


class XGBoostTrafficModel(BaseTrafficModel):
    """``xgb.XGBRegressor`` with validation monitoring and early stopping.

    When a validation split is supplied, training stops after
    ``early_stopping_rounds`` rounds without validation-RMSE improvement and
    predictions use only the best iteration. Without validation data the
    full ``n_estimators`` rounds are trained.

    Args:
        early_stopping_rounds: Patience in boosting rounds.
        **params: Overrides for :data:`DEFAULT_PARAMS`.
    """

    name: ClassVar[str] = "xgboost"
    artifact_suffix: ClassVar[str] = ".json"
    META_SUFFIX: Final[str] = ".meta.json"
    DEFAULT_PARAMS: ClassVar[Mapping[str, Any]] = {
        "n_estimators": 2000,
        "learning_rate": 0.03,
        "max_depth": 6,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "n_jobs": -1,
    }

    def __init__(self, early_stopping_rounds: int = 100, **params: Any) -> None:
        super().__init__()
        if early_stopping_rounds <= 0:
            raise ValueError("early_stopping_rounds must be positive")
        self.early_stopping_rounds = early_stopping_rounds
        self.params: dict[str, Any] = {
            **self.DEFAULT_PARAMS,
            "random_state": get_settings().random_seed,
            **params,
        }
        self.estimator = xgb.XGBRegressor(**self.params)
        self.best_iteration_: int | None = None

    @property
    def explainable_estimator(self) -> xgb.Booster:
        """Booster truncated to the best iteration so SHAP explains exactly what ``predict`` uses."""
        self._check_fitted()
        booster = self.estimator.get_booster()
        if self.best_iteration_ is not None:
            booster = booster[: self.best_iteration_ + 1]
        return booster

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> XGBoostTrafficModel:
        self._validate_xy(X_train, y_train)
        self._set_feature_names(X_train)
        X_tr = X_train[self.feature_names_].astype(np.float64)
        y_tr = y_train.to_numpy(dtype=np.float64)

        if self._has_validation(X_val, y_val):
            assert X_val is not None and y_val is not None
            X_va = X_val[self.feature_names_].astype(np.float64)
            y_va = y_val.to_numpy(dtype=np.float64)
            self.estimator = xgb.XGBRegressor(
                **self.params, early_stopping_rounds=self.early_stopping_rounds
            )
            self.estimator.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], verbose=False)
            self.best_iteration_ = int(self.estimator.best_iteration)
            curves = self.estimator.evals_result()
            val_curve = next(iter(curves["validation_1"].values()))
            train_curve = next(iter(curves["validation_0"].values()))
            self.training_info_.update(
                {
                    "best_iteration": self.best_iteration_,
                    "rounds_trained": len(val_curve),
                    "best_validation_rmse": float(val_curve[self.best_iteration_]),
                    "train_rmse_at_best": float(train_curve[self.best_iteration_]),
                }
            )
            logger.info(
                "XGBoost early-stopped at %d/%d rounds (val RMSE %.4f)",
                self.best_iteration_ + 1,
                len(val_curve),
                val_curve[self.best_iteration_],
            )
        else:
            self.estimator = xgb.XGBRegressor(**self.params)
            self.estimator.fit(X_tr, y_tr, verbose=False)
            self.best_iteration_ = None

        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame, *, history: pd.DataFrame | None = None) -> FloatArray:
        iteration_range = None if self.best_iteration_ is None else (0, self.best_iteration_ + 1)
        preds = self.estimator.predict(self.feature_frame(X), iteration_range=iteration_range)
        return np.asarray(preds, dtype=np.float64)

    def feature_importances(self, importance_type: str = "total_gain") -> pd.Series:
        """Booster importances (missing features get 0), sorted descending."""
        scores = self.explainable_estimator.get_score(importance_type=importance_type)
        return (
            pd.Series({name: float(scores.get(name, 0.0)) for name in self.feature_names_})
            .sort_values(ascending=False)
        )

    def save(self, path: str | Path) -> Path:
        self._check_fitted()
        target = self._artifact_path(path)
        self.estimator.save_model(str(target))
        meta = {
            "model": self.name,
            "feature_names": self.feature_names_,
            "params": self.params,
            "early_stopping_rounds": self.early_stopping_rounds,
            "best_iteration": self.best_iteration_,
            "training_info": self.training_info_,
        }
        self._meta_path(target).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> XGBoostTrafficModel:
        target = Path(path)
        meta = json.loads(cls._meta_path(target).read_text(encoding="utf-8-sig"))
        if meta.get("model") != cls.name:
            raise ValueError(f"{target} is not a {cls.name} artifact")
        model = cls(early_stopping_rounds=int(meta["early_stopping_rounds"]), **meta["params"])
        model.estimator = xgb.XGBRegressor()
        model.estimator.load_model(str(target))
        model.feature_names_ = list(meta["feature_names"])
        model.best_iteration_ = meta["best_iteration"]
        model.training_info_ = dict(meta.get("training_info", {}))
        model.is_fitted_ = True
        return model

    @classmethod
    def _meta_path(cls, artifact: Path) -> Path:
        return artifact.with_name(artifact.stem + cls.META_SUFFIX)
