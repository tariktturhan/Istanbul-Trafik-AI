"""Common model interface and regression metrics for t+h speed forecasting.

Input convention
----------------
All models consume a ``pandas.DataFrame`` whose columns are the feature
matrix columns plus, optionally, the metadata columns ``location_id`` and
``timestamp`` (see :func:`app.pipeline.benchmark.attach_meta`). Metadata
columns are never used as features; sequence models need them to rebuild
per-location windows, tabular models ignore them.

``predict``/``evaluate`` accept an optional ``history`` frame: rows strictly
preceding ``X`` that sequence models may use as look-back context (e.g. the
end of the validation period when predicting the first test hours). Tabular
models ignore it.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar, Final, TypeVar

import numpy as np
import numpy.typing as npt
import pandas as pd

from app.pipeline.feature_engineering import LOCATION_COL, TARGET_TIMESTAMP_COL, TIMESTAMP_COL

META_COLUMNS: Final[frozenset[str]] = frozenset({LOCATION_COL, TIMESTAMP_COL, TARGET_TIMESTAMP_COL})
MAPE_EPSILON: Final[float] = 1e-6

FloatArray = npt.NDArray[np.float64]
ArrayLike = pd.Series | np.ndarray | list[float]
ModelT = TypeVar("ModelT", bound="BaseTrafficModel")


# ---------------------------------------------------------------------- #
# Metrics
# ---------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class RegressionMetrics:
    """Point-forecast error metrics computed on finite (y, ŷ) pairs."""

    n: int
    mae: float
    mse: float
    rmse: float
    r2: float
    mape: float = math.nan

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def compute_regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> RegressionMetrics:
    """Compute MAE, MSE, RMSE, R² and MAPE ignoring pairs where either value is non-finite.

    R² is ``NaN`` when fewer than two samples remain or the target is constant.
    MAPE (in %) skips pairs whose true value is ~0 and is ``NaN`` if none remain.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")

    mask = np.isfinite(yt) & np.isfinite(yp)
    n = int(mask.sum())
    if n == 0:
        return RegressionMetrics(n=0, mae=math.nan, mse=math.nan, rmse=math.nan, r2=math.nan)

    yt, yp = yt[mask], yp[mask]
    err = yp - yt
    mse = float(np.mean(err**2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - float(np.sum(err**2)) / ss_tot if n >= 2 and ss_tot > 0 else math.nan
    nonzero = np.abs(yt) > MAPE_EPSILON
    mape = float(100.0 * np.mean(np.abs(err[nonzero]) / np.abs(yt[nonzero]))) if nonzero.any() else math.nan
    return RegressionMetrics(
        n=n,
        mae=float(np.mean(np.abs(err))),
        mse=mse,
        rmse=math.sqrt(mse),
        r2=r2,
        mape=mape,
    )


# ---------------------------------------------------------------------- #
# Model interface
# ---------------------------------------------------------------------- #
class BaseTrafficModel(ABC):
    """Abstract base for every forecaster in the benchmark.

    Subclasses must set :attr:`name` and :attr:`artifact_suffix` and implement
    :meth:`fit`, :meth:`predict`, :meth:`save` and :meth:`load`.

    Attributes:
        feature_names_: Ordered feature columns learned during ``fit``.
        is_fitted_: ``True`` once ``fit`` (or ``load``) succeeded.
        training_info_: JSON-serialisable diagnostics produced during training.
    """

    name: ClassVar[str] = "base"
    artifact_suffix: ClassVar[str] = ".bin"

    def __init__(self) -> None:
        self.feature_names_: list[str] = []
        self.is_fitted_: bool = False
        self.training_info_: dict[str, Any] = {}

    @abstractmethod
    def fit(
        self: ModelT,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> ModelT:
        """Fit on the training split; the validation split is used only for monitoring/early stopping."""

    @abstractmethod
    def predict(self, X: pd.DataFrame, *, history: pd.DataFrame | None = None) -> FloatArray:
        """Return one prediction per row of ``X`` (``NaN`` where a model cannot predict)."""

    def evaluate(
        self, X: pd.DataFrame, y: pd.Series, *, history: pd.DataFrame | None = None
    ) -> RegressionMetrics:
        """Predict ``X`` and compute regression metrics against ``y``."""
        self._validate_xy(X, y)
        return compute_regression_metrics(y.to_numpy(dtype=np.float64), self.predict(X, history=history))

    @abstractmethod
    def save(self, path: str | Path) -> Path:
        """Persist the fitted model; returns the path actually written."""

    @classmethod
    @abstractmethod
    def load(cls: type[ModelT], path: str | Path) -> ModelT:
        """Restore a model previously written by :meth:`save`."""

    # ------------------------------------------------------------------ #
    # Shared helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def infer_feature_names(X: pd.DataFrame) -> list[str]:
        """Feature columns of ``X`` (all columns except metadata)."""
        names = [str(c) for c in X.columns if c not in META_COLUMNS]
        if not names:
            raise ValueError("X contains no feature columns")
        return names

    def feature_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select the learned feature columns of ``X`` in training order as ``float64``."""
        self._check_fitted()
        missing = [c for c in self.feature_names_ if c not in X.columns]
        if missing:
            raise ValueError(f"{self.name}: X is missing features {missing[:10]}")
        return X[self.feature_names_].astype(np.float64)

    def _set_feature_names(self, X: pd.DataFrame) -> None:
        self.feature_names_ = self.infer_feature_names(X)

    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError(f"{self.name} model is not fitted")

    @staticmethod
    def _validate_xy(X: pd.DataFrame, y: pd.Series) -> None:
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
        if len(X) == 0:
            raise ValueError("cannot operate on an empty dataset")

    @staticmethod
    def _has_validation(X_val: pd.DataFrame | None, y_val: pd.Series | None) -> bool:
        return X_val is not None and y_val is not None and len(X_val) > 0

    @classmethod
    def _artifact_path(cls, path: str | Path) -> Path:
        """Normalise ``path`` (append the default suffix if missing) and create parent dirs."""
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix(cls.artifact_suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def __repr__(self) -> str:
        state = "fitted" if self.is_fitted_ else "unfitted"
        return f"{type(self).__name__}({state}, n_features={len(self.feature_names_)})"
