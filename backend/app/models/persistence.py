"""Naive persistence baseline: ``ŷ(t + h) = avg_speed(t)``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

from app.models.base import BaseTrafficModel, FloatArray


class PersistenceBaselineModel(BaseTrafficModel):
    """Predicts the next-hour speed as the speed observed at the forecast origin.

    This is the reference every learned model must beat. Rows whose current
    speed is missing fall back to the training-set target mean.

    Args:
        speed_feature: Column holding the current-hour speed.
    """

    name: ClassVar[str] = "persistence"
    artifact_suffix: ClassVar[str] = ".json"

    def __init__(self, speed_feature: str = "avg_speed") -> None:
        super().__init__()
        self.speed_feature = speed_feature
        self.fallback_: float = float("nan")

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> PersistenceBaselineModel:
        self._validate_xy(X_train, y_train)
        if self.speed_feature not in X_train.columns:
            raise ValueError(f"persistence baseline requires the '{self.speed_feature}' column")
        self.feature_names_ = [self.speed_feature]
        self.fallback_ = float(np.nanmean(y_train.to_numpy(dtype=np.float64)))
        self.is_fitted_ = True
        if self._has_validation(X_val, y_val):
            assert X_val is not None and y_val is not None
            self.training_info_["validation"] = self.evaluate(X_val, y_val).as_dict()
        return self

    def predict(self, X: pd.DataFrame, *, history: pd.DataFrame | None = None) -> FloatArray:
        current = self.feature_frame(X)[self.speed_feature].to_numpy(dtype=np.float64)
        return np.where(np.isfinite(current), current, self.fallback_)

    def save(self, path: str | Path) -> Path:
        self._check_fitted()
        target = self._artifact_path(path)
        payload = {
            "model": self.name,
            "speed_feature": self.speed_feature,
            "fallback": self.fallback_,
            "training_info": self.training_info_,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> PersistenceBaselineModel:
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        model = cls(speed_feature=payload["speed_feature"])
        model.feature_names_ = [model.speed_feature]
        model.fallback_ = float(payload["fallback"])
        model.training_info_ = dict(payload.get("training_info", {}))
        model.is_fitted_ = True
        return model
