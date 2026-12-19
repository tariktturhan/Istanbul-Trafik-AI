"""Inverse-MAE weighted ensemble (blended model) over fitted forecasters.

Weighting
---------
``w_m = (1 / MAE_m) / Σ_k (1 / MAE_k)`` for every member ``m``; the blended
forecast is ``ŷ = Σ_m w_m · ŷ_m``. Weights are estimated once (by the
benchmark, on a held-out split) and reused unchanged at serving time.

Members are trained for t+1 only, so one weight vector is shared by every
horizon: +3h/+6h forecasts are produced by applying the blend at each
recursive step (see :mod:`app.services.inference`).

Artifact
--------
``ensemble.json`` stores the weights, formula metadata and the member
artifact paths (relative to the JSON file when possible); member binaries
are written by the members themselves.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Final

import numpy as np
import pandas as pd

from app.models.base import BaseTrafficModel, FloatArray
from app.models.lstm_model import LSTMTrafficModel
from app.models.tabular_models import SKLEARN_AVAILABLE, RandomForestTrafficModel, XGBoostTrafficModel

logger = logging.getLogger(__name__)

FORMAT_VERSION: Final[int] = 1
ENSEMBLE_NAME: Final[str] = "ensemble"
ENSEMBLE_MEMBERS: Final[tuple[str, ...]] = ("random_forest", "xgboost", "lstm")
WEIGHT_FORMULA: Final[str] = "w_m = (1 / MAE_m) / sum_k (1 / MAE_k)"
BLEND_FORMULA: Final[str] = "y_hat = sum_m w_m * y_hat_m"
MEMBER_CLASSES: Final[dict[str, type[BaseTrafficModel]]] = {
    "xgboost": XGBoostTrafficModel,
    "lstm": LSTMTrafficModel,
    **({"random_forest": RandomForestTrafficModel} if SKLEARN_AVAILABLE else {}),
}


def inverse_mae_weights(maes: Mapping[str, float]) -> dict[str, float]:
    """Normalised inverse-MAE weights; members with non-finite or negative MAE are dropped.

    A member with ``MAE == 0`` would get infinite weight, so all zero-MAE
    members share the weight equally in that (degenerate) case.

    Raises:
        ValueError: If no member has a usable MAE.
    """
    valid = {name: float(mae) for name, mae in maes.items() if math.isfinite(float(mae)) and float(mae) >= 0}
    if not valid:
        raise ValueError(f"no finite MAE to derive ensemble weights from: {dict(maes)}")
    perfect = [name for name, mae in valid.items() if mae == 0.0]
    if perfect:
        return {name: (1.0 / len(perfect) if name in perfect else 0.0) for name in valid}
    inverse = {name: 1.0 / mae for name, mae in valid.items()}
    total = sum(inverse.values())
    return {name: value / total for name, value in inverse.items()}


def blend_predictions(
    predictions: Mapping[str, np.ndarray],
    weights: Mapping[str, float],
    *,
    renormalize: bool = False,
) -> FloatArray:
    """Weighted sum of member predictions.

    Args:
        predictions: Member name → predictions (equal lengths).
        weights: Member name → weight (summing to 1).
        renormalize: If ``False`` a row is ``NaN`` as soon as any member is
            non-finite (like-for-like evaluation). If ``True`` the weights of
            the finite members are rescaled to sum to 1 (serving).
    """
    names = list(weights)
    stacked = np.vstack([np.asarray(predictions[name], dtype=np.float64).ravel() for name in names])
    w = np.asarray([weights[name] for name in names], dtype=np.float64)[:, None]
    if not renormalize:
        return np.asarray((w * stacked).sum(axis=0), dtype=np.float64)

    finite = np.isfinite(stacked)
    effective = np.where(finite, w, 0.0)
    total = effective.sum(axis=0)
    weighted = (np.where(finite, stacked, 0.0) * effective).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, weighted / total, np.nan)


class WeightedEnsembleModel:
    """Blends fitted member models with fixed inverse-MAE weights.

    Args:
        members: Fitted models keyed by name (e.g. ``random_forest``).
        weights: Weight per member; re-normalised to sum to 1.
        metadata: JSON-serialisable details (weight split, member MAEs, ...).
    """

    name: ClassVar[str] = ENSEMBLE_NAME
    artifact_suffix: ClassVar[str] = ".json"

    def __init__(
        self,
        members: Mapping[str, BaseTrafficModel],
        weights: Mapping[str, float],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not members:
            raise ValueError("an ensemble needs at least one member")
        if set(members) != set(weights):
            raise ValueError(f"members {sorted(members)} and weights {sorted(weights)} differ")
        values = {name: float(weights[name]) for name in members}
        if any(not math.isfinite(v) or v < 0 for v in values.values()) or sum(values.values()) <= 0:
            raise ValueError(f"ensemble weights must be finite, non-negative and not all zero: {values}")
        total = sum(values.values())
        self.members: dict[str, BaseTrafficModel] = dict(members)
        self.weights: dict[str, float] = {name: v / total for name, v in values.items()}
        self.metadata: dict[str, Any] = dict(metadata or {})

    @classmethod
    def from_mae(
        cls,
        members: Mapping[str, BaseTrafficModel],
        maes: Mapping[str, float],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> WeightedEnsembleModel:
        """Weights from :func:`inverse_mae_weights`; members without a usable MAE are excluded."""
        weights = inverse_mae_weights({name: maes[name] for name in members})
        return cls({name: members[name] for name in weights}, weights, metadata=metadata)

    @property
    def feature_names_(self) -> list[str]:
        """Union of member features (first-seen order)."""
        names: dict[str, None] = {}
        for model in self.members.values():
            names.update(dict.fromkeys(model.feature_names_))
        return list(names)

    @property
    def sequence_length(self) -> int:
        """Longest look-back (in rows) any member needs for one prediction."""
        return max(
            (m.config.sequence_length if isinstance(m, LSTMTrafficModel) else 1 for m in self.members.values()),
            default=1,
        )

    def predict(
        self, X: pd.DataFrame, *, history: pd.DataFrame | None = None, renormalize: bool = False
    ) -> FloatArray:
        """Blended prediction per row of ``X`` (see :func:`blend_predictions`)."""
        member_predictions = {name: model.predict(X, history=history) for name, model in self.members.items()}
        return blend_predictions(member_predictions, self.weights, renormalize=renormalize)

    def predict_latest(self, frame: pd.DataFrame) -> float:
        """Blended forecast for the last row of a single-location, hourly, time-sorted frame.

        Sequence members receive the trailing ``sequence_length`` rows (with
        ``location_id``/``timestamp``); tabular members only the last row, so
        incomplete early look-back rows never reach them.
        """
        if frame.empty:
            raise ValueError("cannot predict from an empty frame")
        member_predictions: dict[str, np.ndarray] = {}
        for name, model in self.members.items():
            if isinstance(model, LSTMTrafficModel):
                member_predictions[name] = model.predict(frame.tail(model.config.sequence_length))[-1:]
            else:
                member_predictions[name] = model.predict(frame.iloc[[-1]])
        return float(blend_predictions(member_predictions, self.weights, renormalize=True)[0])

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path, *, member_paths: Mapping[str, str | Path]) -> Path:
        """Write ``ensemble.json``; ``member_paths`` are the already-saved member artifacts."""
        missing = sorted(set(self.members) - set(member_paths))
        if missing:
            raise ValueError(f"artifact paths missing for ensemble members {missing}")
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix(self.artifact_suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": FORMAT_VERSION,
            "model": self.name,
            "weighting": "inverse_mae",
            "weight_formula": WEIGHT_FORMULA,
            "blend_formula": BLEND_FORMULA,
            "weights": self.weights,
            "members": {
                name: {"model": name, "artifact": _relative_to(Path(member_paths[name]), target.parent)}
                for name in self.members
            },
            "metadata": self.metadata,
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> WeightedEnsembleModel:
        target = Path(path)
        payload = json.loads(target.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict) or payload.get("model") != cls.name:
            raise ValueError(f"{target} is not an {cls.name} artifact")
        members: dict[str, BaseTrafficModel] = {}
        for name, spec in payload["members"].items():
            member_name = str(spec.get("model", name))
            model_cls = MEMBER_CLASSES.get(member_name)
            if model_cls is None:
                if member_name == "random_forest" and not SKLEARN_AVAILABLE:
                    raise ImportError(
                        f"ensemble member 'random_forest' in {target} requires scikit-learn "
                        "(DLL blocked or package missing)"
                    )
                raise ValueError(f"unsupported ensemble member '{name}' in {target}")
            artifact = Path(spec["artifact"])
            if not artifact.is_absolute():
                artifact = target.parent / artifact
            members[name] = model_cls.load(artifact)
        return cls(members, payload["weights"], metadata=payload.get("metadata"))

    def __repr__(self) -> str:
        weights = ", ".join(f"{name}={w:.3f}" for name, w in self.weights.items())
        return f"{type(self).__name__}({weights})"


def _relative_to(path: Path, base: Path) -> str:
    try:
        return Path(os.path.relpath(path.resolve(), base.resolve())).as_posix()
    except ValueError:
        return str(path.resolve())
