"""PyTorch LSTM forecaster over per-location sliding windows.

Leakage guarantees
------------------
* A sample ending at forecast origin ``t`` contains feature rows for
  ``t - L + 1, ..., t`` of the **same location** only, and only if all ``L``
  hours are present (no window bridges a gap or another sensor).
* Each feature row already contains information available at its own
  origin (Phase-1 pipeline), so the window never sees anything after ``t``.
* Feature and target standardisation statistics are fitted on the training
  split only and reused unchanged for validation, test and inference.
* Shuffling *training windows* inside the training split is safe: every
  window is self-contained and causal, and the chronological split already
  separates train from validation/test.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar, Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from app.core.config import get_settings
from app.models.base import BaseTrafficModel, FloatArray
from app.pipeline.feature_engineering import LOCATION_COL, TIMESTAMP_COL

logger = logging.getLogger(__name__)

ONE_HOUR: Final[pd.Timedelta] = pd.Timedelta(hours=1)
FORMAT_VERSION: Final[int] = 1


# ---------------------------------------------------------------------- #
# Configuration & device
# ---------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class LSTMConfig:
    """Hyper-parameters for :class:`LSTMTrafficModel`."""

    sequence_length: int = 24
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 50
    patience: int = 6
    min_delta: float = 1e-4
    grad_clip_norm: float | None = 1.0
    device: str = "auto"
    seed: int = 42

    def __post_init__(self) -> None:
        if self.sequence_length < 1:
            raise ValueError("sequence_length must be >= 1")
        if self.hidden_size < 1 or self.num_layers < 1:
            raise ValueError("hidden_size and num_layers must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.batch_size < 1 or self.max_epochs < 1 or self.patience < 1:
            raise ValueError("batch_size, max_epochs and patience must be >= 1")


def resolve_device(preference: str = "auto") -> torch.device:
    """Return ``cuda`` > ``mps`` > ``cpu`` for ``"auto"``, otherwise the requested device."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------- #
# Network
# ---------------------------------------------------------------------- #
class TrafficLSTMNet(nn.Module):
    """Stacked LSTM encoder followed by dropout and a linear projection head.

    Input ``[batch, seq_len, num_features]`` → output ``[batch]`` (scaled target).
    """

    def __init__(
        self, num_features: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: Tensor) -> Tensor:
        output, _ = self.lstm(x)
        last_hidden = output[:, -1, :]
        return self.head(self.dropout(last_hidden)).squeeze(-1)


# ---------------------------------------------------------------------- #
# Dataset
# ---------------------------------------------------------------------- #
class TimeSeriesSequenceDataset(Dataset[tuple[Tensor, Tensor]]):
    """Causal sliding windows ``[seq_len, num_features]`` grouped strictly by location.

    Rows may be passed in any order; they are sorted by ``(location, timestamp)``
    internally. Sample ``i`` ends at row :attr:`row_indices` ``[i]`` (a position
    in the *input* arrays) and covers the ``sequence_length`` consecutive hours
    ending at that row's timestamp.

    Args:
        features: ``[n_rows, n_features]`` array (already scaled).
        location_ids: Location key per row.
        timestamps: Forecast-origin timestamp per row.
        sequence_length: Window length ``L`` in steps.
        targets: Optional target per row; samples with non-finite targets are skipped.
        target_mask: Optional boolean per row; only ``True`` rows may end a
            sample, ``False`` rows serve purely as look-back context.
        frequency: Expected spacing between consecutive rows.
    """

    def __init__(
        self,
        features: npt.ArrayLike,
        location_ids: npt.ArrayLike,
        timestamps: Sequence[Any] | pd.Series | pd.DatetimeIndex | np.ndarray,
        sequence_length: int,
        *,
        targets: npt.ArrayLike | None = None,
        target_mask: npt.ArrayLike | None = None,
        frequency: pd.Timedelta = ONE_HOUR,
    ) -> None:
        feats = np.asarray(features, dtype=np.float32)
        if feats.ndim != 2:
            raise ValueError(f"features must be 2-D, got shape {feats.shape}")
        n = feats.shape[0]
        locations = np.asarray(location_ids)
        ts_ns = _to_int_ns(timestamps)
        if len(locations) != n or len(ts_ns) != n:
            raise ValueError("features, location_ids and timestamps must have equal length")
        if sequence_length < 1:
            raise ValueError("sequence_length must be >= 1")

        codes, _ = pd.factorize(locations)
        if (codes < 0).any():
            raise ValueError("location_ids contain missing values")
        order = np.lexsort((ts_ns, codes))
        codes_sorted = codes[order]
        ts_sorted = ts_ns[order]
        if n > 1:
            duplicated = (np.diff(codes_sorted) == 0) & (np.diff(ts_sorted) == 0)
            if duplicated.any():
                raise ValueError("duplicate (location, timestamp) rows are not allowed")

        eligible = np.ones(n, dtype=bool)
        targets_sorted: np.ndarray | None = None
        if targets is not None:
            target_arr = np.asarray(targets, dtype=np.float32).ravel()
            if len(target_arr) != n:
                raise ValueError("targets must align with features")
            targets_sorted = target_arr[order]
            eligible &= np.isfinite(targets_sorted)
        if target_mask is not None:
            mask_arr = np.asarray(target_mask, dtype=bool).ravel()
            if len(mask_arr) != n:
                raise ValueError("target_mask must align with features")
            eligible &= mask_arr[order]

        span = (sequence_length - 1) * int(frequency.value)
        if n >= sequence_length:
            ends = np.arange(sequence_length - 1, n)
            starts = ends - (sequence_length - 1)
            contiguous = (codes_sorted[ends] == codes_sorted[starts]) & (
                ts_sorted[ends] - ts_sorted[starts] == span
            )
            end_positions = ends[contiguous & eligible[ends]]
        else:
            end_positions = np.empty(0, dtype=np.int64)

        self.sequence_length = sequence_length
        self.num_features = feats.shape[1]
        self.row_indices: npt.NDArray[np.int64] = order[end_positions].astype(np.int64)
        self._end_positions = end_positions.astype(np.int64)
        self._features = torch.from_numpy(np.ascontiguousarray(feats[order]))
        self._targets = None if targets_sorted is None else torch.from_numpy(targets_sorted)
        self._timestamps_sorted = ts_sorted
        self._codes_sorted = codes_sorted

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        feature_columns: Sequence[str],
        sequence_length: int,
        *,
        targets: npt.ArrayLike | None = None,
        target_mask: npt.ArrayLike | None = None,
    ) -> TimeSeriesSequenceDataset:
        """Build from a frame holding features plus ``location_id``/``timestamp`` columns."""
        return cls(
            frame[list(feature_columns)].to_numpy(dtype=np.float32),
            frame[LOCATION_COL].astype(str).to_numpy(),
            frame[TIMESTAMP_COL],
            sequence_length,
            targets=targets,
            target_mask=target_mask,
        )

    def __len__(self) -> int:
        return int(len(self._end_positions))

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        end = int(self._end_positions[index])
        window = self._features[end - self.sequence_length + 1 : end + 1]
        target = (
            self._targets[end] if self._targets is not None else torch.tensor(float("nan"))
        )
        return window, target

    def window_timestamps(self, index: int) -> pd.DatetimeIndex:
        """Timestamps covered by sample ``index`` (oldest first)."""
        end = int(self._end_positions[index])
        return pd.DatetimeIndex(
            pd.to_datetime(self._timestamps_sorted[end - self.sequence_length + 1 : end + 1])
        )


def _to_int_ns(timestamps: Sequence[Any] | pd.Series | pd.DatetimeIndex | np.ndarray) -> np.ndarray:
    index = pd.DatetimeIndex(pd.to_datetime(pd.Series(timestamps).reset_index(drop=True)))
    if index.hasnans:
        raise ValueError("timestamps contain NaT values")
    return index.as_unit("ns").asi8.astype(np.int64)


# ---------------------------------------------------------------------- #
# Model wrapper
# ---------------------------------------------------------------------- #
class LSTMTrafficModel(BaseTrafficModel):
    """LSTM forecaster implementing :class:`BaseTrafficModel`.

    ``X`` frames must contain the feature columns plus ``location_id`` and
    ``timestamp``. Rows without ``sequence_length`` contiguous hours of
    history (inside ``X`` or the optional ``history`` frame) are predicted as
    ``NaN``.
    """

    name: ClassVar[str] = "lstm"
    artifact_suffix: ClassVar[str] = ".pt"

    def __init__(self, config: LSTMConfig | None = None) -> None:
        super().__init__()
        self.config = config or LSTMConfig(seed=get_settings().random_seed)
        self.device = resolve_device(self.config.device)
        self.network: TrafficLSTMNet | None = None
        self.feature_mean_: FloatArray = np.empty(0)
        self.feature_scale_: FloatArray = np.empty(0)
        self.target_mean_: float = 0.0
        self.target_scale_: float = 1.0

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> LSTMTrafficModel:
        self._validate_xy(X_train, y_train)
        self._require_meta(X_train)
        self._set_feature_names(X_train)
        self._fit_scalers(X_train, y_train)

        y_tr = y_train.to_numpy(dtype=np.float64)
        train_ds = self._dataset(X_train, y_tr)
        if len(train_ds) == 0:
            raise ValueError(
                f"no complete {self.config.sequence_length}h windows in the training split"
            )

        val_ds: TimeSeriesSequenceDataset | None = None
        if self._has_validation(X_val, y_val):
            assert X_val is not None and y_val is not None
            self._require_meta(X_val)
            context = pd.concat([X_train, X_val], ignore_index=True)
            targets = np.concatenate([y_tr, y_val.to_numpy(dtype=np.float64)])
            mask = np.r_[np.zeros(len(X_train), dtype=bool), np.ones(len(X_val), dtype=bool)]
            val_ds = self._dataset(context, targets, mask)
            if len(val_ds) == 0:
                logger.warning("validation split has no complete windows; early stopping disabled")
                val_ds = None

        torch.manual_seed(self.config.seed)
        network = TrafficLSTMNet(
            num_features=len(self.feature_names_),
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout,
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            network.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay
        )
        loss_fn = nn.MSELoss()
        loader = DataLoader(
            train_ds,
            batch_size=self.config.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.config.seed),
        )

        best_loss = math.inf
        best_state: dict[str, Tensor] | None = None
        best_epoch = 0
        epochs_without_improvement = 0
        history: list[dict[str, float | None]] = []

        for epoch in range(1, self.config.max_epochs + 1):
            network.train()
            running, seen = 0.0, 0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(network(xb), yb)
                loss.backward()
                if self.config.grad_clip_norm is not None:
                    nn.utils.clip_grad_norm_(network.parameters(), self.config.grad_clip_norm)
                optimizer.step()
                running += float(loss.item()) * len(xb)
                seen += len(xb)
            train_loss = running / max(seen, 1)
            val_loss = self._dataset_loss(network, val_ds, loss_fn) if val_ds is not None else None
            history.append({"epoch": float(epoch), "train_loss": train_loss, "val_loss": val_loss})

            monitored = val_loss if val_loss is not None else train_loss
            if monitored < best_loss - self.config.min_delta:
                best_loss, best_epoch = monitored, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if val_ds is not None and epochs_without_improvement >= self.config.patience:
                    logger.info("LSTM early stopping at epoch %d (best %d)", epoch, best_epoch)
                    break

        if best_state is not None:
            network.load_state_dict(best_state)
        network.eval()
        self.network = network
        self.is_fitted_ = True
        self.training_info_.update(
            {
                "device": str(self.device),
                "best_epoch": best_epoch,
                "best_scaled_loss": best_loss,
                "epochs_trained": len(history),
                "train_windows": len(train_ds),
                "validation_windows": 0 if val_ds is None else len(val_ds),
                "history": history,
            }
        )
        return self

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def predict(self, X: pd.DataFrame, *, history: pd.DataFrame | None = None) -> FloatArray:
        """Predict each row of ``X``; ``history`` supplies look-back rows preceding ``X``."""
        self._check_fitted()
        self._require_meta(X)
        columns = [*self.feature_names_, LOCATION_COL, TIMESTAMP_COL]
        current = X[columns].reset_index(drop=True)

        offset = 0
        mask: np.ndarray | None = None
        context = current
        if history is not None and len(history) > 0:
            self._require_meta(history)
            past = history[columns]
            past = past.loc[~_row_keys(past).isin(_row_keys(current))]
            context = pd.concat([past, current], ignore_index=True)
            offset = len(past)
            mask = np.r_[np.zeros(offset, dtype=bool), np.ones(len(current), dtype=bool)]

        dataset = self._dataset(context, None, mask)
        predictions = np.full(len(current), np.nan, dtype=np.float64)
        if len(dataset) > 0:
            scaled = self._predict_dataset(dataset)
            predictions[dataset.row_indices - offset] = scaled * self.target_scale_ + self.target_mean_
        return predictions

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> Path:
        self._check_fitted()
        assert self.network is not None
        target = self._artifact_path(path)
        payload: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "model": self.name,
            "config": asdict(self.config),
            "feature_names": list(self.feature_names_),
            "feature_mean": torch.from_numpy(self.feature_mean_.astype(np.float64)),
            "feature_scale": torch.from_numpy(self.feature_scale_.astype(np.float64)),
            "target_mean": float(self.target_mean_),
            "target_scale": float(self.target_scale_),
            "state_dict": {k: v.detach().cpu() for k, v in self.network.state_dict().items()},
            "training_info": self.training_info_,
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> LSTMTrafficModel:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("model") != cls.name:
            raise ValueError(f"{path} is not a {cls.name} artifact")
        model = cls(LSTMConfig(**payload["config"]))
        model.feature_names_ = list(payload["feature_names"])
        model.feature_mean_ = payload["feature_mean"].numpy()
        model.feature_scale_ = payload["feature_scale"].numpy()
        model.target_mean_ = float(payload["target_mean"])
        model.target_scale_ = float(payload["target_scale"])
        network = TrafficLSTMNet(
            num_features=len(model.feature_names_),
            hidden_size=model.config.hidden_size,
            num_layers=model.config.num_layers,
            dropout=model.config.dropout,
        )
        network.load_state_dict(payload["state_dict"])
        model.network = network.to(model.device).eval()
        model.training_info_ = dict(payload.get("training_info", {}))
        model.is_fitted_ = True
        return model

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _fit_scalers(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Standard-scaling statistics from the training split only."""
        values = X_train[self.feature_names_].to_numpy(dtype=np.float64)
        with np.errstate(all="ignore"):
            mean = np.nanmean(values, axis=0)
            std = np.nanstd(values, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
        self.feature_mean_, self.feature_scale_ = mean, std

        y = y_train.to_numpy(dtype=np.float64)
        self.target_mean_ = float(np.nanmean(y))
        y_std = float(np.nanstd(y))
        self.target_scale_ = y_std if math.isfinite(y_std) and y_std > 1e-12 else 1.0

    def _dataset(
        self,
        frame: pd.DataFrame,
        targets: np.ndarray | None,
        target_mask: np.ndarray | None = None,
    ) -> TimeSeriesSequenceDataset:
        scaled = (frame[self.feature_names_].to_numpy(dtype=np.float64) - self.feature_mean_) / (
            self.feature_scale_
        )
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        scaled_targets = (
            None if targets is None else (targets - self.target_mean_) / self.target_scale_
        )
        return TimeSeriesSequenceDataset(
            scaled,
            frame[LOCATION_COL].astype(str).to_numpy(),
            frame[TIMESTAMP_COL],
            self.config.sequence_length,
            targets=scaled_targets,
            target_mask=target_mask,
        )

    def _dataset_loss(
        self, network: TrafficLSTMNet, dataset: TimeSeriesSequenceDataset, loss_fn: nn.Module
    ) -> float:
        network.eval()
        total, seen = 0.0, 0
        with torch.inference_mode():
            for xb, yb in DataLoader(dataset, batch_size=self.config.batch_size * 4, shuffle=False):
                xb, yb = xb.to(self.device), yb.to(self.device)
                total += float(loss_fn(network(xb), yb).item()) * len(xb)
                seen += len(xb)
        return total / max(seen, 1)

    def _predict_dataset(self, dataset: TimeSeriesSequenceDataset) -> FloatArray:
        assert self.network is not None
        self.network.eval()
        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for xb, _ in DataLoader(dataset, batch_size=self.config.batch_size * 4, shuffle=False):
                outputs.append(self.network(xb.to(self.device)).float().cpu().numpy())
        return np.concatenate(outputs).astype(np.float64)

    @staticmethod
    def _require_meta(frame: pd.DataFrame) -> None:
        missing = [c for c in (LOCATION_COL, TIMESTAMP_COL) if c not in frame.columns]
        if missing:
            raise ValueError(
                f"LSTM input needs metadata columns {missing}; use benchmark.attach_meta()"
            )


def _row_keys(frame: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [frame[LOCATION_COL].astype(str).to_numpy(), pd.to_datetime(frame[TIMESTAMP_COL]).to_numpy()]
    )
