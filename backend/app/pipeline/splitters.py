"""Chronological train / validation / test splitting for time-series data.

Rules enforced here:
    * No shuffling and no k-fold: data is ordered by time and cut into
      contiguous blocks (default 70% / 15% / 15%).
    * Splits are computed over **unique timestamps**, not rows, so all
      locations observed at the same hour always land in the same split
      (no cross-sectional leakage in panel data).
    * An optional purge gap (in hours) removes timestamps right after each
      boundary so that targets at ``t + h`` of one split cannot coincide with
      the observation window of the next.
    * Every split is validated: non-empty, strictly ordered, disjoint and
      separated by more than the configured gap.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from app.core.config import get_settings

BoolArray = npt.NDArray[np.bool_]
TimestampLike = pd.Series | pd.DatetimeIndex | Sequence[pd.Timestamp]


class ChronologicalSplitError(ValueError):
    """Raised when a split violates chronological ordering or leakage rules."""


@dataclass(frozen=True, slots=True)
class SplitBoundaries:
    """Inclusive time bounds of each split."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def as_dict(self) -> dict[str, str]:
        return {name: value.isoformat() for name, value in self._items()}

    def _items(self) -> list[tuple[str, pd.Timestamp]]:
        return [
            ("train_start", self.train_start),
            ("train_end", self.train_end),
            ("validation_start", self.validation_start),
            ("validation_end", self.validation_end),
            ("test_start", self.test_start),
            ("test_end", self.test_end),
        ]


@dataclass(frozen=True, slots=True)
class SplitMasks:
    """Boolean row masks aligned with the input timestamps."""

    train: BoolArray
    validation: BoolArray
    test: BoolArray
    boundaries: SplitBoundaries


@dataclass(frozen=True, slots=True)
class ChronologicalSplit:
    """DataFrame partitions produced by :func:`chronological_split`."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    boundaries: SplitBoundaries


def validate_ratios(train_ratio: float, validation_ratio: float, test_ratio: float) -> None:
    """Ensure all ratios are in ``(0, 1)`` and sum to one."""
    ratios = {"train": train_ratio, "validation": validation_ratio, "test": test_ratio}
    for name, value in ratios.items():
        if not 0.0 < value < 1.0:
            raise ChronologicalSplitError(f"{name}_ratio must be in (0, 1), got {value}")
    total = sum(ratios.values())
    if not math.isclose(total, 1.0, abs_tol=1e-9):
        raise ChronologicalSplitError(f"ratios must sum to 1.0, got {total:.6f}")


def chronological_split_masks(
    timestamps: TimestampLike,
    *,
    train_ratio: float | None = None,
    validation_ratio: float | None = None,
    test_ratio: float | None = None,
    gap_hours: int | None = None,
) -> SplitMasks:
    """Compute train/validation/test row masks by cutting unique sorted timestamps.

    Args:
        timestamps: One timestamp per row (order of rows is irrelevant).
        train_ratio, validation_ratio, test_ratio: Fractions of unique
            timestamps; default to the values in settings (0.70/0.15/0.15).
        gap_hours: Timestamps within ``(prev_end, prev_end + gap]`` are purged
            from the following split; defaults to ``settings.split_gap_hours``.

    Returns:
        :class:`SplitMasks` whose arrays align positionally with ``timestamps``.
        Purged rows are ``False`` in all three masks.
    """
    settings = get_settings()
    train_ratio = settings.train_ratio if train_ratio is None else train_ratio
    validation_ratio = settings.validation_ratio if validation_ratio is None else validation_ratio
    test_ratio = settings.test_ratio if test_ratio is None else test_ratio
    gap_hours = settings.split_gap_hours if gap_hours is None else gap_hours
    validate_ratios(train_ratio, validation_ratio, test_ratio)
    if gap_hours < 0:
        raise ChronologicalSplitError("gap_hours must be >= 0")

    ts = _to_datetime_index(timestamps)
    unique = ts.dropna().unique().sort_values()
    n = len(unique)
    if n < 3:
        raise ChronologicalSplitError(f"need at least 3 distinct timestamps, got {n}")

    n_train = int(math.floor(n * train_ratio))
    n_val = int(math.floor(n * validation_ratio))
    if n_train == 0 or n_val == 0 or n - n_train - n_val == 0:
        raise ChronologicalSplitError(f"{n} distinct timestamps are too few for the requested ratios")

    gap = pd.Timedelta(hours=gap_hours)
    train_end = unique[n_train - 1]
    val_cut_end = unique[n_train + n_val - 1]

    train_mask = np.asarray(ts <= train_end)
    val_mask = np.asarray((ts > train_end + gap) & (ts <= val_cut_end))
    test_mask = np.asarray(ts > val_cut_end + gap)

    if not val_mask.any() or not test_mask.any():
        raise ChronologicalSplitError(
            f"gap of {gap_hours}h leaves an empty validation or test split"
        )

    boundaries = SplitBoundaries(
        train_start=ts[train_mask].min(),
        train_end=ts[train_mask].max(),
        validation_start=ts[val_mask].min(),
        validation_end=ts[val_mask].max(),
        test_start=ts[test_mask].min(),
        test_end=ts[test_mask].max(),
    )
    validate_chronological_order(
        ts[train_mask], ts[val_mask], ts[test_mask], gap_hours=gap_hours
    )
    return SplitMasks(train=train_mask, validation=val_mask, test=test_mask, boundaries=boundaries)


def chronological_split(
    df: pd.DataFrame,
    *,
    timestamp_col: str = "timestamp",
    train_ratio: float | None = None,
    validation_ratio: float | None = None,
    test_ratio: float | None = None,
    gap_hours: int | None = None,
) -> ChronologicalSplit:
    """Split a DataFrame into contiguous, time-ordered train/validation/test blocks.

    Each partition is sorted by ``timestamp_col``; the original index is kept
    so partitions can be joined back to feature matrices.
    """
    if timestamp_col not in df.columns:
        raise ChronologicalSplitError(f"column '{timestamp_col}' not found")
    if df.index.has_duplicates:
        raise ChronologicalSplitError("DataFrame index must be unique to guarantee disjoint splits")
    gap_hours = get_settings().split_gap_hours if gap_hours is None else gap_hours

    masks = chronological_split_masks(
        df[timestamp_col],
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        gap_hours=gap_hours,
    )
    split = ChronologicalSplit(
        train=df.loc[masks.train].sort_values(timestamp_col, kind="stable"),
        validation=df.loc[masks.validation].sort_values(timestamp_col, kind="stable"),
        test=df.loc[masks.test].sort_values(timestamp_col, kind="stable"),
        boundaries=masks.boundaries,
    )
    validate_split(split, timestamp_col=timestamp_col, gap_hours=gap_hours)
    return split


def validate_chronological_order(
    train_timestamps: TimestampLike,
    validation_timestamps: TimestampLike,
    test_timestamps: TimestampLike,
    *,
    gap_hours: int = 0,
) -> None:
    """Assert that train < validation < test strictly in time, separated by > ``gap_hours``.

    Raises:
        ChronologicalSplitError: On empty splits, NaT values, overlapping
            timestamps or any split that does not strictly follow the previous one.
    """
    named = {
        "train": _to_datetime_index(train_timestamps),
        "validation": _to_datetime_index(validation_timestamps),
        "test": _to_datetime_index(test_timestamps),
    }
    for name, ts in named.items():
        if len(ts) == 0:
            raise ChronologicalSplitError(f"{name} split is empty")
        if ts.hasnans:
            raise ChronologicalSplitError(f"{name} split contains NaT timestamps")

    gap = pd.Timedelta(hours=gap_hours)
    ordered = list(named.items())
    for (prev_name, prev_ts), (next_name, next_ts) in zip(ordered, ordered[1:]):
        overlap = prev_ts.intersection(next_ts)
        if len(overlap) > 0:
            raise ChronologicalSplitError(
                f"{len(overlap)} timestamps overlap between {prev_name} and {next_name} "
                f"(first: {overlap.min()})"
            )
        if next_ts.min() - prev_ts.max() <= gap:
            raise ChronologicalSplitError(
                f"{next_name} starts at {next_ts.min()}, which does not strictly follow "
                f"{prev_name} end {prev_ts.max()} by more than {gap_hours}h"
            )

    if named["test"].min() <= named["train"].max():
        raise ChronologicalSplitError("test timestamps precede or overlap training data")


def validate_split(
    split: ChronologicalSplit, *, timestamp_col: str = "timestamp", gap_hours: int = 0
) -> None:
    """Validate a :class:`ChronologicalSplit`: temporal order plus disjoint row indices."""
    validate_chronological_order(
        split.train[timestamp_col],
        split.validation[timestamp_col],
        split.test[timestamp_col],
        gap_hours=gap_hours,
    )
    pairs = (
        ("train", split.train.index, "validation", split.validation.index),
        ("train", split.train.index, "test", split.test.index),
        ("validation", split.validation.index, "test", split.test.index),
    )
    for a_name, a_idx, b_name, b_idx in pairs:
        if len(a_idx.intersection(b_idx)) > 0:
            raise ChronologicalSplitError(f"row indices overlap between {a_name} and {b_name}")


def _to_datetime_index(values: TimestampLike) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(values), errors="raise"))
