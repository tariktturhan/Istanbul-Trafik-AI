"""Diurnal blending of recent speed lags for look-ahead forecasts.

When a cell is scored for a later hour than the latest observation, its short
lags (``speed_t``, ``speed_lag_1..24h``, rolling 3/6/24 h) still describe the
current traffic, and XGBoost v003 weights them heavily: an evening jam would
persist into the night. Every recent speed is blended toward the target hour's
expected speed for that cell::

    alpha = min(0.85, 0.22 * lead_hours)          # 0 for lead_hours <= 0
    effective = (1 - alpha) * lag_speed + alpha * target_baseline

``target_baseline`` is the cell's stored hourly profile for the target hour
and weekday (then the hour alone), else its train-set p85 free-flow speed
times the Istanbul diurnal factor of the target hour. Target-aligned lags
(``t + h - 24`` / ``t + h - 168``) already describe the target hour and are
left untouched.
"""

from __future__ import annotations

import math

import pandas as pd

ALPHA_PER_HOUR = 0.22
MAX_ALPHA = 0.85
RECENT_WINDOW_H = 24
_DAILY_H = 24
_WEEKLY_H = 168

# Share of free flow by clock hour (weekday). Weekend rush hours use _WEEKEND_RUSH.
_WEEKDAY_FACTOR: dict[int, float] = {
    0: 0.96, 1: 0.97, 2: 0.98, 3: 0.98, 4: 0.97, 5: 0.94,
    6: 0.85, 7: 0.62, 8: 0.52, 9: 0.62,
    10: 0.80, 11: 0.82, 12: 0.80, 13: 0.80, 14: 0.80, 15: 0.78,
    16: 0.68, 17: 0.58, 18: 0.50, 19: 0.60,
    20: 0.78, 21: 0.84, 22: 0.88, 23: 0.92,
}
_RUSH_HOURS = frozenset({7, 8, 9, 16, 17, 18, 19})
_WEEKEND_RUSH = 0.80


def blend_alpha(lead_hours: float) -> float:
    """Decay weight of the current lags: 0 now, 0.22 per hour ahead, capped at 0.85."""
    if not math.isfinite(lead_hours) or lead_hours <= 0:
        return 0.0
    return min(MAX_ALPHA, ALPHA_PER_HOUR * float(lead_hours))


def diurnal_factor(hour: int, dayofweek: int) -> float:
    """Expected speed as a share of free flow at ``hour`` in Istanbul."""
    if dayofweek >= 5 and hour in _RUSH_HOURS:
        return _WEEKEND_RUSH
    return _WEEKDAY_FACTOR[hour % 24]


def target_baseline(
    history: pd.DataFrame,
    reference: pd.Timestamp,
    target: pd.Timestamp,
    free_flow_kmh: float | None,
) -> float | None:
    """Expected speed at ``target`` from older stored hours, else free flow x diurnal factor.

    Rows inside the recent window are ignored so look-ahead filler (carried
    forward live speeds) cannot leak into the profile.
    """
    speeds = history["avg_speed"] if "avg_speed" in history else pd.Series(dtype="float64")
    index = pd.DatetimeIndex(history.index)
    older = (index <= reference - pd.Timedelta(hours=RECENT_WINDOW_H)).astype(bool)
    usable = older & speeds.notna().to_numpy()
    same = usable & (index.hour == target.hour) & (index.dayofweek == target.dayofweek)
    if same.any():
        return float(speeds[same].mean())
    hourly = usable & (index.hour == target.hour)
    if hourly.any():
        return float(speeds[hourly].mean())
    if free_flow_kmh is not None and math.isfinite(free_flow_kmh) and free_flow_kmh > 0:
        return float(free_flow_kmh) * diurnal_factor(int(target.hour), int(target.dayofweek))
    return None


def blend_recent_lags(
    history: pd.DataFrame,
    reference: pd.Timestamp,
    horizon: int,
    lead_hours: float,
    free_flow_kmh: float | None,
) -> pd.DataFrame:
    """Copy of ``history`` with the last 24 h of speeds pulled toward the target-hour baseline.

    ``history`` is indexed by naive hourly timestamps with ``avg_speed``; the
    target hour is ``reference + horizon``. Unchanged when ``lead_hours <= 0``.
    """
    alpha = blend_alpha(lead_hours)
    if alpha <= 0 or history.empty:
        return history
    reference = pd.Timestamp(reference)
    target = reference + pd.Timedelta(hours=horizon)
    baseline = target_baseline(history, reference, target, free_flow_kmh)
    if baseline is None:
        return history
    index = pd.DatetimeIndex(history.index)
    aligned = {target - pd.Timedelta(hours=_DAILY_H), target - pd.Timedelta(hours=_WEEKLY_H)}
    recent = (index > reference - pd.Timedelta(hours=RECENT_WINDOW_H)) & (index <= reference)
    mask = recent & ~index.isin(list(aligned))
    if not mask.any():
        return history
    out = history.copy()
    column = out.columns.get_loc("avg_speed")
    current = out.iloc[mask, column].astype("float64")
    out.iloc[mask, column] = (1.0 - alpha) * current + alpha * baseline
    return out
