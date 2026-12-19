"""Per-geohash speed for an anywhere-to-anywhere route.

Eligible cells go through the frozen ``xgb_v003_traffic_only`` handover
(direct +1 h booster). The reference hour is the departure hour when that
hour is stored, otherwise the latest history row with the same hour and
weekday so the model's calendar features match the trip. Cells the inventory
does not cover fall back to that historical profile, then to a time-of-day
urban default.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

import pandas as pd

from app.models.handover import CELL_ENCODING_FILENAME, HandoverTrafficOnlyModel
from app.services.inference import TrafficHistoryStore, TrafficInferenceService
from app.services.table_io import read_table

logger = logging.getLogger(__name__)

SpeedSource = Literal["xgboost", "profile", "default"]
MIN_SPEED_KMH = 5.0
MAX_SPEED_KMH = 130.0


@dataclass(frozen=True, slots=True)
class CellPrior:
    """Train-set centre and speed priors from ``cell_encoding`` (CSV/parquet)."""

    lat: float
    lon: float
    mean_kmh: float
    p85_kmh: float


@dataclass(frozen=True, slots=True)
class CellSpeedEstimate:
    speed_kmh: float
    reference_kmh: float
    source: SpeedSource


def local_hour(when: datetime | pd.Timestamp | None, timezone: str) -> pd.Timestamp:
    """Floor ``when`` (or now) to a naive hour in ``timezone``."""
    moment = when if when is not None else datetime.now(ZoneInfo(timezone))
    stamp = pd.Timestamp(moment)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(timezone).tz_localize(None)
    return stamp.floor("h")


def clip_speed(speed: float) -> float:
    if not math.isfinite(speed) or speed <= 0:
        return MIN_SPEED_KMH
    return float(min(max(speed, MIN_SPEED_KMH), MAX_SPEED_KMH))


def time_of_day_factor(hour: int, dayofweek: int) -> float:
    """Scale a cell's typical speed for the departure hour (weekday rush is slower)."""
    weekend = dayofweek >= 5
    if hour <= 5:
        return 1.12
    if hour in (7, 8, 9, 16, 17, 18, 19):
        return 0.82 if weekend else 0.68
    if 10 <= hour <= 15:
        return 1.0 if weekend else 0.92
    return 1.02


def default_urban_speed(hour: int) -> float:
    """City-wide fallback when neither the model nor history knows the cell."""
    if hour <= 5:
        return 58.0
    if hour in (7, 8, 9, 16, 17, 18, 19):
        return 26.0
    if 10 <= hour <= 15:
        return 36.0
    return 44.0


def cell_priors(handover: HandoverTrafficOnlyModel | None) -> dict[str, CellPrior]:
    """Eligible-cell centres and train speed priors, cached on the handover model."""
    if handover is None:
        return {}
    cached = getattr(handover, "_route_priors", None)
    if isinstance(cached, dict):
        return cached
    loaded = _read_priors(handover)
    handover._route_priors = loaded  # type: ignore[attr-defined]
    return loaded


class _SpeedCache:
    """Per-cell estimates for one (scored hour, lead) group, reused for a short TTL.

    An estimate depends only on the cell, the floored scored hour and the lead,
    so a hit is identical to recomputing. One lock per group lets a request wait
    for a background warm-up of the same horizon instead of duplicating it.
    """

    def __init__(self, ttl_seconds: float, max_groups: int = 64) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_groups = max_groups
        self._lock = threading.Lock()
        self._groups: OrderedDict[tuple[pd.Timestamp, int], tuple[float, dict[str, CellSpeedEstimate]]] = OrderedDict()
        self._group_locks: dict[tuple[pd.Timestamp, int], threading.Lock] = {}

    def estimate(
        self,
        inference: TrafficInferenceService,
        geohashes: list[str],
        when: datetime | pd.Timestamp | None,
        lead_hours: int,
    ) -> dict[str, CellSpeedEstimate]:
        origin = local_hour(when, inference.settings.timezone)
        key = (origin, max(0, int(lead_hours)))
        unique = list(dict.fromkeys(geohashes))
        with self._lock:
            group_lock = self._group_locks.setdefault(key, threading.Lock())
        with group_lock:
            known = self._fresh(key)
            missing = [cell for cell in unique if cell not in known]
            if missing:
                known = {**known, **estimate_cell_speeds(inference, missing, origin, key[1])}
                self._store(key, known)
            return {cell: known[cell] for cell in unique}

    def _fresh(self, key: tuple[pd.Timestamp, int]) -> dict[str, CellSpeedEstimate]:
        with self._lock:
            entry = self._groups.get(key)
            if entry is None or time.monotonic() >= entry[0]:
                return {}
            self._groups.move_to_end(key)
            return entry[1]

    def _store(self, key: tuple[pd.Timestamp, int], estimates: dict[str, CellSpeedEstimate]) -> None:
        with self._lock:
            entry = self._groups.get(key)
            expires_at = entry[0] if entry is not None and time.monotonic() < entry[0] else time.monotonic() + self.ttl_seconds
            self._groups[key] = (expires_at, estimates)
            self._groups.move_to_end(key)
            while len(self._groups) > self.max_groups:
                old, _ = self._groups.popitem(last=False)
                self._group_locks.pop(old, None)


_SPEED_CACHE_LOCK = threading.Lock()


def cached_cell_speeds(
    inference: TrafficInferenceService,
    geohashes: list[str],
    when: datetime | pd.Timestamp | None = None,
    lead_hours: int = 0,
) -> dict[str, CellSpeedEstimate]:
    """:func:`estimate_cell_speeds` through the service's short-lived per-cell cache."""
    ttl = float(inference.settings.route_speed_cache_ttl_seconds)
    if ttl <= 0:
        return estimate_cell_speeds(inference, geohashes, when, lead_hours)
    with _SPEED_CACHE_LOCK:
        cache = getattr(inference, "_route_speed_cache", None)
        if not isinstance(cache, _SpeedCache):
            cache = _SpeedCache(ttl)
            inference._route_speed_cache = cache  # type: ignore[attr-defined]
    return cache.estimate(inference, geohashes, when, lead_hours)


def estimate_cell_speeds(
    inference: TrafficInferenceService,
    geohashes: list[str],
    when: datetime | pd.Timestamp | None = None,
    lead_hours: int = 0,
) -> dict[str, CellSpeedEstimate]:
    """Speed and free-flow reference for each distinct geohash at ``when``.

    ``lead_hours`` > 0 means ``when`` is that many hours after the live hour:
    XGBoost cells then start from the live hour's look-back, carry it forward
    to ``when`` and let the model blend those lags toward the target-hour
    profile (see :mod:`app.models.diurnal`).
    """
    origin = local_hour(when, inference.settings.timezone)
    hour, dayofweek = int(origin.hour), int(origin.dayofweek)
    priors = cell_priors(inference.handover)
    unique = list(dict.fromkeys(geohashes))
    estimates: dict[str, CellSpeedEstimate] = {}
    supported: list[str] = []
    handover = inference.handover
    for cell in unique:
        if handover is not None and handover.supports(cell):
            supported.append(cell)
        else:
            estimates[cell] = _profile_or_default(inference.history, cell, hour, dayofweek, priors, inference)

    if supported and handover is not None:
        estimates.update(
            _xgboost_speeds(inference, handover, supported, origin, hour, dayofweek, priors, max(0, int(lead_hours)))
        )
    return estimates


def _xgboost_speeds(
    inference: TrafficInferenceService,
    handover: HandoverTrafficOnlyModel,
    cells: list[str],
    origin: pd.Timestamp,
    hour: int,
    dayofweek: int,
    priors: dict[str, CellPrior],
    lead_hours: int = 0,
) -> dict[str, CellSpeedEstimate]:
    live = origin - pd.Timedelta(hours=lead_hours)
    groups: dict[pd.Timestamp, list[str]] = defaultdict(list)
    live_anchors: dict[str, pd.Timestamp] = {}
    for cell in cells:
        if lead_hours > 0:
            live_anchor = pd.Timestamp(
                inference.history.seasonal_anchor(cell, int(live.hour), int(live.dayofweek)) or live
            )
            live_anchors[cell] = live_anchor
            groups[live_anchor + pd.Timedelta(hours=lead_hours)].append(cell)
        else:
            anchor = inference.history.seasonal_anchor(cell, hour, dayofweek) or origin
            groups[pd.Timestamp(anchor)].append(cell)

    out: dict[str, CellSpeedEstimate] = {}
    for anchor, group in groups.items():
        try:
            if lead_hours > 0:
                predicted = _predict_ahead(
                    inference.history, handover, group, live_anchors, anchor, lead_hours, priors
                )
            else:
                predicted = _predict_group(inference.history, handover, group, anchor, hour, dayofweek, priors)
        except Exception:
            logger.exception("XGBoost v003 batch failed for %d cells at %s; using profiles", len(group), anchor)
            predicted = {}
        for cell in group:
            speed = predicted.get(cell)
            if speed is None:
                out[cell] = _profile_or_default(inference.history, cell, hour, dayofweek, priors, inference)
                continue
            clipped = clip_speed(speed)
            out[cell] = CellSpeedEstimate(
                speed_kmh=clipped,
                reference_kmh=_reference(inference, cell, clipped, priors),
                source="xgboost",
            )
    return out


def _predict_group(
    history: TrafficHistoryStore,
    handover: HandoverTrafficOnlyModel,
    cells: list[str],
    anchor: pd.Timestamp,
    hour: int,
    dayofweek: int,
    priors: dict[str, CellPrior],
) -> dict[str, float | None]:
    frames: dict[str, pd.DataFrame] = {}
    for cell in cells:
        profile = history.profile_speed(cell, hour, dayofweek)
        if profile is None:
            prior = priors.get(cell)
            profile = prior.mean_kmh * time_of_day_factor(hour, dayofweek) if prior is not None else default_urban_speed(hour)
        frames[cell] = _history_frame(history, cell, anchor, profile)
    return handover.predict_many(frames, anchor, horizon=1)


def _predict_ahead(
    history: TrafficHistoryStore,
    handover: HandoverTrafficOnlyModel,
    cells: list[str],
    live_anchors: dict[str, pd.Timestamp],
    reference: pd.Timestamp,
    lead_hours: int,
    priors: dict[str, CellPrior],
) -> dict[str, float | None]:
    """Score ``reference`` = live anchor + lead from the live look-back carried forward."""
    frames: dict[str, pd.DataFrame] = {}
    for cell in cells:
        live = live_anchors[cell]
        profile = history.profile_speed(cell, int(live.hour), int(live.dayofweek))
        if profile is None:
            prior = priors.get(cell)
            factor = time_of_day_factor(int(live.hour), int(live.dayofweek))
            profile = prior.mean_kmh * factor if prior is not None else default_urban_speed(int(live.hour))
        frames[cell] = _carry_forward(history, cell, live, reference, profile)
    return handover.predict_many(frames, reference, horizon=1, lead_hours=lead_hours)


def _carry_forward(
    history: TrafficHistoryStore, cell: str, live: pd.Timestamp, reference: pd.Timestamp, live_speed: float
) -> pd.DataFrame:
    """Look-back up to ``live``, stored hours after it, and the live speed filling unobserved hours to ``reference``.

    The filler is the "current inertia" the model would otherwise see; the
    handover blends it toward the target hour before predicting.
    """
    base = _history_frame(history, cell, live, live_speed)
    stored = history.history(cell, before=reference + pd.Timedelta(hours=1))
    frame = base
    if len(stored):
        later = stored.loc[pd.DatetimeIndex(stored.index) > live, ["avg_speed", "vehicle_count"]]
        if len(later):
            frame = pd.concat([base, later.astype("float64")])
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    grid = pd.date_range(live, reference, freq="h")
    extended = frame.reindex(frame.index.union(grid))
    extended.loc[grid] = extended.loc[grid].ffill()
    return extended


def _history_frame(
    history: TrafficHistoryStore, cell: str, origin: pd.Timestamp, current_speed: float
) -> pd.DataFrame:
    """Stored look-back plus an observation at ``origin`` (profile fills a missing hour)."""
    past = history.history(cell, before=origin)
    past = past[["avg_speed", "vehicle_count"]] if len(past) else past
    stored = history.observation(cell, origin)
    if stored is not None:
        speed, vehicles = stored
    else:
        speed, vehicles = float(current_speed), math.nan
    current = pd.DataFrame({"avg_speed": [speed], "vehicle_count": [vehicles]}, index=[origin])
    return pd.concat([past.astype("float64"), current]) if len(past) else current


def _profile_or_default(
    history: TrafficHistoryStore,
    cell: str,
    hour: int,
    dayofweek: int,
    priors: dict[str, CellPrior],
    inference: TrafficInferenceService,
) -> CellSpeedEstimate:
    profile = history.profile_speed(cell, hour, dayofweek)
    prior = priors.get(cell)
    if profile is not None:
        speed = clip_speed(profile)
        return CellSpeedEstimate(speed, _reference(inference, cell, speed, priors), "profile")
    if prior is not None and math.isfinite(prior.mean_kmh) and prior.mean_kmh > 0:
        speed = clip_speed(prior.mean_kmh * time_of_day_factor(hour, dayofweek))
        return CellSpeedEstimate(speed, _reference(inference, cell, speed, priors), "profile")
    speed = clip_speed(default_urban_speed(hour))
    return CellSpeedEstimate(speed, _reference(inference, cell, speed, priors), "default")


def _reference(
    inference: TrafficInferenceService, cell: str, speed: float, priors: dict[str, CellPrior]
) -> float:
    free_flow = inference.history.free_flow_speed(cell, quantile=inference.settings.free_flow_speed_quantile)
    if free_flow is not None and free_flow > 0:
        return float(free_flow)
    prior = priors.get(cell)
    if prior is not None and math.isfinite(prior.p85_kmh) and prior.p85_kmh > 0:
        return float(prior.p85_kmh)
    return float(max(speed * 1.4, inference.settings.default_free_flow_speed_kmh))


def _read_priors(handover: HandoverTrafficOnlyModel) -> dict[str, CellPrior]:
    registry = getattr(handover, "registry_dir", None)
    if registry is None:
        return {}
    path = registry / CELL_ENCODING_FILENAME
    if not path.is_file():
        return {}
    frame = read_table(
        path,
        columns=["geohash", "cell_lat", "cell_lon", "cell_train_speed_mean", "cell_train_speed_p85"],
    )
    priors: dict[str, CellPrior] = {}
    for row in frame.itertuples(index=False):
        cell = str(row.geohash)
        if not handover.supports(cell):
            continue
        mean = float(row.cell_train_speed_mean)
        p85 = float(row.cell_train_speed_p85)
        if not math.isfinite(mean) or not math.isfinite(p85):
            continue
        priors[cell] = CellPrior(lat=float(row.cell_lat), lon=float(row.cell_lon), mean_kmh=mean, p85_kmh=p85)
    logger.info("Loaded %d XGBoost v003 cell priors for routing", len(priors))
    return priors
