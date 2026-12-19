"""Online inference: multi-horizon speed forecasts and SHAP explanations.

Training/serving parity
-----------------------
Features are produced by the *same* :class:`TrafficFeaturePipeline` used in
training. For each request a look-back window (``max(lag) + max(window) + 1``
hours) is assembled from the in-memory :class:`TrafficHistoryStore` plus the
request's current observation, and the pipeline is run on it; the row at
the forecast origin is fed to the model.

Gaps in the look-back are imputed causally (forward fill, then the current
observation for leading gaps). ``history_coverage`` in the response reports
the share of look-back hours backed by real observations.

Multi-horizon
-------------
Models are trained for t+1. Horizons > 1h are produced recursively: the
t+1 prediction is appended as the observation for t+1, features are rebuilt
and the model is applied again (vehicle counts follow a same-hour-yesterday
seasonal naive, weather comes from the request override or the provider).

Serving models
--------------
``best`` is the validation-selected tree model (also used for SHAP
explanations). ``ensemble`` blends RF/XGBoost/LSTM with the inverse-MAE
weights stored by the benchmark; it is applied at every recursive step, and
the look-back is extended so the LSTM gets a full window of feature rows.

Traffic-only fallback (no live weather)
---------------------------------------
Weather comes from the request override (``request``) or the live Open-Meteo
provider (``live``). If neither is available the request is routed, in order,
to:

1. the benchmark's ``no_weather`` (Experiment A) tree model / ensemble, run
   through the same recursive pipeline without weather;
2. the frozen ``xgb_v003_traffic_only`` handover model, for geohashes in its
   cell inventory (direct +1/+3/+6h boosters, raw NaN history, no imputation);
3. the weather model with climatological default weather (``default``).

Corridor ids (``D100_KARTAL_D1``, ``TEM_MAHMUTBEY``, …) are resolved to those
geohash cells and always served by the handover model when it is loaded: each
cell is predicted on its own history and the horizons are aggregated with a
vehicle-count-weighted mean (equal mean if counts are missing). A 6-character
geohash bypasses the catalog. ``/explain`` averages the cells' TreeSHAP
contributions with the same weights.

Without any benchmark artifacts the handover model is the only serving model
(``best``), so the API stays usable with the traffic-only baseline alone.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from app.core.config import Settings
from app.models.ensemble import WeightedEnsembleModel
from app.models.explainer import ContributionFormatter, ExplanationResponse, TrafficXAIExplainer
from app.models.handover import (
    HandoverContribution,
    HandoverPredictionError,
    HandoverTrafficOnlyModel,
    load_handover_model,
)
from app.pipeline.feature_engineering import (
    LOCATION_COL,
    TIMESTAMP_COL,
    WEATHER_PREFIX,
    TrafficFeaturePipeline,
)
from app.schemas.traffic import (
    HorizonPrediction,
    Language,
    PredictionRequest,
    PredictionResponse,
    ServingModel,
    Trend,
    WeatherSource,
    XAIExplainResponse,
    XAIFactor,
)
from app.services.corridors import CorridorCatalog, weighted_mean
from app.services.artifacts import (
    ENSEMBLE_DISPLAY_NAME,
    TRAFFIC_ONLY_SUFFIX,
    TRAFFIC_ONLY_VARIANT,
    ModelNotAvailableError,
    TreeModel,
    load_serving_ensemble,
    load_serving_model,
    load_traffic_only_model,
)
from app.services.weather import (
    DEFAULT_WEATHER,
    OpenMeteoForecastProvider,
    StaticWeatherProvider,
    WeatherProvider,
    constant_weather_frame,
)

logger = logging.getLogger(__name__)

VALUE_COLUMNS: Final[tuple[str, ...]] = ("avg_speed", "min_speed", "max_speed", "vehicle_count")
ONE_HOUR: Final[pd.Timedelta] = pd.Timedelta(hours=1)
MIN_FREE_FLOW_POINTS: Final[int] = 24
EXPLAINER_MAX_FACTORS: Final[int] = 10
LIVE_WEATHER_SOURCES: Final[frozenset[str]] = frozenset({"request", "live"})
ServingPath = Literal["weather", "traffic_only", "handover"]
IBB_COLUMN_ALIASES: Final[Mapping[str, str]] = {
    "DATE_TIME": "timestamp",
    "LATITUDE": "latitude",
    "LONGITUDE": "longitude",
    "GEOHASH": "geohash",
    "MINIMUM_SPEED": "min_speed",
    "MAXIMUM_SPEED": "max_speed",
    "AVERAGE_SPEED": "avg_speed",
    "NUMBER_OF_VEHICLES": "vehicle_count",
}
STATUS_LEVELS: Final[tuple[tuple[float, Mapping[Language, str]], ...]] = (
    (25.0, {"tr": "Akıcı Trafik", "en": "Free Flow"}),
    (50.0, {"tr": "Orta Yoğunluk", "en": "Moderate Traffic"}),
    (75.0, {"tr": "Yoğun Trafik", "en": "Heavy Traffic"}),
    (math.inf, {"tr": "Çok Yoğun Trafik", "en": "Severe Congestion"}),
)


def congestion_percent(speed: float, reference_speed: float) -> float:
    """``clip(1 - speed / reference, 0, 1) × 100``."""
    if reference_speed <= 0:
        return 0.0
    return float(np.clip(1.0 - speed / reference_speed, 0.0, 1.0) * 100.0)


def congestion_status(congestion: float, language: Language = "tr") -> str:
    return next(labels[language] for upper, labels in STATUS_LEVELS if congestion < upper)


def _within_history_window(raw: pd.DataFrame, max_hours: int) -> pd.DataFrame:
    """Drop rows older than each location's retained window before the costly preparation.

    :meth:`TrafficHistoryStore.from_frame` keeps only the last ``max_hours`` per
    location; preparing a whole month first (a per-group Python aggregation) made
    startup take minutes. This is a superset of what it keeps (one spare hour, and
    unparseable stamps pass through to be dropped by the pipeline), so the
    retained history is unchanged.
    """
    key = LOCATION_COL if LOCATION_COL in raw.columns else "geohash"
    if TIMESTAMP_COL not in raw.columns or key not in raw.columns or raw.empty:
        return raw
    try:
        stamps = pd.to_datetime(raw[TIMESTAMP_COL], errors="coerce")
        if getattr(stamps.dt, "tz", None) is not None:
            stamps = stamps.dt.tz_convert("UTC").dt.tz_localize(None)
    except (TypeError, ValueError):  # mixed offsets etc.: let the pipeline handle the full frame
        return raw
    latest = stamps.groupby(raw[key].astype(str)).transform("max")
    keep = stamps.isna() | (stamps > latest - pd.Timedelta(hours=max_hours + 1))
    return raw.loc[keep]


# ---------------------------------------------------------------------- #
# History store
# ---------------------------------------------------------------------- #
class TrafficHistoryStore:
    """Recent hourly traffic per location (read-only at request time)."""

    def __init__(
        self,
        frames: Mapping[str, pd.DataFrame] | None = None,
        coordinates: Mapping[str, tuple[float, float]] | None = None,
    ) -> None:
        self._frames: dict[str, pd.DataFrame] = dict(frames or {})
        self._coordinates: dict[str, tuple[float, float]] = dict(coordinates or {})

    @classmethod
    def from_frame(
        cls, raw: pd.DataFrame, pipeline: TrafficFeaturePipeline, max_hours: int
    ) -> TrafficHistoryStore:
        """Build from raw IBB rows (schema names or original IBB upper-case headers)."""
        renamed = raw.rename(columns={k: v for k, v in IBB_COLUMN_ALIASES.items() if k in raw.columns})
        prepared = pipeline.prepare_traffic(_within_history_window(renamed, max_hours))
        frames: dict[str, pd.DataFrame] = {}
        coords: dict[str, tuple[float, float]] = {}
        for location, group in prepared.groupby(LOCATION_COL, sort=False):
            group = group.sort_values(TIMESTAMP_COL)
            cutoff = group[TIMESTAMP_COL].max() - pd.Timedelta(hours=max_hours)
            recent = group.loc[group[TIMESTAMP_COL] > cutoff]
            frames[str(location)] = recent.set_index(TIMESTAMP_COL)[list(VALUE_COLUMNS)].astype("float64")
            coords[str(location)] = (float(recent["latitude"].iloc[-1]), float(recent["longitude"].iloc[-1]))
        logger.info("Traffic history loaded for %d locations", len(frames))
        return cls(frames, coords)

    @classmethod
    def from_csv(cls, path: Path, pipeline: TrafficFeaturePipeline, max_hours: int) -> TrafficHistoryStore:
        if not path.is_file():
            logger.warning("No traffic history at %s; predictions will use imputed look-back", path)
            return cls()
        return cls.from_frame(pd.read_csv(path), pipeline, max_hours)

    def locations(self) -> list[str]:
        return sorted(self._frames)

    def history(self, location_id: str, *, before: pd.Timestamp) -> pd.DataFrame:
        """Observations strictly before ``before`` (empty frame if unknown)."""
        frame = self._frames.get(location_id)
        if frame is None:
            return pd.DataFrame(columns=list(VALUE_COLUMNS), dtype="float64")
        return frame.loc[frame.index < before]

    def coordinates(self, location_id: str) -> tuple[float, float] | None:
        return self._coordinates.get(location_id)

    def observation(self, location_id: str, at: pd.Timestamp) -> tuple[float, float] | None:
        """``(avg_speed, vehicle_count)`` at ``at``, or ``None`` when that hour was not stored."""
        frame = self._frames.get(location_id)
        if frame is None or at not in frame.index:
            return None
        speed = float(frame.at[at, "avg_speed"])
        if not math.isfinite(speed):
            return None
        vehicles = float(frame.at[at, "vehicle_count"])
        return speed, vehicles

    def free_flow_speed(self, location_id: str, *, quantile: float) -> float | None:
        frame = self._frames.get(location_id)
        if frame is None:
            return None
        speeds = frame["avg_speed"].dropna()
        if len(speeds) < MIN_FREE_FLOW_POINTS:
            return None
        value = float(speeds.quantile(quantile))
        return value if value > 0 else None

    def profile_speed(self, location_id: str, hour: int, dayofweek: int) -> float | None:
        """Mean observed speed for this hour and weekday, then this hour, then any hour."""
        frame = self._frames.get(location_id)
        if frame is None or frame.empty:
            return None
        speeds = frame["avg_speed"]
        index = frame.index
        exact = speeds[(index.hour == hour) & (index.dayofweek == dayofweek)].dropna()
        if len(exact):
            return float(exact.mean())
        hourly = speeds[index.hour == hour].dropna()
        if len(hourly):
            return float(hourly.mean())
        known = speeds.dropna()
        return float(known.mean()) if len(known) else None

    def seasonal_anchor(self, location_id: str, hour: int, dayofweek: int) -> pd.Timestamp | None:
        """Latest stored hour with the same clock hour and weekday (else the same hour).

        Routing uses this as the XGBoost reference hour when the live hour is not
        in the retained history, so calendar features still match the departure
        and the 168 h look-back is real observations.
        """
        frame = self._frames.get(location_id)
        if frame is None or frame.empty:
            return None
        index = frame.index
        valid = frame["avg_speed"].notna()
        exact = valid & (index.hour == hour) & (index.dayofweek == dayofweek)
        chosen = index[exact] if exact.any() else index[valid & (index.hour == hour)]
        if len(chosen) == 0:
            return None
        return pd.Timestamp(chosen.max()).floor("h")

    def __len__(self) -> int:
        return len(self._frames)


@dataclass(frozen=True, slots=True)
class _Lookback:
    frame: pd.DataFrame
    coverage: float
    latitude: float
    longitude: float


# ---------------------------------------------------------------------- #
# Inference service
# ---------------------------------------------------------------------- #
class TrafficInferenceService:
    """Serves forecasts from the best tree model or the weighted ensemble, and tree SHAP explanations.

    Args:
        model: Fitted RF/XGBoost model (``best`` serving model and explainer);
            ``None`` serves the handover model only.
        model_name: Display name (e.g. ``"XGBoost"``).
        settings: Application settings.
        history: Recent traffic history.
        weather_provider: Weather source used when a request has no override.
        pipeline: Feature pipeline; must be able to produce every model feature.
        ensemble: Optional weighted ensemble; dropped if its features cannot be produced.
        default_model: Model used when a request does not choose one; falls back
            to ``"best"`` if the ensemble is unavailable.
        traffic_only_model / traffic_only_name / traffic_only_ensemble:
            Experiment A (``no_weather``) artifacts used without live weather.
        handover: Frozen ``xgb_v003_traffic_only`` model (geohash cells only).
    """

    def __init__(
        self,
        model: TreeModel | None,
        *,
        model_name: str | None = None,
        settings: Settings,
        history: TrafficHistoryStore,
        weather_provider: WeatherProvider,
        pipeline: TrafficFeaturePipeline | None = None,
        ensemble: WeightedEnsembleModel | None = None,
        default_model: ServingModel = "best",
        traffic_only_model: TreeModel | None = None,
        traffic_only_name: str | None = None,
        traffic_only_ensemble: WeightedEnsembleModel | None = None,
        handover: HandoverTrafficOnlyModel | None = None,
    ) -> None:
        if model is None and handover is None:
            raise ModelNotAvailableError(
                "no serving model: neither a benchmark tree model nor the xgb_v003 handover registry is available"
            )
        self.model = model
        self.handover = handover
        self.model_name = model_name or (handover.display_name if model is None and handover else "Model")
        self.settings = settings
        self.history = history
        self.corridors = CorridorCatalog.from_settings(settings)
        self.weather_provider = weather_provider
        self.pipeline = pipeline or TrafficFeaturePipeline(settings)
        producible = set(self.pipeline.full_feature_names())
        if model is not None:
            missing = sorted(set(model.feature_names_) - producible)
            if missing:
                raise ModelNotAvailableError(f"serving pipeline cannot produce model features {missing[:5]}")
        else:
            ensemble = None

        if ensemble is not None:
            missing = sorted(set(ensemble.feature_names_) - producible)
            if missing:
                logger.warning("Ensemble disabled: serving pipeline cannot produce features %s", missing[:5])
                ensemble = None
        self.ensemble = ensemble
        if default_model == "ensemble" and ensemble is None:
            logger.warning("Ensemble requested as default serving model but unavailable; serving %s", self.model_name)
            default_model = "best"
        self.default_model: ServingModel = default_model

        no_weather = set(self.pipeline.no_weather_feature_names())
        if traffic_only_model is not None and set(traffic_only_model.feature_names_) - no_weather:
            logger.warning("Traffic-only model disabled: its features are not weather-free/producible")
            traffic_only_model = None
        if traffic_only_ensemble is not None and (
            traffic_only_model is None or set(traffic_only_ensemble.feature_names_) - no_weather
        ):
            traffic_only_ensemble = None
        self.traffic_only_model = traffic_only_model
        self.traffic_only_name = traffic_only_name or f"{self.model_name}{TRAFFIC_ONLY_SUFFIX}"
        self.traffic_only_ensemble = traffic_only_ensemble

        self.horizons = tuple(settings.prediction_horizons_hours)
        sequence_extra = max(
            [e.sequence_length - 1 for e in (ensemble, traffic_only_ensemble) if e is not None], default=0
        )
        self.lookback_hours = (
            max(self.pipeline.lag_hours) + max(self.pipeline.rolling_windows) + 1 + sequence_extra
        )
        self._tz = ZoneInfo(settings.timezone)
        self._explainers: dict[tuple[ServingPath, Language], TrafficXAIExplainer | ContributionFormatter] = {}
        self._explainer_lock = threading.Lock()

    @classmethod
    def from_settings(
        cls, settings: Settings, *, weather_provider: WeatherProvider | None = None
    ) -> TrafficInferenceService:
        """Load benchmark models, the handover model, history CSV and weather provider from settings."""
        handover = load_handover_model(settings.handover_model_dir) if settings.handover_model_enabled else None
        try:
            model, name = load_serving_model(settings)
        except ModelNotAvailableError as exc:
            if handover is None:
                raise
            logger.warning("%s; serving the traffic-only handover model %s only", exc, handover.display_name)
            model, name = None, None
        except Exception as exc:  # noqa: BLE001 — sklearn DLL / App Control must not block handover
            if handover is None:
                raise
            logger.warning(
                "Benchmark tree model failed (%s: %s); serving handover %s only",
                type(exc).__name__,
                exc,
                handover.display_name,
            )
            model, name = None, None

        ensemble = traffic_only = traffic_only_ensemble = None
        if model is not None:
            try:
                ensemble = load_serving_ensemble(settings)
                traffic_only = load_traffic_only_model(settings)
                if traffic_only is not None:
                    traffic_only_ensemble = load_serving_ensemble(settings, variant=TRAFFIC_ONLY_VARIANT)
            except Exception as exc:  # noqa: BLE001 — optional extras; standalone/handover keep serving
                logger.warning("Optional ensemble/traffic-only load skipped: %s", exc)
        if handover is not None and settings.handover_preload:
            threading.Thread(target=_warm_up, args=(handover,), name="handover-warm-up", daemon=True).start()

        pipeline = TrafficFeaturePipeline(settings)
        history = TrafficHistoryStore.from_csv(settings.ibb_traffic_path, pipeline, settings.traffic_history_hours)
        provider = weather_provider or (
            OpenMeteoForecastProvider(settings) if settings.serving_use_live_weather else StaticWeatherProvider()
        )
        return cls(
            model, model_name=name, settings=settings, history=history,
            weather_provider=provider, pipeline=pipeline,
            ensemble=ensemble, default_model=settings.serving_model,
            traffic_only_model=None if traffic_only is None else traffic_only[0],
            traffic_only_name=None if traffic_only is None else traffic_only[1],
            traffic_only_ensemble=traffic_only_ensemble,
            handover=handover,
        )

    @property
    def available_models(self) -> tuple[ServingModel, ...]:
        return ("best", "ensemble") if self.ensemble is not None else ("best",)

    def display_name(self, choice: ServingModel, path: ServingPath = "weather") -> str:
        if path == "handover" or self.model is None:
            assert self.handover is not None
            return self.handover.display_name
        if path == "traffic_only":
            if choice == "ensemble" and self.traffic_only_ensemble is not None:
                return f"{ENSEMBLE_DISPLAY_NAME}{TRAFFIC_ONLY_SUFFIX}"
            return self.traffic_only_name
        return ENSEMBLE_DISPLAY_NAME if choice == "ensemble" else self.model_name

    def traffic_only_status(self) -> dict[str, object]:
        """Fallback components for ``/health``."""
        return {
            "fallback_enabled": self.settings.serving_traffic_only_fallback,
            "benchmark_model": None if self.traffic_only_model is None else self.traffic_only_name,
            "benchmark_ensemble": self.traffic_only_ensemble is not None,
            "handover": None
            if self.handover is None
            else {
                "model_version": self.handover.contract.model,
                "loaded": self.handover.is_loaded,
                "cells": self.handover.registry_info["n_cells"],
                "features": self.handover.contract.n_features,
            },
        }

    # ------------------------------------------------------------------ #
    # Public async API
    # ------------------------------------------------------------------ #
    async def forecast(self, request: PredictionRequest, *, model: ServingModel | None = None) -> PredictionResponse:
        """Multi-horizon forecast with ``model`` (defaults to :attr:`default_model`).

        Raises:
            ModelNotAvailableError: If the ensemble is requested but not loaded.
        """
        choice = model or self.default_model
        if choice == "ensemble" and self.ensemble is None and not self._servable_corridor(request.location_id):
            raise ModelNotAvailableError("ensemble model is not available; re-run the benchmark with ensemble=True")
        origin = self._origin(request)
        weather, source = await self._weather(request, origin)
        path = self._route(request.location_id, choice, source)
        return await asyncio.to_thread(self._forecast_sync, request, origin, weather, source, choice, path)

    async def explain(self, request: PredictionRequest, *, top_k: int = 4) -> XAIExplainResponse:
        origin = self._origin(request)
        weather, source = await self._weather(request, origin)
        path = self._route(request.location_id, "best", source)
        return await asyncio.to_thread(self._explain_sync, request, origin, weather, top_k, path)

    async def aclose(self) -> None:
        await self.weather_provider.aclose()

    # ------------------------------------------------------------------ #
    # Sync workers (run in a thread)
    # ------------------------------------------------------------------ #
    def _forecast_sync(
        self,
        request: PredictionRequest,
        origin: pd.Timestamp,
        weather: pd.DataFrame,
        source: WeatherSource,
        choice: ServingModel,
        path: ServingPath,
    ) -> PredictionResponse:
        if path == "handover":
            try:
                predictions, coverage = self._handover_forecast(request, origin)
            except HandoverPredictionError as exc:
                if self.model is None:
                    raise ValueError(f"xgb_v003 cannot forecast '{request.location_id}': {exc}") from exc
                logger.info("Handover refused %s (%s); using the weather model", request.location_id, exc.status)
                path = "weather"
        if path != "handover":
            lookback = self._lookback(request, origin)
            if path == "traffic_only":
                ensemble = self.traffic_only_ensemble if choice == "ensemble" else None
                tree = self.traffic_only_model
                weather_frame: pd.DataFrame | None = None
            else:
                ensemble = self.ensemble if choice == "ensemble" else None
                tree = self.model
                weather_frame = weather
            assert tree is not None
            predict_latest: Callable[[pd.DataFrame], float] = (
                ensemble.predict_latest
                if ensemble is not None
                else lambda built: float(tree.predict(self._last_row_features(built, tree))[0])
            )
            predictions = self._recursive_forecast(
                request, origin, lookback, weather_frame, predict_latest, self.display_name(choice, path)
            )
            coverage = lookback.coverage

        reference = self._reference_speed(request.location_id)

        horizon_items = []
        for h in self.horizons:
            congestion = congestion_percent(predictions[h], reference)
            horizon_items.append(
                HorizonPrediction(
                    horizon=f"{h}h",
                    predicted_speed=round(predictions[h], 1),
                    congestion_index=round(congestion, 1),
                    status=congestion_status(congestion, request.language),
                )
            )

        return PredictionResponse(
            location_id=request.location_id,
            timestamp=origin.to_pydatetime(),
            current_speed=round(request.current_speed, 1),
            reference_speed=round(reference, 1),
            predictions=horizon_items,
            trend=self._trend(request.current_speed, predictions[max(self.horizons)]),
            model_name=self.display_name(choice, path),
            history_coverage=round(min(max(coverage, 0.0), 1.0), 3),
            weather_source="none" if path != "weather" else source,
            traffic_only_fallback=path != "weather",
        )

    def _explain_sync(
        self, request: PredictionRequest, origin: pd.Timestamp, weather: pd.DataFrame, top_k: int, path: ServingPath
    ) -> XAIExplainResponse:
        explanation: ExplanationResponse | None = None
        if path == "handover":
            assert self.handover is not None
            try:
                contrib = self._handover_contributions(request, origin)
            except HandoverPredictionError as exc:
                if self.model is None:
                    raise ValueError(f"xgb_v003 cannot explain '{request.location_id}': {exc}") from exc
                path = "weather"
            else:
                formatter = self._explainer(request.language, path, contrib.feature_names)
                explanation = formatter.format(
                    contrib.contributions, base_value=contrib.base_value, prediction=contrib.prediction
                )
        if explanation is None:
            tree = self.traffic_only_model if path == "traffic_only" else self.model
            assert tree is not None
            lookback = self._lookback(request, origin)
            built = self._built_until(
                lookback.frame, None if path == "traffic_only" else weather, origin, request.location_id, lookback
            )
            explainer = self._explainer(request.language, path)
            assert isinstance(explainer, TrafficXAIExplainer)
            explanation = explainer.explain_instance(self._last_row_features(built, tree))
        return XAIExplainResponse(
            location_id=request.location_id,
            base_value=explanation.base_value,
            predicted_speed=max(0.0, explanation.prediction),
            top_factors=[
                XAIFactor(factor=f.feature, impact=f.impact, direction=f.direction)
                for f in explanation.factors[:top_k]
            ],
            summary_text=explanation.summary,
            model_name=self.display_name("best", path),
            traffic_only_fallback=path != "weather",
        )

    def _recursive_forecast(
        self,
        request: PredictionRequest,
        origin: pd.Timestamp,
        lookback: _Lookback,
        weather: pd.DataFrame | None,
        predict_latest: Callable[[pd.DataFrame], float],
        label: str,
    ) -> dict[int, float]:
        """t+1 model applied recursively up to the largest horizon (see module docstring)."""
        frame = lookback.frame.copy()
        half_range = self._half_range(frame)
        predictions: dict[int, float] = {}
        for step in range(1, max(self.horizons) + 1):
            step_origin = origin + (step - 1) * ONE_HOUR
            built = self._built_until(frame, weather, step_origin, request.location_id, lookback)
            raw = predict_latest(built)
            if not math.isfinite(raw):
                raise RuntimeError(f"{label} produced a non-finite forecast at {step_origin}")
            speed = max(0.0, raw)
            predictions[step] = speed

            next_ts = step_origin + ONE_HOUR
            seasonal_ts = next_ts - pd.Timedelta(hours=24)
            vehicles = (
                frame.at[seasonal_ts, "vehicle_count"]
                if seasonal_ts in frame.index
                else frame["vehicle_count"].iloc[-1]
            )
            frame.loc[next_ts] = [speed, max(0.0, speed - half_range), speed + half_range, vehicles]
        return predictions

    def _handover_history(
        self, location_id: str, request: PredictionRequest, origin: pd.Timestamp, *, prefer_stored: bool
    ) -> pd.DataFrame:
        """Raw history for one geohash plus the observation at ``origin``.

        A direct geohash uses the request's current speed. A corridor cell uses
        that cell's stored hour when the history has it, and the request only
        to fill a missing hour (so one corridor speed can still cold-start).
        """
        past = self.history.history(location_id, before=origin)[["avg_speed", "vehicle_count"]]
        stored = self.history.observation(location_id, origin) if prefer_stored else None
        if stored is not None:
            speed, vehicles = stored
        else:
            speed = float(request.current_speed)
            vehicles = math.nan if request.vehicle_count is None else float(request.vehicle_count)
        current = pd.DataFrame({"avg_speed": [speed], "vehicle_count": [vehicles]}, index=[origin])
        return pd.concat([past.astype("float64"), current]) if len(past) else current

    def _handover_cells(self, location_id: str) -> tuple[str, ...] | None:
        """Corridor cells eligible for v003, or ``None`` when ``location_id`` is not a corridor."""
        resolution = self.corridors.resolve(location_id)
        if resolution.kind != "corridor" or self.handover is None:
            return None
        return tuple(cell for cell in resolution.cells if self.handover.supports(cell))

    def _servable_corridor(self, location_id: str) -> bool:
        cells = self._handover_cells(location_id)
        return cells is not None and len(cells) > 0

    def _handover_forecast(self, request: PredictionRequest, origin: pd.Timestamp) -> tuple[dict[int, float], float]:
        assert self.handover is not None
        cells = self._handover_cells(request.location_id)
        if cells is None:
            return self._one_cell_forecast(request.location_id, request, origin, prefer_stored=False)
        if not cells:
            raise HandoverPredictionError(
                "error/unknown_cell",
                f"corridor '{request.location_id}' has no eligible xgb_v003 geohash",
            )
        logger.info("Corridor %s → %s", request.location_id, ", ".join(cells))
        return self._aggregate_cells(cells, request, origin)

    def _one_cell_forecast(
        self, geohash: str, request: PredictionRequest, origin: pd.Timestamp, *, prefer_stored: bool
    ) -> tuple[dict[int, float], float]:
        assert self.handover is not None
        if not self.handover.supports(geohash):
            raise HandoverPredictionError(
                "error/unknown_cell", f"'{geohash}' is not an eligible xgb_v003 geohash cell"
            )
        records = self.handover.predict(
            geohash,
            self._handover_history(geohash, request, origin, prefer_stored=prefer_stored),
            origin,
            horizons=self.horizons,
            diurnal_blend=self.settings.diurnal_blend_corridors,
        )
        predictions = {h: max(0.0, float(records[h]["pred_speed_kmh"])) for h in self.horizons}
        coverage = float(records[self.horizons[0]].get("history_coverage_168h") or 0.0)
        return predictions, coverage

    def _aggregate_cells(
        self, cells: tuple[str, ...], request: PredictionRequest, origin: pd.Timestamp
    ) -> tuple[dict[int, float], float]:
        """Vehicle-weighted mean of per-cell v003 forecasts (equal weights if counts are missing)."""
        forecasts: list[dict[int, float]] = []
        coverages: list[float] = []
        weights: list[float] = []
        errors: list[HandoverPredictionError] = []
        for cell in cells:
            try:
                predicted, coverage = self._one_cell_forecast(cell, request, origin, prefer_stored=True)
            except HandoverPredictionError as exc:
                errors.append(exc)
                logger.info("Skipping corridor cell %s: %s", cell, exc.status)
                continue
            history = self._handover_history(cell, request, origin, prefer_stored=True)
            vehicles = float(history["vehicle_count"].iloc[-1])
            forecasts.append(predicted)
            coverages.append(coverage)
            weights.append(vehicles if math.isfinite(vehicles) and vehicles > 0 else 1.0)
        if not forecasts:
            detail = errors[-1] if errors else HandoverPredictionError("error/unknown_cell", "no corridor cell could be scored")
            raise detail
        predictions = {
            h: max(0.0, weighted_mean([item[h] for item in forecasts], weights)) for h in self.horizons
        }
        return predictions, weighted_mean(coverages, weights)

    def _handover_contributions(self, request: PredictionRequest, origin: pd.Timestamp) -> HandoverContribution:
        """TreeSHAP for one geohash, or the weighted mean of a corridor's cells."""
        assert self.handover is not None
        cells = self._handover_cells(request.location_id)
        targets = (request.location_id,) if cells is None else cells
        prefer_stored = cells is not None
        if cells is not None and not cells:
            raise HandoverPredictionError(
                "error/unknown_cell", f"corridor '{request.location_id}' has no eligible xgb_v003 geohash"
            )
        parts: list[HandoverContribution] = []
        weights: list[float] = []
        errors: list[HandoverPredictionError] = []
        for cell in targets:
            history = self._handover_history(cell, request, origin, prefer_stored=prefer_stored)
            try:
                parts.append(
                    self.handover.contributions(
                        cell, history, origin, horizon=1, diurnal_blend=self.settings.diurnal_blend_corridors
                    )
                )
            except HandoverPredictionError as exc:
                if cells is None:
                    raise
                errors.append(exc)
                logger.info("Skipping corridor cell %s for explain: %s", cell, exc.status)
                continue
            vehicles = float(history["vehicle_count"].iloc[-1])
            weights.append(vehicles if math.isfinite(vehicles) and vehicles > 0 else 1.0)
        if not parts:
            raise errors[-1] if errors else HandoverPredictionError("error/unknown_cell", "no corridor cell to explain")
        if len(parts) == 1:
            return parts[0]
        total = sum(weights)
        shares = [w / total for w in weights]
        blended = sum(share * part.contributions for share, part in zip(shares, parts))
        return HandoverContribution(
            feature_names=parts[0].feature_names,
            contributions=np.asarray(blended, dtype=np.float64),
            base_value=sum(share * part.base_value for share, part in zip(shares, parts)),
            prediction=sum(share * part.prediction for share, part in zip(shares, parts)),
        )

    def _reference_speed(self, location_id: str) -> float:
        cells = self._handover_cells(location_id)
        ids = cells if cells else (location_id,)
        values = [
            speed
            for cell in ids
            if (speed := self.history.free_flow_speed(cell, quantile=self.settings.free_flow_speed_quantile))
        ]
        if values:
            return float(np.mean(values))
        return self.settings.default_free_flow_speed_kmh

    def _route(self, location_id: str, choice: ServingModel, source: WeatherSource) -> ServingPath:
        """Serving path: weather model, Experiment-A benchmark model, or the frozen handover model.

        A known corridor is served by ``xgb_v003`` whenever that model is loaded,
        including when the client also sent a weather override (v003 has no weather inputs).
        """
        if self._servable_corridor(location_id):
            return "handover"
        if self.model is None:
            return "handover"
        weather_model = self.ensemble if choice == "ensemble" and self.ensemble is not None else self.model
        uses_weather = any(f.startswith(WEATHER_PREFIX) for f in weather_model.feature_names_)
        if source in LIVE_WEATHER_SOURCES or not uses_weather or not self.settings.serving_traffic_only_fallback:
            return "weather"
        if self.traffic_only_model is not None:
            return "traffic_only"
        if (
            self.handover is not None
            and self.handover.supports(location_id)
            and set(self.horizons) <= set(self.handover.horizons)
        ):
            return "handover"
        logger.info("No traffic-only model for %s; using default weather", location_id)
        return "weather"

    # ------------------------------------------------------------------ #
    # Feature assembly
    # ------------------------------------------------------------------ #
    def _origin(self, request: PredictionRequest) -> pd.Timestamp:
        moment = request.timestamp or datetime.now(self._tz)
        ts = pd.Timestamp(moment)
        if ts.tzinfo is not None:
            ts = ts.tz_convert(self._tz).tz_localize(None)
        return ts.floor("h")

    async def _weather(self, request: PredictionRequest, origin: pd.Timestamp) -> tuple[pd.DataFrame, WeatherSource]:
        """Weather frame and its source: ``request`` override, ``live`` provider data or ``default`` constants."""
        start = origin - (self.lookback_hours + 1) * ONE_HOUR
        end = origin + (max(self.horizons) + 1) * ONE_HOUR
        if request.weather is not None:
            values = request.weather.model_dump()
            frame = constant_weather_frame(
                start,
                end,
                {
                    k: float(values[k]) if values.get(k) is not None else DEFAULT_WEATHER.get(k, 0.0)
                    for k in self.settings.weather_hourly_variables
                },
            )
            return frame, "request"
        if self.model is None:
            return constant_weather_frame(start, end, {}), "none"
        live_hourly = getattr(self.weather_provider, "live_hourly", None)
        if live_hourly is not None:
            live = await live_hourly(start, end)
            if live is not None:
                return live, "live"
        return await self.weather_provider.hourly(start, end), "default"

    def _lookback(self, request: PredictionRequest, origin: pd.Timestamp) -> _Lookback:
        grid = pd.date_range(origin - self.lookback_hours * ONE_HOUR, origin - ONE_HOUR, freq="h")
        past = self.history.history(request.location_id, before=origin)
        frame = past.reindex(grid).astype("float64")
        frame.index.name = None
        coverage = float(frame["avg_speed"].notna().mean()) if len(frame) else 0.0

        half_range = self._half_range(past)
        known_vehicles = past["vehicle_count"].dropna()
        vehicles = (
            request.vehicle_count
            if request.vehicle_count is not None
            else (float(known_vehicles.iloc[-1]) if len(known_vehicles) else math.nan)
        )
        speed = request.current_speed
        frame.loc[origin] = [speed, max(0.0, speed - half_range), speed + half_range, vehicles]
        frame = frame.sort_index().ffill().bfill()
        frame["vehicle_count"] = frame["vehicle_count"].fillna(0.0)

        lat, lon = self.history.coordinates(request.location_id) or (
            self.settings.default_latitude,
            self.settings.default_longitude,
        )
        return _Lookback(frame=frame, coverage=coverage, latitude=lat, longitude=lon)

    def _built_until(
        self,
        frame: pd.DataFrame,
        weather: pd.DataFrame | None,
        origin: pd.Timestamp,
        location_id: str,
        lookback: _Lookback,
    ) -> pd.DataFrame:
        """Engineered rows (features + ``location_id``/``timestamp``) up to ``origin``; no weather → traffic-only."""
        traffic = frame.loc[frame.index <= origin].rename_axis(TIMESTAMP_COL).reset_index()
        traffic[LOCATION_COL] = location_id
        traffic["latitude"] = lookback.latitude
        traffic["longitude"] = lookback.longitude
        built = self.pipeline.build(traffic, weather)
        built = built.loc[built[TIMESTAMP_COL] <= origin].sort_values(TIMESTAMP_COL).reset_index(drop=True)
        if built.empty or built[TIMESTAMP_COL].iloc[-1] != origin:
            raise RuntimeError(f"feature row for {origin} could not be built")
        return built

    @staticmethod
    def _last_row_features(built: pd.DataFrame, model: TreeModel) -> pd.DataFrame:
        return built[model.feature_names_].astype("float64").iloc[[-1]]

    def _explainer(
        self, language: Language, path: ServingPath = "weather", feature_names: tuple[str, ...] | None = None
    ) -> TrafficXAIExplainer | ContributionFormatter:
        """Cached explainer per serving path (TreeSHAP) or formatter for precomputed handover SHAP."""
        key = (path, language)
        with self._explainer_lock:
            if key not in self._explainers:
                if path == "handover":
                    assert feature_names is not None
                    self._explainers[key] = ContributionFormatter(
                        list(feature_names), language=language, top_k=EXPLAINER_MAX_FACTORS
                    )
                else:
                    tree = self.traffic_only_model if path == "traffic_only" else self.model
                    assert tree is not None
                    self._explainers[key] = TrafficXAIExplainer(
                        tree, language=language, top_k=EXPLAINER_MAX_FACTORS
                    )
            return self._explainers[key]

    def _trend(self, current: float, final: float) -> Trend:
        change_pct = 100.0 * (final - current) / max(current, 1.0)
        if change_pct > self.settings.trend_threshold_pct:
            return "improving"
        if change_pct < -self.settings.trend_threshold_pct:
            return "worsening"
        return "stable"

    @staticmethod
    def _half_range(frame: pd.DataFrame) -> float:
        if frame.empty:
            return 0.0
        spread = (frame["max_speed"] - frame["min_speed"]).dropna()
        return float(max(spread.iloc[-1], 0.0) / 2.0) if len(spread) else 0.0


def _warm_up(handover: HandoverTrafficOnlyModel) -> None:
    try:
        handover.warm_up()
    except Exception:  # noqa: BLE001 - background preload; requests retry the load
        logger.exception("Background load of the handover model failed")
