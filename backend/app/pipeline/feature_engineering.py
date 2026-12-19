"""Leakage-safe feature engineering for t+h hourly average-speed forecasting.

Time semantics
--------------
Every output row is anchored at a *forecast origin* ``timestamp = t`` for one
location. The IBB record for hour ``t`` is assumed to be fully observed when
the forecast is issued, and the target is ``avg_speed`` at ``t + h``
(``h = settings.forecast_horizon_hours``, default 1).

Feature groups and their information sets:

* **Current traffic**: values observed at ``t``.
* **Lags**: value at exactly ``t - k`` hours for ``k`` in ``lag_hours``. Each
  location is reindexed onto a complete hourly grid first, so ``shift(k)``
  always means *k hours* even when raw records are missing.
* **Rolling stats**: mean/std over ``[t - w, t - 1]``, i.e. strictly past
  points (the series is shifted by one hour before rolling).
* **Calendar**: deterministic attributes of the *target* hour ``t + h``
  (hour, weekday, month, weekend, Turkish public holiday, working-day rush
  hour, sin/cos encodings).
* **Weather** (Experiment B): ``temperature_2m``, ``precipitation``, ``rain``,
  ``weather_code`` and ``wind_speed_10m`` observed at ``t``, a 3h trailing
  precipitation sum ending at ``t``, ``weather_is_raining`` (precipitation at
  ``t`` **>=** ``settings.rain_threshold_mm``, default 0.1 mm), and optionally
  the value at ``t + h`` (``*_lead_{h}h``). ``weather_rain_x_peak`` is the
  interaction of rain and ``is_rush_hour`` at the *target* hour
  (lead precipitation when the lead is enabled, otherwise the value at ``t``).

  Information set: in training the lead columns hold *realized* archive
  weather at ``t + h``. That is an oracle stand-in for the Open-Meteo forecast
  used at serving time, so Experiment B scores with leads are an upper bound
  (the handover weather contract only admits weather valid at ``<= t``). Use
  ``include_weather_lead=False`` for the strictly causal variant.
* **Parking** (opt-in, ``include_parking=True``): capacity-weighted ISPARK
  occupancy of sensor-backed facilities within ``parking_radius_m`` of each
  segment for hour ``t`` (same "hour ``t`` is fully observed" convention as
  traffic), its 1h change, nearby capacity and an availability flag. Hours
  without nearby data are filled with 0 and flagged, so sparse parking
  history never removes traffic rows.

Feature-name aliases: ``is_rush_hour`` is the peak-hour flag (working days
only) and ``hour_sin``/``hour_cos`` are the cyclical hour encoding.

Timestamp alignment (UTC+3, Europe/Istanbul)
--------------------------------------------
All keys are **naive Europe/Istanbul wall-clock hours**, produced by
:func:`to_local_naive`:

* tz-aware inputs, e.g. Open-Meteo archive CSVs (``2024-01-01 00:00:00+03:00``)
  or UTC API responses, are converted to Europe/Istanbul and the tz dropped;
* naive inputs, e.g. IBB ``DATE_TIME``, are *assumed* to already be
  Europe/Istanbul local time. IBB does not document this (the handover
  contract also lists it as unverified); a UTC feed would silently shift
  every weather join by 3 hours. :func:`weather_alignment_report` summarises
  the joined coverage and the assumption in force.

Turkey has been on permanent UTC+3 since 2016-09-07 (no DST), so for the
2024–2025 data naive local time equals UTC+3 and every hour is unique.

Ablation
--------
:meth:`TrafficFeaturePipeline.build_ablation_matrices` returns a full matrix
(Experiment B, traffic + weather) and a no-weather matrix (Experiment A,
traffic only) sharing *identical rows*, so any metric difference is
attributable to the weather features only (parking features, when enabled,
are part of both variants). :meth:`TrafficFeaturePipeline.build_experiment_matrices`
does the same with the historical weather CSVs from settings.

Model inputs
------------
:class:`FeatureMatrix` ``X`` is float64, named, metadata-free and ordered as
:meth:`TrafficFeaturePipeline.full_feature_names` /
:meth:`~TrafficFeaturePipeline.no_weather_feature_names`, so the same matrix
trains tree models and is passed unchanged to TreeSHAP.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import holidays
import numpy as np
import pandas as pd

from app.core.config import Settings, get_settings
from app.data.parking_repository import corridor_parking_occupancy, filter_sensor_snapshots

logger = logging.getLogger(__name__)

TIMESTAMP_COL: Final[str] = "timestamp"
TARGET_TIMESTAMP_COL: Final[str] = "target_timestamp"
LOCATION_COL: Final[str] = "location_id"
LATITUDE_COL: Final[str] = "latitude"
LONGITUDE_COL: Final[str] = "longitude"
RAW_TRAFFIC_COLUMNS: Final[tuple[str, ...]] = (
    TIMESTAMP_COL,
    LATITUDE_COL,
    LONGITUDE_COL,
    "avg_speed",
    "min_speed",
    "max_speed",
    "vehicle_count",
)
TRAFFIC_VALUE_COLUMNS: Final[tuple[str, ...]] = (
    "avg_speed",
    "min_speed",
    "max_speed",
    "vehicle_count",
)
WEATHER_PREFIX: Final[str] = "weather_"
PRECIPITATION_SUM_HOURS: Final[int] = 3
HOURLY_FREQ: Final[str] = "h"
PARKING_PREFIX: Final[str] = "parking_"
PARKING_OCCUPANCY_COL: Final[str] = "parking_occupancy_rate"
WEATHER_COLUMN_ALIASES: Final[dict[str, str]] = {
    "weathercode": "weather_code",
    "windspeed_10m": "wind_speed_10m",
    "time": TIMESTAMP_COL,
    "date": TIMESTAMP_COL,
}
NAIVE_TIMESTAMP_ASSUMPTION: Final[str] = (
    "naive timestamps (IBB DATE_TIME) are treated as Europe/Istanbul wall-clock time (UTC+3, no DST since 2016)"
)


def to_local_naive(values: Any, timezone: str) -> pd.Series:
    """Parse timestamps into naive ``timezone`` wall-clock time.

    tz-aware values (incl. strings with mixed UTC offsets) are converted to
    ``timezone``; naive values are assumed to already be in ``timezone``.
    Unparseable values become ``NaT``.
    """
    raw = values if isinstance(values, pd.Series) else pd.Series(values)
    if isinstance(raw.dtype, pd.DatetimeTZDtype):
        return raw.dt.tz_convert(timezone).dt.tz_localize(None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", UserWarning)
        ts = pd.to_datetime(raw, errors="coerce")
    if not pd.api.types.is_datetime64_any_dtype(ts.dtype):
        ts = pd.to_datetime(raw, errors="coerce", utc=True)
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        ts = ts.dt.tz_convert(timezone).dt.tz_localize(None)
    return ts


def load_historical_weather(
    paths: Sequence[str | Path] | None = None,
    *,
    settings: Settings | None = None,
    variables: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Open-Meteo archive CSV(s) → ``timestamp`` (naive Europe/Istanbul) + ``variables``.

    Defaults to ``settings.historical_weather_paths`` (2024 – Jan 2025 and the
    January 2025 file); missing files are skipped, overlapping hours keep the
    value of the later file. Legacy names (``weathercode``, ``windspeed_10m``)
    and the pandas index column written by ``DataFrame.to_csv`` are handled.

    Raises:
        FileNotFoundError: If none of the files exist.
        ValueError: If a requested variable is missing from every file.
    """
    settings = settings or get_settings()
    wanted = tuple(variables or settings.weather_hourly_variables)
    candidates = [Path(p) for p in (paths if paths is not None else settings.historical_weather_paths)]
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        raise FileNotFoundError(f"no historical weather CSV found among {[str(p) for p in candidates]}")

    frames: list[pd.DataFrame] = []
    for order, path in enumerate(existing):
        df = pd.read_csv(path)
        df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")])
        df = df.rename(columns={k: v for k, v in WEATHER_COLUMN_ALIASES.items() if k in df.columns})
        if TIMESTAMP_COL not in df.columns:
            raise ValueError(f"{path} has no timestamp column")
        df[TIMESTAMP_COL] = to_local_naive(df[TIMESTAMP_COL], settings.timezone)
        df["_order"] = order
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True).dropna(subset=[TIMESTAMP_COL])
    missing = [v for v in wanted if v not in merged.columns]
    if missing:
        raise ValueError(f"historical weather is missing variables {missing}")
    merged = (
        merged.sort_values([TIMESTAMP_COL, "_order"])
        .drop_duplicates(TIMESTAMP_COL, keep="last")
        .reset_index(drop=True)
    )
    for var in wanted:
        merged[var] = pd.to_numeric(merged[var], errors="coerce").astype("float64")
    grid = pd.date_range(merged[TIMESTAMP_COL].min(), merged[TIMESTAMP_COL].max(), freq=HOURLY_FREQ)
    gaps = len(grid) - len(merged)
    if gaps:
        logger.warning("Historical weather has %d missing hours between %s and %s", gaps, grid[0], grid[-1])
    logger.info(
        "Historical weather: %d hours %s → %s from %s",
        len(merged), grid[0], grid[-1], ", ".join(p.name for p in existing),
    )
    return merged[[TIMESTAMP_COL, *wanted]]


def weather_alignment_report(
    traffic: pd.DataFrame, weather: pd.DataFrame, *, timezone: str | None = None
) -> dict[str, Any]:
    """Coverage of traffic hours by weather hours after local-time normalisation."""
    tz = timezone or get_settings().timezone
    traffic_hours = pd.DatetimeIndex(to_local_naive(traffic[TIMESTAMP_COL], tz).dropna().dt.floor(HOURLY_FREQ).unique())
    weather_hours = pd.DatetimeIndex(to_local_naive(weather[TIMESTAMP_COL], tz).dropna().dt.floor(HOURLY_FREQ).unique())
    matched = traffic_hours.isin(weather_hours)
    return {
        "timezone": tz,
        "assumption": NAIVE_TIMESTAMP_ASSUMPTION,
        "traffic_hours": int(len(traffic_hours)),
        "weather_hours": int(len(weather_hours)),
        "matched_hours": int(matched.sum()),
        "coverage": float(matched.mean()) if len(traffic_hours) else 0.0,
        "traffic_range": [str(traffic_hours.min()), str(traffic_hours.max())] if len(traffic_hours) else None,
        "weather_range": [str(weather_hours.min()), str(weather_hours.max())] if len(weather_hours) else None,
        "unmatched_sample": [str(t) for t in traffic_hours[~matched][:5]],
    }


@dataclass(frozen=True, slots=True)
class FeatureMatrix:
    """Model-ready design matrix with aligned target and row metadata.

    All members share the same index (the row index of the engineered frame),
    which keeps ablation variants and chronological splits aligned.
    """

    name: str
    X: pd.DataFrame
    y: pd.Series
    timestamps: pd.Series
    target_timestamps: pd.Series
    location_ids: pd.Series

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns)

    def __len__(self) -> int:
        return len(self.X)


@dataclass(frozen=True, slots=True)
class AblationMatrices:
    """Paired feature matrices for the weather ablation study."""

    full: FeatureMatrix
    no_weather: FeatureMatrix

    @property
    def weather_feature_names(self) -> list[str]:
        base = set(self.no_weather.feature_names)
        return [name for name in self.full.feature_names if name not in base]


class TrafficFeaturePipeline:
    """Builds leakage-safe features from raw IBB hourly traffic and weather data.

    The pipeline is stateless: every transformation uses only information
    available at the forecast origin of each row, so it can be applied to the
    whole history *before* chronological splitting without leaking future data.
    Feature names are fully determined by the constructor arguments.

    Args:
        settings: Application settings; defaults to :func:`get_settings`.
        lag_hours: Lags in hours; defaults to ``settings.lag_hours``.
        rolling_windows: Rolling windows in hours; defaults to
            ``settings.rolling_windows_hours``.
        horizon_hours: Forecast horizon; defaults to ``settings.forecast_horizon_hours``.
        lag_source_columns: Traffic columns that receive lag features.
        rolling_source_columns: Traffic columns that receive rolling features.
        include_weather_lead: Add weather at the target hour (forecast proxy).
        holiday_country: ISO country code for the ``holidays`` library.
        include_parking: Add ISPARK occupancy features (``build(..., parking=...)``).
        parking_radius_m: Facility search radius; defaults to ``settings.parking_feature_radius_m``.
        weather_variables: Weather inputs; defaults to ``settings.weather_hourly_variables``.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        lag_hours: Sequence[int] | None = None,
        rolling_windows: Sequence[int] | None = None,
        horizon_hours: int | None = None,
        lag_source_columns: Sequence[str] = ("avg_speed", "vehicle_count"),
        rolling_source_columns: Sequence[str] = ("avg_speed", "vehicle_count"),
        include_weather_lead: bool = True,
        holiday_country: str | None = None,
        include_parking: bool = False,
        parking_radius_m: float | None = None,
        weather_variables: Sequence[str] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.target_column = self.settings.target_column
        self.horizon_hours = (
            self.settings.forecast_horizon_hours if horizon_hours is None else horizon_hours
        )
        self.lag_hours = self._validate_hours(
            self.settings.lag_hours if lag_hours is None else lag_hours, "lag_hours"
        )
        self.rolling_windows = self._validate_hours(
            self.settings.rolling_windows_hours if rolling_windows is None else rolling_windows,
            "rolling_windows",
        )
        if self.horizon_hours <= 0:
            raise ValueError("horizon_hours must be a positive integer")
        for col in (*lag_source_columns, *rolling_source_columns, self.target_column):
            if col not in TRAFFIC_VALUE_COLUMNS:
                raise ValueError(f"'{col}' is not a traffic value column {TRAFFIC_VALUE_COLUMNS}")

        self.lag_source_columns = tuple(lag_source_columns)
        self.rolling_source_columns = tuple(rolling_source_columns)
        self.include_weather_lead = include_weather_lead
        self.holiday_country = holiday_country or self.settings.holiday_country
        self.weather_variables = tuple(
            dict.fromkeys(weather_variables or self.settings.weather_hourly_variables)
        )
        self.rolling_min_periods_ratio = self.settings.rolling_min_periods_ratio
        self.rain_threshold_mm = self.settings.rain_threshold_mm
        self.include_parking = include_parking
        self.parking_radius_m = (
            self.settings.parking_feature_radius_m if parking_radius_m is None else parking_radius_m
        )
        if self.parking_radius_m <= 0:
            raise ValueError("parking_radius_m must be positive")

    # ------------------------------------------------------------------ #
    # Feature name registry
    # ------------------------------------------------------------------ #
    @property
    def target_name(self) -> str:
        return f"target_{self.target_column}_t_plus_{self.horizon_hours}h"

    def current_traffic_feature_names(self) -> list[str]:
        return [*TRAFFIC_VALUE_COLUMNS, "speed_range"]

    def lag_feature_names(self) -> list[str]:
        return [f"{col}_lag_{k}h" for col in self.lag_source_columns for k in self.lag_hours]

    def rolling_feature_names(self) -> list[str]:
        names: list[str] = []
        for col in self.rolling_source_columns:
            for w in self.rolling_windows:
                names.extend((f"{col}_roll_mean_{w}h", f"{col}_roll_std_{w}h"))
        return names

    def calendar_feature_names(self) -> list[str]:
        return [
            "hour",
            "day_of_week",
            "month",
            "is_weekend",
            "is_holiday",
            "is_rush_hour",
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "month_sin",
            "month_cos",
        ]

    def weather_feature_names(self) -> list[str]:
        current = [self._weather_col(v) for v in self.weather_variables]
        derived: list[str] = []
        if "precipitation" in self.weather_variables:
            derived = [
                f"{WEATHER_PREFIX}is_precipitating",
                f"{WEATHER_PREFIX}precipitation_sum_{PRECIPITATION_SUM_HOURS}h",
                f"{WEATHER_PREFIX}is_raining",
                f"{WEATHER_PREFIX}rain_x_peak",
            ]
        lead = (
            [self._lead_col(c) for c in current] if self.include_weather_lead else []
        )
        return [*current, *derived, *lead]

    def parking_feature_names(self) -> list[str]:
        if not self.include_parking:
            return []
        return [
            PARKING_OCCUPANCY_COL,
            f"{PARKING_PREFIX}occupancy_change_1h",
            f"{PARKING_PREFIX}capacity",
            f"{PARKING_PREFIX}data_available",
        ]

    def traffic_feature_names(self) -> list[str]:
        return [
            *self.current_traffic_feature_names(),
            *self.lag_feature_names(),
            *self.rolling_feature_names(),
        ]

    def no_weather_feature_names(self) -> list[str]:
        return [*self.traffic_feature_names(), *self.calendar_feature_names(), *self.parking_feature_names()]

    def full_feature_names(self) -> list[str]:
        return [*self.no_weather_feature_names(), *self.weather_feature_names()]

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def build(
        self,
        traffic: pd.DataFrame,
        weather: pd.DataFrame | None = None,
        parking: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Run the full pipeline and return the engineered frame.

        Args:
            traffic: Raw IBB hourly data with at least :data:`RAW_TRAFFIC_COLUMNS`.
                An optional ``geohash`` or ``location_id`` column identifies
                sensors; otherwise coordinates are used.
            weather: Optional hourly weather frame with ``timestamp`` and
                ``settings.weather_hourly_variables`` (as returned by
                :class:`~app.data.weather_client.OpenMeteoClient` or
                :func:`~app.data.weather_client.fetch_historical_weather`). If
                it has a ``location_id`` column it is merged per location,
                otherwise city-wide on timestamp only.
            parking: Used only with ``include_parking``. Either facility-level
                ISPARK snapshots (``park_id, park_type, latitude, longitude,
                capacity, occupancy_rate, observed_at``; sensor-filtered and
                aggregated per segment here) or a pre-aggregated frame with
                ``location_id, timestamp, parking_occupancy_rate, parking_capacity``.

        Returns:
            Frame sorted by ``(location_id, timestamp)`` with keys, target and
            all feature columns. Rows with missing target/features are kept;
            filtering happens in the matrix accessors.
        """
        frame = self._prepare_traffic(traffic)
        frame = self._to_hourly_grid(frame)
        frame = self._add_target(frame)
        frame = self._add_current_features(frame)
        frame = self._add_lag_features(frame)
        frame = self._add_rolling_features(frame)
        frame = self._add_calendar_features(frame)
        if self.include_parking:
            frame = self._merge_parking(frame, parking)
        elif parking is not None:
            logger.warning("parking data ignored: pipeline was created with include_parking=False")
        if weather is not None:
            frame = self._merge_weather(frame, self._prepare_weather(weather))

        keys = [LOCATION_COL, TIMESTAMP_COL, TARGET_TIMESTAMP_COL, LATITUDE_COL, LONGITUDE_COL]
        features = self.full_feature_names() if weather is not None else self.no_weather_feature_names()
        ordered = [*keys, self.target_name, *features]
        return frame[ordered].reset_index(drop=True)

    def full_feature_matrix(
        self, frame: pd.DataFrame, *, drop_incomplete: bool = True
    ) -> FeatureMatrix:
        """Return the matrix containing traffic, calendar **and** weather features."""
        self._require_weather(frame)
        names = self.full_feature_names()
        return self._select(frame, names, self._valid_mask(frame, names, drop_incomplete), "full")

    def no_weather_feature_matrix(
        self, frame: pd.DataFrame, *, drop_incomplete: bool = True
    ) -> FeatureMatrix:
        """Return the matrix containing traffic and calendar features only."""
        names = self.no_weather_feature_names()
        return self._select(
            frame, names, self._valid_mask(frame, names, drop_incomplete), "no_weather"
        )

    def build_ablation_matrices(
        self,
        traffic: pd.DataFrame,
        weather: pd.DataFrame,
        *,
        parking: pd.DataFrame | None = None,
        drop_incomplete: bool = True,
    ) -> AblationMatrices:
        """Build full and no-weather matrices over the exact same rows.

        The row mask is derived from the *full* feature set, guaranteeing that
        both variants are evaluated on identical samples.
        """
        frame = self.build(traffic, weather, parking)
        mask = self._valid_mask(frame, self.full_feature_names(), drop_incomplete)
        return AblationMatrices(
            full=self._select(frame, self.full_feature_names(), mask, "full"),
            no_weather=self._select(frame, self.no_weather_feature_names(), mask, "no_weather"),
        )

    def build_experiment_matrices(
        self,
        traffic: pd.DataFrame,
        weather: pd.DataFrame | None = None,
        *,
        parking: pd.DataFrame | None = None,
        drop_incomplete: bool = True,
    ) -> AblationMatrices:
        """Experiment A (``no_weather``) and B (``full``) matrices on identical rows.

        ``weather`` defaults to :func:`load_historical_weather` (the archive
        CSVs from settings), aligned to naive Europe/Istanbul hours.
        """
        if weather is None:
            weather = load_historical_weather(settings=self.settings, variables=self.weather_variables)
        report = weather_alignment_report(traffic, weather, timezone=self.settings.timezone)
        logger.info(
            "Traffic/weather alignment (%s): %d/%d traffic hours covered (%.1f%%)",
            report["timezone"], report["matched_hours"], report["traffic_hours"], 100 * report["coverage"],
        )
        return self.build_ablation_matrices(traffic, weather, parking=parking, drop_incomplete=drop_incomplete)

    def prepare_traffic(self, traffic: pd.DataFrame) -> pd.DataFrame:
        """Validated, hour-floored, de-duplicated traffic with a ``location_id`` column.

        Exposed so serving code derives location ids exactly as training did.
        """
        return self._prepare_traffic(traffic)

    # ------------------------------------------------------------------ #
    # Traffic preparation
    # ------------------------------------------------------------------ #
    def _prepare_traffic(self, traffic: pd.DataFrame) -> pd.DataFrame:
        """Validate schema, normalise timestamps and collapse duplicate hours."""
        missing = [c for c in RAW_TRAFFIC_COLUMNS if c not in traffic.columns]
        if missing:
            raise ValueError(f"traffic data is missing required columns: {missing}")

        df = traffic.copy()
        df[TIMESTAMP_COL] = self._normalise_timestamps(df[TIMESTAMP_COL])
        for col in (LATITUDE_COL, LONGITUDE_COL, *TRAFFIC_VALUE_COLUMNS):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=[TIMESTAMP_COL, LATITUDE_COL, LONGITUDE_COL])

        if LOCATION_COL in df.columns:
            df[LOCATION_COL] = df[LOCATION_COL].astype(str)
        elif "geohash" in df.columns:
            df[LOCATION_COL] = df["geohash"].astype(str)
        else:
            df[LOCATION_COL] = (
                df[LATITUDE_COL].round(5).astype(str) + "_" + df[LONGITUDE_COL].round(5).astype(str)
            )

        weight = df["vehicle_count"].clip(lower=0).where(df["avg_speed"].notna(), 0.0).fillna(0.0)
        df["_w"] = weight
        df["_ws"] = df["avg_speed"] * weight

        grouped = df.groupby([LOCATION_COL, TIMESTAMP_COL], sort=False)
        agg = grouped.agg(
            _w=("_w", "sum"),
            _ws=("_ws", "sum"),
            _avg_mean=("avg_speed", "mean"),
            min_speed=("min_speed", "min"),
            max_speed=("max_speed", "max"),
            vehicle_count=("vehicle_count", lambda s: s.sum(min_count=1)),
            latitude=(LATITUDE_COL, "first"),
            longitude=(LONGITUDE_COL, "first"),
        ).reset_index()
        agg["avg_speed"] = np.where(agg["_w"] > 0, agg["_ws"] / agg["_w"].replace(0, np.nan), agg["_avg_mean"])
        return agg.drop(columns=["_w", "_ws", "_avg_mean"])

    def _to_hourly_grid(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reindex every location onto a gap-free hourly grid.

        Missing hours become NaN rows (never imputed from the future), which
        makes positional ``shift``/``rolling`` operations equal to exact hour
        offsets.
        """
        coords = df.groupby(LOCATION_COL)[[LATITUDE_COL, LONGITUDE_COL]].first()
        pieces: list[pd.DataFrame] = []
        for location, group in df.groupby(LOCATION_COL, sort=True):
            group = group.set_index(TIMESTAMP_COL).sort_index()
            grid = pd.date_range(group.index.min(), group.index.max(), freq=HOURLY_FREQ)
            reindexed = group[list(TRAFFIC_VALUE_COLUMNS)].reindex(grid)
            reindexed.index.name = TIMESTAMP_COL
            reindexed = reindexed.reset_index()
            reindexed[LOCATION_COL] = location
            pieces.append(reindexed)

        grid_df = pd.concat(pieces, ignore_index=True)
        grid_df = grid_df.merge(coords, left_on=LOCATION_COL, right_index=True, how="left")
        return grid_df.sort_values([LOCATION_COL, TIMESTAMP_COL]).reset_index(drop=True)

    # ------------------------------------------------------------------ #
    # Target & traffic features
    # ------------------------------------------------------------------ #
    def _add_target(self, df: pd.DataFrame) -> pd.DataFrame:
        h = self.horizon_hours
        df[self.target_name] = df.groupby(LOCATION_COL, sort=False)[self.target_column].shift(-h)
        df[TARGET_TIMESTAMP_COL] = df[TIMESTAMP_COL] + pd.Timedelta(hours=h)
        return df

    @staticmethod
    def _add_current_features(df: pd.DataFrame) -> pd.DataFrame:
        df["speed_range"] = df["max_speed"] - df["min_speed"]
        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Value at exactly ``t - k`` hours per location (grid guarantees exactness)."""
        grouped = df.groupby(LOCATION_COL, sort=False)
        new_cols = {
            f"{col}_lag_{k}h": grouped[col].shift(k)
            for col in self.lag_source_columns
            for k in self.lag_hours
        }
        return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rolling mean/std over ``[t - w, t - 1]`` (shifted by one hour first)."""
        new_cols: dict[str, pd.Series] = {}
        locations = df[LOCATION_COL]
        for col in self.rolling_source_columns:
            past = df.groupby(LOCATION_COL, sort=False)[col].shift(1)
            past_grouped = past.groupby(locations, sort=False)
            for w in self.rolling_windows:
                min_periods = max(1, math.ceil(w * self.rolling_min_periods_ratio))
                roll = past_grouped.rolling(window=w, min_periods=min_periods)
                new_cols[f"{col}_roll_mean_{w}h"] = roll.mean().reset_index(level=0, drop=True)
                std_roll = past_grouped.rolling(window=w, min_periods=max(2, min_periods))
                new_cols[f"{col}_roll_std_{w}h"] = std_roll.std().reset_index(level=0, drop=True)
        return pd.concat([df, pd.DataFrame(new_cols).reindex(df.index)], axis=1)

    # ------------------------------------------------------------------ #
    # Calendar features
    # ------------------------------------------------------------------ #
    def _add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Deterministic calendar attributes of the target hour ``t + h``."""
        ts = df[TARGET_TIMESTAMP_COL]
        hour = ts.dt.hour
        dow = ts.dt.dayofweek
        month = ts.dt.month

        years = range(int(ts.dt.year.min()), int(ts.dt.year.max()) + 1)
        calendar = holidays.country_holidays(self.holiday_country, years=years)
        holiday_days = pd.DatetimeIndex(pd.to_datetime(list(calendar.keys())))
        is_holiday = ts.dt.normalize().isin(holiday_days)
        is_weekend = dow >= 5
        is_rush_hour = hour.isin(self.settings.rush_hours) & ~is_weekend & ~is_holiday

        features = pd.DataFrame(
            {
                "hour": hour.astype("int8"),
                "day_of_week": dow.astype("int8"),
                "month": month.astype("int8"),
                "is_weekend": is_weekend.astype("int8"),
                "is_holiday": is_holiday.astype("int8"),
                "is_rush_hour": is_rush_hour.astype("int8"),
                "hour_sin": np.sin(2 * np.pi * hour / 24),
                "hour_cos": np.cos(2 * np.pi * hour / 24),
                "dow_sin": np.sin(2 * np.pi * dow / 7),
                "dow_cos": np.cos(2 * np.pi * dow / 7),
                "month_sin": np.sin(2 * np.pi * (month - 1) / 12),
                "month_cos": np.cos(2 * np.pi * (month - 1) / 12),
            },
            index=df.index,
        )
        return pd.concat([df, features], axis=1)

    # ------------------------------------------------------------------ #
    # Weather
    # ------------------------------------------------------------------ #
    def _prepare_weather(self, weather: pd.DataFrame) -> pd.DataFrame:
        """Validate, regularise to an hourly grid and derive past-only weather features."""
        weather = weather.rename(columns={k: v for k, v in WEATHER_COLUMN_ALIASES.items() if k in weather.columns})
        missing = [c for c in (TIMESTAMP_COL, *self.weather_variables) if c not in weather.columns]
        if missing:
            raise ValueError(f"weather data is missing required columns: {missing}")

        per_location = LOCATION_COL in weather.columns
        keys = [LOCATION_COL] if per_location else []
        df = weather[[*keys, TIMESTAMP_COL, *self.weather_variables]].copy()
        df[TIMESTAMP_COL] = self._normalise_timestamps(df[TIMESTAMP_COL])
        df = df.dropna(subset=[TIMESTAMP_COL])
        for var in self.weather_variables:
            df[var] = pd.to_numeric(df[var], errors="coerce").astype("float64")
        if per_location:
            df[LOCATION_COL] = df[LOCATION_COL].astype(str)

        agg_map = {v: ("max" if v == "weather_code" else "mean") for v in self.weather_variables}
        df = df.groupby([*keys, TIMESTAMP_COL]).agg(agg_map).reset_index()

        groups = df.groupby(LOCATION_COL, sort=False) if per_location else [(None, df)]
        pieces: list[pd.DataFrame] = []
        for location, group in groups:
            group = group.set_index(TIMESTAMP_COL).sort_index()
            grid = pd.date_range(group.index.min(), group.index.max(), freq=HOURLY_FREQ)
            g = group[list(self.weather_variables)].reindex(grid)
            g.index.name = TIMESTAMP_COL
            if "precipitation" in self.weather_variables:
                precip = g["precipitation"]
                g["is_precipitating"] = (precip > 0).astype("float64").where(precip.notna())
                g[f"precipitation_sum_{PRECIPITATION_SUM_HOURS}h"] = precip.rolling(
                    PRECIPITATION_SUM_HOURS, min_periods=1
                ).sum()
                g["is_raining"] = self._rain_flag(precip)
            g = g.reset_index()
            if per_location:
                g[LOCATION_COL] = location
            pieces.append(g)

        out = pd.concat(pieces, ignore_index=True)
        return out.rename(
            columns={c: self._weather_col(c) for c in out.columns if c not in (TIMESTAMP_COL, LOCATION_COL)}
        )

    def _merge_weather(self, frame: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
        """Join observed weather at ``t`` and (optionally) the target-hour proxy at ``t + h``."""
        keys = [LOCATION_COL] if LOCATION_COL in weather.columns else []
        value_cols = [c for c in weather.columns if c not in (TIMESTAMP_COL, LOCATION_COL)]

        merged = frame.merge(weather, on=[*keys, TIMESTAMP_COL], how="left", validate="many_to_one")

        if self.include_weather_lead:
            base_vars = [self._weather_col(v) for v in self.weather_variables]
            lead = weather[[*keys, TIMESTAMP_COL, *base_vars]].rename(
                columns={TIMESTAMP_COL: TARGET_TIMESTAMP_COL, **{c: self._lead_col(c) for c in base_vars}}
            )
            merged = merged.merge(
                lead, on=[*keys, TARGET_TIMESTAMP_COL], how="left", validate="many_to_one"
            )

        if "precipitation" in self.weather_variables:
            precip_col = self._weather_col("precipitation")
            target_precip = merged[self._lead_col(precip_col) if self.include_weather_lead else precip_col]
            merged[f"{WEATHER_PREFIX}rain_x_peak"] = self._rain_flag(target_precip) * merged["is_rush_hour"]

        coverage = merged[value_cols].notna().all(axis=1).mean() if len(merged) else 0.0
        if coverage < 0.95:
            logger.warning("Weather coverage over traffic rows is only %.1f%%", coverage * 100)
        return merged

    def _rain_flag(self, precipitation: pd.Series) -> pd.Series:
        """1.0 if precipitation >= ``rain_threshold_mm``, 0.0 otherwise, NaN where unknown."""
        return (precipitation >= self.rain_threshold_mm).astype("float64").where(precipitation.notna())

    # ------------------------------------------------------------------ #
    # Parking
    # ------------------------------------------------------------------ #
    def _merge_parking(self, frame: pd.DataFrame, parking: pd.DataFrame | None) -> pd.DataFrame:
        """Join hourly segment occupancy at ``t``; hours without nearby sensor data are 0 and flagged."""
        if parking is None or parking.empty:
            logger.warning("include_parking=True but no parking data was provided; parking features are 0")
            merged = frame.copy()
            for name in self.parking_feature_names():
                merged[name] = 0.0
            return merged

        occupancy = self._segment_occupancy(frame, parking)
        merged = frame.merge(occupancy, on=[LOCATION_COL, TIMESTAMP_COL], how="left", validate="many_to_one")

        available = merged[PARKING_OCCUPANCY_COL].notna()
        change = merged[PARKING_OCCUPANCY_COL] - merged.groupby(LOCATION_COL, sort=False)[PARKING_OCCUPANCY_COL].shift(1)
        merged[f"{PARKING_PREFIX}occupancy_change_1h"] = change.fillna(0.0)
        merged[PARKING_OCCUPANCY_COL] = merged[PARKING_OCCUPANCY_COL].fillna(0.0)
        merged[f"{PARKING_PREFIX}capacity"] = merged[f"{PARKING_PREFIX}capacity"].fillna(0.0)
        merged[f"{PARKING_PREFIX}data_available"] = available.astype("float64")
        if len(merged):
            logger.info("Parking occupancy available for %.1f%% of traffic rows", 100 * available.mean())
        return merged

    def _segment_occupancy(self, frame: pd.DataFrame, parking: pd.DataFrame) -> pd.DataFrame:
        """``location_id, timestamp, parking_occupancy_rate, parking_capacity`` per segment-hour."""
        columns = [LOCATION_COL, TIMESTAMP_COL, PARKING_OCCUPANCY_COL, f"{PARKING_PREFIX}capacity"]
        if "park_id" in parking.columns:
            segments = frame[[LOCATION_COL, LATITUDE_COL, LONGITUDE_COL]].drop_duplicates(LOCATION_COL)
            aggregated = corridor_parking_occupancy(
                filter_sensor_snapshots(parking),
                segments,
                radius_m=self.parking_radius_m,
                timezone_name=self.settings.timezone,
            )
        else:
            missing = [c for c in columns if c not in parking.columns]
            if missing:
                raise ValueError(f"parking data is missing required columns: {missing}")
            aggregated = parking

        out = aggregated[columns].copy()
        out[LOCATION_COL] = out[LOCATION_COL].astype(str)
        out[TIMESTAMP_COL] = self._normalise_timestamps(out[TIMESTAMP_COL])
        for col in columns[2:]:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        return out.groupby([LOCATION_COL, TIMESTAMP_COL], as_index=False).mean()

    # ------------------------------------------------------------------ #
    # Matrix selection helpers
    # ------------------------------------------------------------------ #
    def _valid_mask(self, frame: pd.DataFrame, names: Sequence[str], drop_incomplete: bool) -> pd.Series:
        mask = frame[self.target_name].notna()
        if drop_incomplete:
            mask &= frame[list(names)].notna().all(axis=1)
        kept = int(mask.sum())
        logger.info("Keeping %d/%d rows (%.1f%%)", kept, len(frame), 100 * kept / max(len(frame), 1))
        return mask

    def _select(
        self, frame: pd.DataFrame, names: Sequence[str], mask: pd.Series, name: str
    ) -> FeatureMatrix:
        rows = frame.loc[mask]
        return FeatureMatrix(
            name=name,
            X=rows[list(names)].astype("float64"),
            y=rows[self.target_name].astype("float64"),
            timestamps=rows[TIMESTAMP_COL],
            target_timestamps=rows[TARGET_TIMESTAMP_COL],
            location_ids=rows[LOCATION_COL],
        )

    def _require_weather(self, frame: pd.DataFrame) -> None:
        missing = [c for c in self.weather_feature_names() if c not in frame.columns]
        if missing:
            raise ValueError(
                "frame has no weather features; call build(traffic, weather) first. "
                f"Missing: {missing}"
            )

    # ------------------------------------------------------------------ #
    # Small utilities
    # ------------------------------------------------------------------ #
    def _normalise_timestamps(self, values: pd.Series) -> pd.Series:
        """Naive Europe/Istanbul hours (see module docstring: naive inputs are assumed local)."""
        return to_local_naive(values, self.settings.timezone).dt.floor(HOURLY_FREQ)

    @staticmethod
    def _weather_col(name: str) -> str:
        return name if name.startswith(WEATHER_PREFIX) else f"{WEATHER_PREFIX}{name}"

    def _lead_col(self, weather_col: str) -> str:
        return f"{weather_col}_lead_{self.horizon_hours}h"

    @staticmethod
    def _validate_hours(values: Sequence[int], label: str) -> tuple[int, ...]:
        hours = tuple(sorted({int(v) for v in values}))
        if not hours or hours[0] <= 0:
            raise ValueError(f"{label} must contain strictly positive integers")
        return hours


# ---------------------------------------------------------------------- #
# Congestion index
# ---------------------------------------------------------------------- #
def estimate_free_flow_speeds(
    train_frame: pd.DataFrame,
    *,
    quantile: float | None = None,
    speed_col: str = "avg_speed",
    location_col: str = LOCATION_COL,
) -> pd.Series:
    """Per-location free-flow speed as a high quantile of **training** speeds.

    Must be fitted on the training split only; fitting on validation/test
    data would leak their speed distribution into the congestion index.
    """
    q = get_settings().free_flow_speed_quantile if quantile is None else quantile
    if not 0.0 < q < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    free_flow = train_frame.groupby(location_col)[speed_col].quantile(q)
    return free_flow.where(free_flow > 0).rename("free_flow_speed")


def compute_congestion_index(
    speeds: pd.Series, locations: pd.Series, free_flow_speeds: pd.Series
) -> pd.Series:
    """Congestion index ``clip(1 - speed / free_flow, 0, 1)``; 0 = free flow, 1 = standstill."""
    reference = locations.map(free_flow_speeds).astype("float64")
    index = 1.0 - speeds.astype("float64") / reference
    return index.clip(lower=0.0, upper=1.0).rename("congestion_index")


def corridor_congestion_index(
    frame: pd.DataFrame,
    corridor_location_ids: Sequence[str],
    free_flow_speeds: pd.Series,
    *,
    speed_col: str = "avg_speed",
    weight_col: str = "vehicle_count",
    timestamp_col: str = TIMESTAMP_COL,
    location_col: str = LOCATION_COL,
) -> pd.Series:
    """Vehicle-count-weighted mean congestion index over a corridor, per timestamp.

    ``speed_col`` may be observed speeds or model predictions; locations
    without a free-flow reference are ignored.
    """
    subset = frame.loc[frame[location_col].isin(list(corridor_location_ids))].copy()
    subset["_ci"] = compute_congestion_index(subset[speed_col], subset[location_col], free_flow_speeds)
    subset["_w"] = subset[weight_col].clip(lower=0).fillna(0.0).where(subset["_ci"].notna(), 0.0)
    subset["_wci"] = subset["_ci"].fillna(0.0) * subset["_w"]
    grouped = subset.groupby(timestamp_col)
    weighted = grouped["_wci"].sum() / grouped["_w"].sum().replace(0, np.nan)
    return weighted.fillna(grouped["_ci"].mean()).rename("corridor_congestion_index")
