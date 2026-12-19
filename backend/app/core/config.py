"""Centralised, environment-driven configuration for the traffic platform.

All values can be overridden through environment variables prefixed with
``TRAFIK_`` (e.g. ``TRAFIK_OPEN_METEO_MAX_RETRIES=5``) or through a ``.env``
file placed in the ``backend`` directory. Tuple-valued settings are parsed
from JSON (e.g. ``TRAFIK_LAG_HOURS='[1, 2, 3, 24, 168]'``).
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Final, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR: Final[Path] = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed application settings.

    Groups:
        * Project metadata
        * IBB (Istanbul Metropolitan Municipality) open-data sources
        * Open-Meteo weather endpoints and HTTP resilience parameters
        * Model artifact locations
        * Modelling constants (target, horizon, lags, rolling windows, splits)
    """

    model_config = SettingsConfigDict(
        env_prefix="TRAFIK_",
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8-sig",
        extra="ignore",
        frozen=True,
        protected_namespaces=(),
    )

    # ------------------------------------------------------------------ #
    # Project metadata
    # ------------------------------------------------------------------ #
    project_name: str = "Intelligent City & Traffic Management Platform"
    api_v1_prefix: str = "/api/v1"
    timezone: str = Field(
        default="Europe/Istanbul",
        description="IANA timezone all timestamps are normalised to (tz-naive local time).",
    )

    # ------------------------------------------------------------------ #
    # IBB open data
    # ------------------------------------------------------------------ #
    ibb_api_base_url: str = Field(
        default="https://data.ibb.gov.tr/api/3/action",
        description="CKAN action API of the IBB open data portal.",
    )
    ibb_traffic_dataset_id: str = Field(
        default="hourly-traffic-density-data-set",
        description="CKAN package id of the hourly traffic density dataset.",
    )
    data_dir: Path = BACKEND_DIR / "data"
    ibb_traffic_filename: str = "ibb_hourly_traffic.csv"
    weather_cache_filename: str = "open_meteo_hourly.csv"
    historical_weather_filenames: tuple[str, ...] = Field(
        default=("historical_weather_2024_2025jan.csv", "historical_weather_january_2025.csv"),
        description="Open-Meteo archive CSVs under data_dir used for Experiment B (merged, later files win).",
    )

    # ------------------------------------------------------------------ #
    # Open-Meteo
    # ------------------------------------------------------------------ #
    open_meteo_archive_url: str = "https://archive-api.open-meteo.com/v1/archive"
    open_meteo_forecast_url: str = "https://api.open-meteo.com/v1/forecast"
    weather_hourly_variables: tuple[str, ...] = Field(
        default=("temperature_2m", "precipitation", "rain", "weather_code", "wind_speed_10m"),
        description="Model weather inputs (Experiment B feature set); changing them changes the feature names.",
    )
    default_latitude: float = Field(default=41.0082, ge=-90.0, le=90.0)
    default_longitude: float = Field(default=28.9784, ge=-180.0, le=180.0)
    open_meteo_archive_chunk_days: int = Field(
        default=366,
        gt=0,
        description="Long archive ranges are fetched in chunks of this many days.",
    )
    http_timeout_seconds: float = Field(default=30.0, gt=0)
    open_meteo_max_retries: int = Field(default=4, ge=0)
    open_meteo_backoff_base_seconds: float = Field(default=0.5, gt=0)
    open_meteo_backoff_max_seconds: float = Field(default=20.0, gt=0)

    # ------------------------------------------------------------------ #
    # Model artifacts
    # ------------------------------------------------------------------ #
    model_artifacts_dir: Path = BACKEND_DIR / "artifacts"
    xgboost_model_filename: str = "xgboost_avg_speed.json"
    lstm_model_filename: str = "lstm_avg_speed.pt"
    scaler_filename: str = "feature_scaler.joblib"
    feature_manifest_filename: str = "feature_manifest.json"
    handover_model_dir: Path = Field(
        default=BACKEND_DIR / "models" / "xgb_v003_traffic_only",
        description="Frozen traffic-only handover registry (Experiment A baseline, no weather inputs).",
    )
    corridor_map_path: Path | None = Field(
        default=None,
        description="Optional corridor→geohash JSON. data/corridors.json and the handover dir are also read.",
    )
    handover_model_enabled: bool = True
    handover_preload: bool = Field(
        default=True,
        description="Parse the handover boosters (~150 MB JSON, ~1-2 min) in a background thread at startup "
        "instead of on the first traffic-only request.",
    )

    # ------------------------------------------------------------------ #
    # Modelling constants
    # ------------------------------------------------------------------ #
    target_column: str = "avg_speed"
    forecast_horizon_hours: int = Field(default=1, gt=0)
    lag_hours: tuple[int, ...] = (1, 2, 3, 24, 168)
    rolling_windows_hours: tuple[int, ...] = (3, 6, 24)
    rolling_min_periods_ratio: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Minimum share of non-null past points required inside a rolling window.",
    )
    holiday_country: str = "TR"
    rush_hours: tuple[int, ...] = Field(
        default=(7, 8, 9, 17, 18, 19),
        description="Local hours (0-23) treated as rush hour on working days.",
    )
    rain_threshold_mm: float = Field(
        default=0.1,
        ge=0.0,
        description="Hourly precipitation (mm) at or above which an hour counts as rainy.",
    )
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    validation_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    split_gap_hours: int = Field(
        default=1,
        ge=0,
        description="Purge gap between consecutive splits; defaults to the forecast horizon.",
    )
    parking_feature_radius_m: float = Field(
        default=1000.0,
        gt=0.0,
        description="ISPARK facilities within this distance (m) of a segment feed its parking features.",
    )
    free_flow_speed_quantile: float = Field(
        default=0.85,
        gt=0.0,
        lt=1.0,
        description="Quantile of training speeds used as per-location free-flow speed.",
    )
    random_seed: int = 42

    # ------------------------------------------------------------------ #
    # Serving (REST API)
    # ------------------------------------------------------------------ #
    cors_origins: tuple[str, ...] = (
        "http://localhost:8081",
        "http://127.0.0.1:8081",
        "http://localhost:19006",
        "*",
    )
    benchmark_report_path: Path | None = Field(
        default=None,
        description="Explicit report.json; otherwise the newest run under benchmark_dir is used.",
    )
    serving_model: Literal["best", "ensemble"] = Field(
        default="best",
        description="Default /predict model: best validation tree model or the inverse-MAE weighted ensemble.",
    )
    prediction_horizons_hours: tuple[int, ...] = (1, 3, 6)
    diurnal_blend_corridors: bool = Field(
        default=False,
        description="Blend recent lags toward the target-hour profile for corridor/geohash "
        "+h forecasts too. Off keeps the frozen v003 direct boosters bit-identical to the "
        "handover fixture; routes always blend when scored ahead of the live hour.",
    )
    route_speed_cache_ttl_seconds: float = Field(
        default=300.0,
        ge=0.0,
        description="How long per-cell route speeds for one (scored hour, horizon) are reused; 0 disables.",
    )
    route_horizon_prefetch: bool = Field(
        default=True,
        description="After a route request, score the other horizons (0/1/3/6 h) in the background "
        "so switching the horizon only re-assembles cached speeds.",
    )
    traffic_history_hours: int = Field(
        default=240,
        gt=0,
        description="Hours of recent traffic history kept in memory per location for serving.",
    )
    default_free_flow_speed_kmh: float = Field(default=70.0, gt=0.0)
    serving_use_live_weather: bool = Field(
        default=True,
        description="Fetch Open-Meteo forecasts when a request has no weather override.",
    )
    serving_weather_cache_seconds: int = Field(default=1800, ge=0)
    serving_traffic_only_fallback: bool = Field(
        default=True,
        description=(
            "Without live weather (no request override and no Open-Meteo data) serve a traffic-only "
            "model (no_weather benchmark variant, then the xgb_v003 handover) instead of default weather."
        ),
    )
    trend_threshold_pct: float = Field(default=5.0, ge=0.0)

    # ------------------------------------------------------------------ #
    # ISPARK parking collector
    # ------------------------------------------------------------------ #
    ispark_api_url: str = "https://api.ibb.gov.tr/ispark/Park"
    ispark_api_key: str | None = None
    ispark_api_key_header: str = "x-api-key"
    ispark_use_mock: bool = Field(default=False, description="Always serve generated mock data.")
    ispark_mock_fallback: bool = Field(
        default=True, description="Fall back to mock data when the live API is unreachable."
    )
    ispark_worker_enabled: bool = True
    ispark_poll_interval_seconds: int = Field(default=900, gt=0)
    ispark_max_staleness_minutes: int = Field(default=60, gt=0)
    ispark_database_url: str | None = Field(
        default=None,
        description="SQLAlchemy URL; defaults to sqlite:///<data_dir>/ispark_snapshots.db.",
    )

    # ------------------------------------------------------------------ #
    # Validators
    # ------------------------------------------------------------------ #
    @field_validator("lag_hours", "rolling_windows_hours", "prediction_horizons_hours")
    @classmethod
    def _positive_sorted_unique(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value:
            raise ValueError("must contain at least one value")
        if any(v <= 0 for v in value):
            raise ValueError("all values must be strictly positive integers")
        return tuple(sorted(set(value)))

    @field_validator("rush_hours")
    @classmethod
    def _valid_hours_of_day(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(not 0 <= v <= 23 for v in value):
            raise ValueError("rush_hours must be within 0..23")
        return tuple(sorted(set(value)))

    @field_validator("weather_hourly_variables")
    @classmethod
    def _non_empty_variables(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("at least one weather variable is required")
        return tuple(dict.fromkeys(value))

    @model_validator(mode="after")
    def _validate_split_ratios(self) -> Settings:
        total = self.train_ratio + self.validation_ratio + self.test_ratio
        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError(f"train/validation/test ratios must sum to 1.0, got {total:.6f}")
        if self.open_meteo_backoff_base_seconds > self.open_meteo_backoff_max_seconds:
            raise ValueError("open_meteo_backoff_base_seconds cannot exceed the max backoff")
        return self

    # ------------------------------------------------------------------ #
    # Derived paths
    # ------------------------------------------------------------------ #
    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def ibb_traffic_path(self) -> Path:
        return self.raw_data_dir / self.ibb_traffic_filename

    @property
    def weather_cache_path(self) -> Path:
        return self.raw_data_dir / self.weather_cache_filename

    @property
    def historical_weather_paths(self) -> tuple[Path, ...]:
        return tuple(self.data_dir / name for name in self.historical_weather_filenames)

    @property
    def xgboost_model_path(self) -> Path:
        return self.model_artifacts_dir / self.xgboost_model_filename

    @property
    def lstm_model_path(self) -> Path:
        return self.model_artifacts_dir / self.lstm_model_filename

    @property
    def scaler_path(self) -> Path:
        return self.model_artifacts_dir / self.scaler_filename

    @property
    def feature_manifest_path(self) -> Path:
        return self.model_artifacts_dir / self.feature_manifest_filename

    @property
    def benchmark_dir(self) -> Path:
        return self.model_artifacts_dir / "benchmarks"

    @property
    def ispark_db_url(self) -> str:
        if self.ispark_database_url:
            return self.ispark_database_url
        return f"sqlite:///{(self.data_dir / 'ispark_snapshots.db').as_posix()}"

    def ensure_directories(self) -> None:
        """Create data and artifact directories if they do not exist."""
        for directory in (self.raw_data_dir, self.processed_data_dir, self.model_artifacts_dir):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a process-wide cached :class:`Settings` instance."""
    return Settings()
