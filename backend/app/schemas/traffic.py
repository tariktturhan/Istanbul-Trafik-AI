"""Pydantic V2 contracts for the traffic prediction, XAI and benchmark screens."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Language = Literal["tr", "en"]
Direction = Literal["increase", "decrease"]
Trend = Literal["improving", "stable", "worsening"]
RadarCategory = Literal["Genel", "Yoğun Saat", "Yağışlı Hava", "Hafta Sonu", "Sakin Saat"]
RadarMetricName = Literal["skill", "mae", "r2"]
ServingModel = Literal["best", "ensemble"]
WeatherSource = Literal["request", "live", "default", "none"]


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# ---------------------------------------------------------------------- #
# Prediction
# ---------------------------------------------------------------------- #
class WeatherOverride(_Schema):
    """Current weather supplied by the client; held constant over the forecast horizon."""

    temperature_2m: float = Field(ge=-40.0, le=60.0, description="Air temperature (°C).")
    precipitation: float = Field(default=0.0, ge=0.0, le=300.0, description="Hourly precipitation (mm).")
    rain: float | None = Field(default=None, ge=0.0, le=300.0, description="Hourly rain (mm); defaults to precipitation.")
    weather_code: int | None = Field(default=None, ge=0, le=99, description="WMO weather code.")
    wind_speed_10m: float | None = Field(
        default=None, ge=0.0, le=250.0, description="Wind speed at 10 m (km/h); used only if the model has wind."
    )

    @model_validator(mode="after")
    def _fill_derived(self) -> WeatherOverride:
        if self.rain is None:
            self.rain = self.precipitation
        if self.weather_code is None:
            self.weather_code = 61 if self.precipitation > 0 else 0
        return self


class PredictionRequest(_Schema):
    """Input of ``POST /predict`` and ``POST /explain``.

    ``location_id`` is either a 6-character geohash (``sxk8zb``) or a corridor
    id (``D100_KARTAL``, ``D100_KARTAL_D1``, ``TEM_MAHMUTBEY_T2``). Both pass
    validation; corridor ids are resolved to geohash cells by the inference service.
    """

    location_id: str = Field(
        min_length=1,
        max_length=64,
        description="6-character geohash (e.g. sxk8zb) or corridor id (e.g. D100_KARTAL_D1, TEM_MAHMUTBEY).",
    )
    current_speed: float = Field(ge=0.0, le=200.0, description="Average speed observed in the current hour (km/h).")
    timestamp: datetime | None = Field(default=None, description="Forecast origin; defaults to now (Europe/Istanbul).")
    weather: WeatherOverride | None = None
    vehicle_count: float | None = Field(default=None, ge=0.0, description="Vehicles observed in the current hour.")
    language: Language = "tr"

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "location_id": "sxk9hq",
                    "current_speed": 31.5,
                    "timestamp": "2026-10-16T08:00:00+03:00",
                    "weather": {"temperature_2m": 14.2, "precipitation": 1.2},
                }
            ]
        },
    )


class HorizonPrediction(_Schema):
    horizon: str = Field(pattern=r"^\d+h$", description="Lead time label, e.g. '1h', '3h', '6h'.")
    predicted_speed: float = Field(ge=0.0, description="Predicted average speed (km/h).")
    congestion_index: float = Field(ge=0.0, le=100.0, description="Congestion percentage (0 = free flow).")
    status: str = Field(description="Human-readable congestion level.")


class PredictionResponse(_Schema):
    """Prediction card payload."""

    location_id: str
    timestamp: datetime = Field(description="Forecast origin (local time).")
    current_speed: float
    reference_speed: float = Field(description="Free-flow reference speed (km/h) used for congestion.")
    predictions: list[HorizonPrediction]
    trend: Trend
    model_name: str
    history_coverage: float = Field(
        ge=0.0, le=1.0, description="Share of look-back hours backed by observed data (rest imputed)."
    )
    weather_source: WeatherSource | None = Field(
        default=None,
        description="request = client override, live = Open-Meteo, default = climatological constants, "
        "none = traffic-only model (no weather used).",
    )
    traffic_only_fallback: bool = Field(
        default=False, description="True when a traffic-only model served the request (no live weather used)."
    )


# Same body as :class:`PredictionRequest`; named so callers can tell the two endpoints apart.
LocationPredictRequest = PredictionRequest
LocationExplainRequest = PredictionRequest


# ---------------------------------------------------------------------- #
# Explainability
# ---------------------------------------------------------------------- #
class XAIFactor(_Schema):
    factor: str = Field(description="Human-readable factor label.")
    impact: float = Field(description="SHAP contribution in km/h.")
    direction: Direction


class XAIExplainResponse(_Schema):
    """XAI factors card payload."""

    location_id: str
    base_value: float
    predicted_speed: float
    top_factors: list[XAIFactor]
    summary_text: str
    model_name: str
    traffic_only_fallback: bool = False


# ---------------------------------------------------------------------- #
# Benchmark
# ---------------------------------------------------------------------- #
class RadarMetric(_Schema):
    """One radar axis; ``None`` when the slice has no samples in the evaluated split."""

    category: RadarCategory
    RF: float | None = None
    XGBoost: float | None = None
    LSTM: float | None = None


class BenchmarkSummaryResponse(_Schema):
    """Model comparison screen payload (MAE bar chart + 5-axis radar)."""

    mae_scores: dict[str, float]
    best_model: str
    radar_metrics: list[RadarMetric]
    radar_metric: RadarMetricName = Field(
        description="skill = % MAE improvement over persistence (≥0, higher is better); mae; r2."
    )
    split: str
    variant: str
    weather_gain_pct: dict[str, float | None] = Field(
        default_factory=dict,
        description="Test RMSE improvement (%) of the weather model over the no-weather model.",
    )
    updated_at: datetime | None = None
