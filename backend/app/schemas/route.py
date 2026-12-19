"""Pydantic contracts for anywhere-to-anywhere route prediction and place search."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CongestionLevel = Literal["green", "orange", "red"]
StopCongestionLevel = Literal["smooth", "moderate", "heavy"]
RoutingMode = Literal["osrm", "direct"]
ManeuverType = Literal["turn", "depart", "arrive", "roundabout", "merge", "fork", "continue"]
ManeuverModifier = Literal[
    "left", "right", "slight left", "slight right", "sharp left", "sharp right", "straight", "uturn"
]


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LatLon(_Schema):
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)


class RoutePredictRequest(_Schema):
    """Body of ``POST /route/predict``."""

    start: LatLon
    end: LatLon
    departure_time: datetime | None = Field(
        default=None,
        description="Local departure instant. Defaults to now in Europe/Istanbul. "
        "Speeds are estimated for that hour and weekday.",
    )
    horizon_hours: Literal[0, 1, 3, 6] = Field(
        default=0,
        description="Hours added to the departure before scoring every cell (0 = now).",
    )


class RouteSegment(_Schema):
    """One geohash stretch of the driving route, coloured by congestion."""

    coordinates: list[list[float]] = Field(description="GeoJSON positions, each [lon, lat].")
    speed_kmh: float = Field(ge=0.0, description="Predicted speed on this stretch (km/h).")
    congestion_level: CongestionLevel


class PolylinePoint(_Schema):
    """React Native MapView coordinate."""

    latitude: float
    longitude: float


class RouteStop(_Schema):
    """Named waypoint with the model metrics of the leg that ends at it.

    Stop 0 is the origin (zero-length leg); its speed and cell describe the
    first stretch driven from there.
    """

    stop_index: int = Field(ge=0)
    name: str
    lat: float
    lon: float
    distance_from_start_km: float = Field(ge=0.0)
    segment_distance_km: float = Field(ge=0.0, description="Length of the leg from the previous stop.")
    predicted_speed_kmh: float = Field(ge=0.0, description="Leg speed: distance over summed per-cell travel time.")
    free_flow_speed_kmh: float = Field(ge=0.0)
    congestion_pct: float = Field(ge=0.0, le=100.0)
    congestion_level: StopCongestionLevel
    estimated_arrival_min: float = Field(ge=0.0, description="Cumulative minutes from departure.")
    delay_min: float = Field(ge=0.0, description="Leg minutes above free flow.")
    geohash: str = Field(description="Precision-6 cell covering most of the leg.")
    prediction_source: str


class NavigationStep(_Schema):
    """One OSRM turn-by-turn manoeuvre with a spoken Turkish instruction.

    ``distance_m`` / ``duration_s`` cover the stretch driven *after* the
    manoeuvre, up to the next step's ``location``.
    """

    index: int = Field(ge=0)
    instruction_tr: str = Field(description="e.g. 'Sağa dönün • Bağdat Caddesi'.")
    maneuver_type: ManeuverType
    modifier: ManeuverModifier | None = None
    street_name: str = ""
    distance_m: float = Field(ge=0.0)
    duration_s: float = Field(ge=0.0)
    location: list[float] = Field(min_length=2, max_length=2, description="Manoeuvre point as [lat, lon].")


class RouteOption(_Schema):
    """One OSRM alternative scored with the same per-cell XGBoost v003 travel time."""

    id: str = Field(description="Stable per OSRM alternative index, e.g. 'osrm-0'.")
    label: str = Field(description="Main road, e.g. 'D-100 Üzerinden'.")
    badge: str = Field(description="'En Hızlı (AI)' for the best route, else '+N dk'.")
    is_recommended: bool
    distance_km: float = Field(ge=0.0)
    duration_minutes: float = Field(ge=0.0)
    free_flow_minutes: float = Field(ge=0.0)
    delay_minutes: float = Field(ge=0.0)
    average_speed_kmh: float = Field(ge=0.0)
    congestion_ratio: float = Field(ge=0.0, le=1.0, description="Distance-weighted congestion, 0 = free flow.")
    segments: list[RouteSegment]
    stops: list[RouteStop]
    polyline: list[PolylinePoint]
    steps: list[NavigationStep] = Field(default_factory=list)


class RoutePredictResponse(_Schema):
    """Dynamic trip: distance, model travel time, and a congestion-coloured line.

    Top-level fields describe the AI-recommended (fastest) route; ``alternatives``
    lists every scored OSRM route, fastest first.
    """

    total_distance_km: float = Field(ge=0.0)
    predicted_duration_minutes: float = Field(ge=0.0)
    segments: list[RouteSegment]
    overall_congestion: float = Field(ge=0.0, le=100.0, description="Distance-weighted congestion, 0 = free flow.")
    polyline_coords: list[PolylinePoint]
    stops: list[RouteStop] = Field(default_factory=list)
    free_flow_duration_minutes: float = Field(default=0.0, ge=0.0)
    total_delay_minutes: float = Field(default=0.0, ge=0.0)
    routing_mode: RoutingMode = Field(
        default="osrm", description="'direct' when OSRM was unavailable and a straight line was scored."
    )
    model_name: str = "XGBoost v003"
    horizon_hours: int = Field(default=0, ge=0)
    departure_time: datetime | None = Field(default=None, description="Instant the speeds were scored for.")
    alternatives: list[RouteOption] = Field(default_factory=list)
    steps: list[NavigationStep] = Field(
        default_factory=list, description="Turn-by-turn manoeuvres of the recommended route."
    )


class PlaceHit(_Schema):
    name: str
    label: str = Field(description="Full Nominatim label.")
    lat: float
    lon: float


class PlaceSearchResponse(_Schema):
    results: list[PlaceHit]
