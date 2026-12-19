"""Named stops along a scored route and the per-leg model breakdown.

OSRM ``legs[].steps`` mark where the driver changes road or manoeuvres; each
road change becomes a stop. A straight-line fallback (OSRM unavailable) gets
evenly spaced "Ara Nokta" checkpoints instead.

Every stop carries the metrics of the leg that ends at it, integrated over the
geohash spans the leg crosses: leg time is ``sum(d_i / v_i)``, free-flow time
``sum(d_i / v_ff_i)``, and the leg speed is distance over time.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from app.schemas.route import RouteStop, StopCongestionLevel
from app.services.geohash import haversine_m

START_NAME = "Başlangıç Noktası"
END_NAME = "Varış Noktası"
MAX_INTERMEDIATE_STOPS = 12
MIN_STOP_GAP_M = 300.0
CHECKPOINT_SPACING_M = 2_500.0
MAX_CHECKPOINTS = 8

_ROUNDABOUT = {"roundabout", "rotary", "roundabout turn", "exit roundabout", "exit rotary"}
_TYPE_LABELS = {
    "on ramp": "Bağlantı Yolu Girişi",
    "off ramp": "Bağlantı Yolu Çıkışı",
    "fork": "Yol Ayrımı",
    "merge": "Birleşme",
}
_MODIFIER_LABELS = {
    "right": "Sağa Dönüş",
    "sharp right": "Keskin Sağa Dönüş",
    "slight right": "Hafif Sağa",
    "left": "Sola Dönüş",
    "sharp left": "Keskin Sola Dönüş",
    "slight left": "Hafif Sola",
    "uturn": "U Dönüşü",
}
_REF_SUFFIX = {"D": "Karayolu", "O": "Otoyolu"}
_CORRIDOR_REFS = {"O-2": "TEM", "E-80": "TEM", "E-5": "D-100", "O-7": "Kuzey Marmara Otoyolu"}
_REF_PATTERN = re.compile(r"^([A-Za-zÇĞİÖŞÜçğıöşü]+)[\s-]*(\d+[A-Za-z]?)$")


@dataclass(frozen=True, slots=True)
class Waypoint:
    name: str
    lat: float
    lon: float


@dataclass(frozen=True, slots=True)
class ScoredSpan:
    """One geohash segment laid out on the route's distance axis."""

    start_m: float
    end_m: float
    geohash: str
    speed_kmh: float
    free_flow_kmh: float
    source_label: str


def stop_congestion_level(congestion: float) -> StopCongestionLevel:
    if congestion < 30.0:
        return "smooth"
    if congestion < 60.0:
        return "moderate"
    return "heavy"


def cumulative_distances(coordinates: list[list[float]]) -> list[float]:
    """Distance in meters from the first ``[lon, lat]`` vertex to each vertex."""
    out = [0.0]
    for start, end in zip(coordinates, coordinates[1:]):
        out.append(out[-1] + haversine_m(start[1], start[0], end[1], end[0]))
    return out


def waypoints_from_osrm(route: dict) -> list[Waypoint]:
    """One waypoint per road change in ``route.legs[].steps`` (depart/arrive excluded)."""
    waypoints: list[Waypoint] = []
    last_key: str | None = None
    for leg in route.get("legs") or []:
        if not isinstance(leg, dict):
            continue
        for step in leg.get("steps") or []:
            if not isinstance(step, dict):
                continue
            maneuver = step.get("maneuver") if isinstance(step.get("maneuver"), dict) else {}
            kind = str(maneuver.get("type") or "")
            key = _road_key(step)
            if kind == "depart":
                last_key = key or last_key
                continue
            if kind == "arrive" or not key or key == last_key:
                continue
            location = maneuver.get("location")
            if not isinstance(location, (list, tuple)) or len(location) < 2:
                continue
            try:
                lon, lat = float(location[0]), float(location[1])
            except (TypeError, ValueError):
                continue
            last_key = key
            waypoints.append(Waypoint(_stop_name(step, kind, maneuver), lat, lon))
    return waypoints


def ranked_roads(route: dict) -> tuple[str, ...]:
    """Road names of an OSRM route ordered by driven distance, as short corridor labels."""
    totals: dict[str, float] = {}
    for leg in route.get("legs") or []:
        if not isinstance(leg, dict):
            continue
        for step in leg.get("steps") or []:
            if not isinstance(step, dict):
                continue
            label = _corridor_label(step)
            if not label:
                continue
            try:
                distance = float(step.get("distance") or 0.0)
            except (TypeError, ValueError):
                distance = 0.0
            totals[label] = totals.get(label, 0.0) + distance
    return tuple(label for label, _ in sorted(totals.items(), key=lambda item: item[1], reverse=True))


def place_waypoints(
    coordinates: list[list[float]], cumulative: list[float], waypoints: list[Waypoint]
) -> list[tuple[float, Waypoint]]:
    """Distance along the line for each waypoint, searching forward from the previous one."""
    placed: list[tuple[float, Waypoint]] = []
    cursor = 0
    for waypoint in waypoints:
        cos_lat = math.cos(math.radians(waypoint.lat))
        best_index, best_score = cursor, math.inf
        for index in range(cursor, len(coordinates)):
            lon, lat = coordinates[index]
            score = ((lon - waypoint.lon) * cos_lat) ** 2 + (lat - waypoint.lat) ** 2
            if score < best_score:
                best_index, best_score = index, score
        cursor = best_index
        lon, lat = coordinates[best_index]
        placed.append((cumulative[best_index], Waypoint(waypoint.name, lat, lon)))
    return placed


def even_checkpoints(coordinates: list[list[float]], cumulative: list[float]) -> list[tuple[float, Waypoint]]:
    """Evenly spaced "Ara Nokta N" stops for a line without OSRM steps."""
    total = cumulative[-1]
    count = min(MAX_CHECKPOINTS, max(1, round(total / CHECKPOINT_SPACING_M)))
    out: list[tuple[float, Waypoint]] = []
    for number in range(1, count + 1):
        distance = total * number / (count + 1)
        lat, lon = _point_at(coordinates, cumulative, distance)
        out.append((distance, Waypoint(f"Ara Nokta {number}", lat, lon)))
    return out


def build_stops(
    coordinates: list[list[float]],
    cumulative: list[float],
    spans: list[ScoredSpan],
    intermediate: list[tuple[float, Waypoint]],
) -> list[RouteStop]:
    """Start, spaced intermediate waypoints, and destination with leg metrics."""
    total = cumulative[-1]
    start = Waypoint(START_NAME, coordinates[0][1], coordinates[0][0])
    end = Waypoint(END_NAME, coordinates[-1][1], coordinates[-1][0])
    points = [(0.0, start), *_thin(intermediate, total), (total, end)]

    stops: list[RouteStop] = []
    arrival = 0.0
    previous = 0.0
    for index, (distance, waypoint) in enumerate(points):
        if index == 0:
            span = spans[0]
            leg_km, minutes, free_minutes = 0.0, 0.0, 0.0
            speed, free_flow, cell, source = span.speed_kmh, span.free_flow_kmh, span.geohash, span.source_label
        else:
            leg_km, minutes, free_minutes, span = _integrate(spans, previous, distance)
            if minutes > 0 and leg_km > 0:
                speed = leg_km / (minutes / 60.0)
                free_flow = leg_km / (free_minutes / 60.0) if free_minutes > 0 else speed
            else:
                speed, free_flow = span.speed_kmh, span.free_flow_kmh
            cell, source = span.geohash, span.source_label
        arrival += minutes
        free_flow = max(free_flow, speed)
        congestion = min(max((1.0 - speed / free_flow) * 100.0, 0.0), 100.0) if free_flow > 0 else 0.0
        stops.append(
            RouteStop(
                stop_index=index,
                name=waypoint.name,
                lat=round(waypoint.lat, 6),
                lon=round(waypoint.lon, 6),
                distance_from_start_km=round(distance / 1000.0, 3),
                segment_distance_km=round(leg_km, 3),
                predicted_speed_kmh=round(speed, 1),
                free_flow_speed_kmh=round(free_flow, 1),
                congestion_pct=round(congestion, 1),
                congestion_level=stop_congestion_level(congestion),
                estimated_arrival_min=round(arrival, 2),
                delay_min=round(max(minutes - free_minutes, 0.0), 2),
                geohash=cell,
                prediction_source=source,
            )
        )
        previous = distance
    return stops


def _integrate(spans: list[ScoredSpan], start_m: float, end_m: float) -> tuple[float, float, float, ScoredSpan]:
    """Leg km, model minutes, free-flow minutes, and the span covering most of the leg."""
    distance_m = 0.0
    minutes = 0.0
    free_minutes = 0.0
    dominant = _span_at(spans, end_m)
    dominant_m = 0.0
    for span in spans:
        overlap = min(span.end_m, end_m) - max(span.start_m, start_m)
        if overlap <= 0:
            continue
        km = overlap / 1000.0
        distance_m += overlap
        minutes += km / span.speed_kmh * 60.0
        free_minutes += km / max(span.free_flow_kmh, span.speed_kmh) * 60.0
        if overlap > dominant_m:
            dominant, dominant_m = span, overlap
    return distance_m / 1000.0, minutes, free_minutes, dominant


def _span_at(spans: list[ScoredSpan], distance: float) -> ScoredSpan:
    for span in spans:
        if span.start_m <= distance <= span.end_m:
            return span
    return spans[-1]


def _thin(points: list[tuple[float, Waypoint]], total: float) -> list[tuple[float, Waypoint]]:
    """Drop stops crowding a neighbour or the ends, then cap the count evenly."""
    gap = max(MIN_STOP_GAP_M, total / 40.0)
    kept: list[tuple[float, Waypoint]] = []
    previous = 0.0
    for distance, waypoint in sorted(points, key=lambda item: item[0]):
        if distance - previous < gap or total - distance < gap:
            continue
        kept.append((distance, waypoint))
        previous = distance
    if len(kept) <= MAX_INTERMEDIATE_STOPS:
        return kept
    last = len(kept) - 1
    picks = sorted({round(i * last / (MAX_INTERMEDIATE_STOPS - 1)) for i in range(MAX_INTERMEDIATE_STOPS)})
    return [kept[i] for i in picks]


def _point_at(coordinates: list[list[float]], cumulative: list[float], distance: float) -> tuple[float, float]:
    """``(lat, lon)`` at ``distance`` meters along the line."""
    for index in range(1, len(coordinates)):
        if cumulative[index] >= distance:
            span = cumulative[index] - cumulative[index - 1]
            ratio = 0.0 if span <= 0 else (distance - cumulative[index - 1]) / span
            lon0, lat0 = coordinates[index - 1]
            lon1, lat1 = coordinates[index]
            return lat0 + (lat1 - lat0) * ratio, lon0 + (lon1 - lon0) * ratio
    return coordinates[-1][1], coordinates[-1][0]


def _corridor_label(step: dict) -> str:
    """'D-100', 'TEM', 'Sahil Yolu', else the ref or street name."""
    name = str(step.get("name") or "").strip()
    lowered = name.casefold()
    if "sahil" in lowered or "kennedy" in lowered or "kenedi" in lowered:
        return "Sahil Yolu"
    if "tem " in f"{lowered} " or "transit avrupa" in lowered:
        return "TEM"
    ref = str(step.get("ref") or "").split(";")[0].strip()
    match = _REF_PATTERN.match(ref) if ref else None
    if match is not None:
        code = f"{match.group(1).upper()}-{match.group(2)}"
        return _CORRIDOR_REFS.get(code, code)
    if "d-100" in lowered or "d100" in lowered or lowered.startswith("e-5") or lowered.startswith("e5"):
        return "D-100"
    return name or ref


def _road_key(step: dict) -> str:
    ref = str(step.get("ref") or "").strip()
    name = str(step.get("name") or "").strip()
    return (ref or name).casefold()


def _stop_name(step: dict, kind: str, maneuver: dict) -> str:
    parts: list[str] = []
    ref = _ref_label(str(step.get("ref") or ""))
    name = str(step.get("name") or "").strip()
    for part in (ref, name, _maneuver_label(kind, str(maneuver.get("modifier") or ""))):
        if part and part not in parts:
            parts.append(part)
    return " / ".join(parts)


def _ref_label(raw: str) -> str:
    first = raw.split(";")[0].strip()
    if not first:
        return ""
    match = _REF_PATTERN.match(first)
    if match is None:
        return first
    prefix = match.group(1).upper()
    label = f"{prefix}-{match.group(2)}"
    suffix = _REF_SUFFIX.get(prefix)
    return f"{label} {suffix}" if suffix else label


def _maneuver_label(kind: str, modifier: str) -> str:
    if kind in _ROUNDABOUT:
        return "Döner Kavşak"
    if kind in _TYPE_LABELS:
        return _TYPE_LABELS[kind]
    if kind in ("turn", "end of road"):
        return _MODIFIER_LABELS.get(modifier, "")
    return ""
