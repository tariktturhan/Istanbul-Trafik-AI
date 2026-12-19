"""OSRM driving routes scored with the XGBoost v003 geohash inventory.

Public OSRM returns a GeoJSON line. Consecutive vertices that fall in the same
precision-6 cell (snapped to the nearest trained cell when the raw cell is not
in the 2,458-cell inventory) become one segment. Travel time is
``t_i = d_i / v_i`` with ``v_i = road_i × (cell speed / cell free-flow)``:
``road_i`` is OSRM's road-type-aware free-flow speed over the segment and the
ratio is the congestion :func:`estimate_cell_speeds` predicts for the scored
hour. Cell speeds alone are area averages (side streets included), so they
cannot tell a motorway from the streets around it. Without OSRM speeds
(straight-line fallback) ``v_i`` is the cell speed.

Congestion uses the same free-flow ratio as corridor forecasts
(``1 - speed / reference``):

* green — smooth, index < 30
* orange — moderate, index < 60
* red — heavy, index >= 60

Named stops (OSRM road changes, or evenly spaced checkpoints on the
straight-line fallback) carry the per-leg breakdown; see ``route_stops``.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import httpx

from app.schemas.route import (
    CongestionLevel,
    NavigationStep,
    PlaceHit,
    PlaceSearchResponse,
    PolylinePoint,
    RouteOption,
    RoutePredictResponse,
    RouteSegment,
    RoutingMode,
)
from app.services.geohash import encode, haversine_m, neighbors, path_length_m
from app.services.inference import TrafficInferenceService, congestion_percent
from app.services.navigation_steps import direct_steps, navigation_steps_from_osrm
from app.services.route_stops import (
    ScoredSpan,
    Waypoint,
    build_stops,
    cumulative_distances,
    even_checkpoints,
    place_waypoints,
    ranked_roads,
    waypoints_from_osrm,
)
from app.services.segment_speeds import CellPrior, CellSpeedEstimate, cached_cell_speeds, cell_priors

logger = logging.getLogger(__name__)

OSRM_ROUTE_URL = "https://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}"
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "IstanbulTrafficAI/0.4 (route prediction; local research)"

# Covers the frozen cell inventory (European side through Gebze) with a small margin.
ISTANBUL_MIN_LAT = 40.70
ISTANBUL_MAX_LAT = 41.45
ISTANBUL_MIN_LON = 27.85
ISTANBUL_MAX_LON = 29.80

MIN_TRIP_M = 30.0
MIN_SEGMENT_M = 40.0
SNAP_METERS = 2_200.0
MAX_ALTERNATIVES = 3
DUPLICATE_JACCARD = 0.9
OSRM_CACHE_MAX_ENTRIES = 128
OSRM_CACHE_TTL_SECONDS = 300.0
OSRM_CACHE_DECIMALS = 4
# Bounds for the road-based segment speed (OSRM free flow × cell congestion ratio).
MIN_ROAD_SPEED_KMH = 5.0
MAX_ROAD_SPEED_KMH = 130.0
MIN_CONGESTION_RATIO = 0.1
# Walk OSRM edges at this spacing to catch mid-chord geohash (or snap) changes.
_EDGE_SAMPLE_M = 25.0
_OSRM_TIMEOUT = httpx.Timeout(8.0, connect=5.0)


class RoutingError(Exception):
    """A route or search request that should become an HTTP error."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass
class _Draft:
    geohash: str
    coordinates: list[list[float]]
    distance_m: float = 0.0
    native: bool = True
    """False when no vertex lies inside the cell itself (snapped onto a neighbour)."""


@dataclass(frozen=True, slots=True)
class OsrmRoute:
    coordinates: list[list[float]]
    waypoints: list[Waypoint]
    roads: tuple[str, ...] = ()
    """Main road labels by driven distance (for 'D-100 Üzerinden')."""
    index: int = 0
    """Position in the OSRM response; keeps option ids stable across horizons."""
    steps: tuple[NavigationStep, ...] = ()
    """Turn-by-turn manoeuvres; empty for the straight-line fallback."""
    edge_speeds_kmh: tuple[float | None, ...] = ()
    """OSRM free-flow speed per edge of ``coordinates`` (road-type aware); empty when unknown."""


@dataclass
class _CellIndex:
    """Trained-cell centres for snapping a raw geohash onto the inventory."""

    cells: dict[str, tuple[float, float]]
    buckets: dict[tuple[int, int], list[tuple[str, tuple[float, float]]]] = field(default_factory=dict)

    @classmethod
    def from_priors(cls, priors: dict[str, CellPrior]) -> _CellIndex:
        cells = {cell: (prior.lat, prior.lon) for cell, prior in priors.items()}
        buckets: dict[tuple[int, int], list[tuple[str, tuple[float, float]]]] = {}
        for cell, coord in cells.items():
            buckets.setdefault(_bucket(coord[0], coord[1]), []).append((cell, coord))
        return cls(cells, buckets)

    def snap(self, latitude: float, longitude: float, cache: dict[str, str]) -> str:
        raw = encode(latitude, longitude, 6)
        cached = cache.get(raw)
        if cached is not None:
            return cached
        snapped = raw if not self.cells or raw in self.cells else self._nearest(raw, latitude, longitude)
        cache[raw] = snapped
        return snapped

    def _nearest(self, raw: str, latitude: float, longitude: float) -> str:
        best: str | None = None
        best_d = SNAP_METERS
        seen: set[str] = set()
        for candidate in neighbors(raw):
            seen.add(candidate)
            coord = self.cells.get(candidate)
            if coord is None:
                continue
            distance = haversine_m(latitude, longitude, coord[0], coord[1])
            if distance < best_d:
                best, best_d = candidate, distance
        lat_key, lon_key = _bucket(latitude, longitude)
        for d_lat in range(-3, 4):
            for d_lon in range(-3, 4):
                for candidate, coord in self.buckets.get((lat_key + d_lat, lon_key + d_lon), ()):
                    if candidate in seen:
                        continue
                    distance = haversine_m(latitude, longitude, coord[0], coord[1])
                    if distance < best_d:
                        best, best_d = candidate, distance
        return best if best is not None else raw


def congestion_level(congestion: float) -> CongestionLevel:
    """Green smooth, orange moderate, red heavy."""
    if congestion < 30.0:
        return "green"
    if congestion < 60.0:
        return "orange"
    return "red"


def in_istanbul(lat: float, lon: float) -> bool:
    return ISTANBUL_MIN_LAT <= lat <= ISTANBUL_MAX_LAT and ISTANBUL_MIN_LON <= lon <= ISTANBUL_MAX_LON


def split_linestring(coordinates: list[list[float]], index: _CellIndex) -> list[_Draft]:
    """Group a road-snapped line into geohash segments that share their boundary vertex.

    Every original OSRM vertex is kept. When an edge crosses into another snapped
    cell mid-chord, an interpolated point is inserted so the coloured polyline
    stays on the road instead of jumping at the next vertex.
    """
    cache: dict[str, str] = {}
    points = densify_at_cell_boundaries(coordinates, index, cache)
    if len(points) < 2:
        raise RoutingError(422, "Rota geometrisi çok kısa.")
    cell = index.snap(points[0][1], points[0][0], cache)
    native = encode(points[0][1], points[0][0], 6) == cell
    current = [points[0]]
    drafts: list[_Draft] = []
    for point in points[1:]:
        nxt = index.snap(point[1], point[0], cache)
        inside = encode(point[1], point[0], 6) == nxt
        if nxt != cell:
            current.append(point)
            drafts.append(_Draft(cell, current, path_length_m(current), native))
            cell = nxt
            current = [point]
            native = inside
        else:
            current.append(point)
            native = native or inside
    if len(current) >= 2:
        drafts.append(_Draft(cell, current, path_length_m(current), native))
    return _coalesce_short(drafts)


def densify_at_cell_boundaries(
    coordinates: list[list[float]],
    index: _CellIndex,
    cache: dict[str, str] | None = None,
) -> list[list[float]]:
    """Keep every OSRM vertex; insert interpolated points at mid-edge cell changes."""
    points = _dedupe(coordinates)
    if len(points) < 2:
        return points
    snap_cache = cache if cache is not None else {}
    out: list[list[float]] = [points[0]]
    for end in points[1:]:
        _append_densified_edge(out, out[-1], end, index, snap_cache)
    return out


def _append_densified_edge(
    out: list[list[float]],
    start: list[float],
    end: list[float],
    index: _CellIndex,
    cache: dict[str, str],
) -> None:
    distance = haversine_m(start[1], start[0], end[1], end[0])
    if distance < 0.5:
        if out[-1][0] != end[0] or out[-1][1] != end[1]:
            out.append(end)
        return
    samples = max(1, int(math.ceil(distance / _EDGE_SAMPLE_M)))
    prev_cell = index.snap(start[1], start[0], cache)
    prev_t = 0.0
    for step in range(1, samples + 1):
        t = 1.0 if step == samples else step / samples
        lon = start[0] + (end[0] - start[0]) * t
        lat = start[1] + (end[1] - start[1]) * t
        cell = index.snap(lat, lon, cache)
        if cell != prev_cell:
            crossing = _cell_boundary_point(start, end, prev_t, t, prev_cell, index, cache)
            if crossing is not None and haversine_m(out[-1][1], out[-1][0], crossing[1], crossing[0]) > 0.4:
                out.append(crossing)
            prev_cell = cell
        prev_t = t
    if out[-1][0] != end[0] or out[-1][1] != end[1]:
        out.append(end)


def _cell_boundary_point(
    start: list[float],
    end: list[float],
    t0: float,
    t1: float,
    cell0: str,
    index: _CellIndex,
    cache: dict[str, str],
) -> list[float] | None:
    """Binary-search the first point on ``start→end`` that leaves ``cell0``."""
    lo, hi = t0, t1
    for _ in range(28):
        mid = (lo + hi) / 2.0
        lon = start[0] + (end[0] - start[0]) * mid
        lat = start[1] + (end[1] - start[1]) * mid
        if index.snap(lat, lon, cache) == cell0:
            lo = mid
        else:
            hi = mid
    lon = start[0] + (end[0] - start[0]) * hi
    lat = start[1] + (end[1] - start[1]) * hi
    if index.snap(lat, lon, cache) == cell0:
        return None
    return [lon, lat]


def _line_from_drafts(drafts: list[_Draft]) -> list[list[float]]:
    """Full road line reconstructed from coloured segments (shared join vertices once)."""
    if not drafts:
        return []
    line = [drafts[0].coordinates[0]]
    for draft in drafts:
        line.extend(draft.coordinates[1:])
    return line


def prediction_source_label(estimate: CellSpeedEstimate, native: bool) -> str:
    if estimate.source == "xgboost":
        return "XGBoost v003 (Canlı Hücre)" if native else "XGBoost v003 (Komşu Hücre)"
    if estimate.source == "profile":
        return "Tarihsel Saat Profili"
    return "Şehir Geneli Varsayılan Hız"


def build_route_from_geometry(
    inference: TrafficInferenceService,
    coordinates: list[list[float]],
    departure: datetime | None = None,
    waypoints: list[Waypoint] | None = None,
    routing_mode: RoutingMode = "osrm",
    lead_hours: int = 0,
) -> RoutePredictResponse:
    """Score one line with per-cell speeds and congestion colours.

    ``waypoints`` are OSRM road changes; without them the stops are evenly
    spaced checkpoints. ``lead_hours`` is how far ``departure`` lies past the
    live hour (the route horizon).
    """
    return build_route_alternatives(
        inference, [OsrmRoute(coordinates, waypoints or [])], departure, routing_mode, lead_hours
    )


@dataclass
class RouteGeometry:
    """OSRM alternatives plus their geohash split, computed once and reused across horizons."""

    routes: list[OsrmRoute]
    mode: RoutingMode = "osrm"
    _split: list[tuple[OsrmRoute, list[_Draft]]] | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def split(self, inference: TrafficInferenceService) -> list[tuple[OsrmRoute, list[_Draft]]]:
        with self._lock:
            if self._split is None:
                self._split = _split_routes(_cell_index(inference), self.routes)
            return self._split

    def cells(self, inference: TrafficInferenceService) -> list[str]:
        return [draft.geohash for _, drafts in self.split(inference) for draft in drafts]


def _split_routes(index: _CellIndex, routes: list[OsrmRoute]) -> list[tuple[OsrmRoute, list[_Draft]]]:
    split: list[tuple[OsrmRoute, list[_Draft]]] = []
    failure: RoutingError | None = None
    for route in routes:
        try:
            drafts = split_linestring(route.coordinates, index)
        except RoutingError as exc:
            failure = exc
            continue
        if drafts:
            split.append((route, drafts))
    if not split:
        raise failure or RoutingError(422, "Rota geometrisi çok kısa.")
    return split


def _cell_index(inference: TrafficInferenceService) -> _CellIndex:
    """Snapping index over the trained cells, cached on the handover model like the priors."""
    handover = inference.handover
    cached = getattr(handover, "_route_cell_index", None) if handover is not None else None
    if isinstance(cached, _CellIndex):
        return cached
    index = _CellIndex.from_priors(cell_priors(handover))
    if handover is not None:
        handover._route_cell_index = index  # type: ignore[attr-defined]
    return index


def build_route_alternatives(
    inference: TrafficInferenceService,
    routes: list[OsrmRoute] | RouteGeometry,
    departure: datetime | None = None,
    routing_mode: RoutingMode = "osrm",
    lead_hours: int = 0,
) -> RoutePredictResponse:
    """Score every route with the same cell speeds; the fastest fills the top-level fields.

    Speeds are estimated once for the union of cells, so a cell shared by two
    alternatives has one XGBoost v003 prediction.
    """
    geometry = routes if isinstance(routes, RouteGeometry) else RouteGeometry(list(routes), routing_mode)
    routing_mode = geometry.mode
    split = geometry.split(inference)
    speeds = cached_cell_speeds(inference, geometry.cells(inference), departure, lead_hours)

    scored = sorted(
        (_score_route(route, drafts, speeds) for route, drafts in split),
        key=lambda item: item.body.predicted_duration_minutes,
    )
    options = _route_options(scored, routing_mode)
    handover = inference.handover
    return scored[0].body.model_copy(
        update={
            "routing_mode": routing_mode,
            "model_name": str(getattr(handover, "display_name", None) or "XGBoost v003"),
            "alternatives": options,
        }
    )


@dataclass(frozen=True, slots=True)
class _ScoredRoute:
    route: OsrmRoute
    body: RoutePredictResponse


def _score_route(route: OsrmRoute, drafts: list[_Draft], speeds: dict[str, CellSpeedEstimate]) -> _ScoredRoute:
    coordinates = route.coordinates
    waypoints = route.waypoints
    segments: list[RouteSegment] = []
    spans: list[ScoredSpan] = []
    total_m = 0.0
    total_minutes = 0.0
    free_flow_minutes = 0.0
    weighted_congestion = 0.0
    # Raw OSRM vertices: edge speeds align with them; repeated vertices are zero-length edges.
    road_free_flow = draft_free_flow_speeds(coordinates, route.edge_speeds_kmh, drafts)
    for draft, road_kmh in zip(drafts, road_free_flow, strict=True):
        estimate = speeds[draft.geohash]
        distance_km = draft.distance_m / 1000.0
        speed_kmh, free_flow_kmh = segment_speed(estimate, road_kmh)
        minutes = (distance_km / speed_kmh) * 60.0
        congestion = congestion_percent(speed_kmh, free_flow_kmh)
        spans.append(
            ScoredSpan(
                start_m=total_m,
                end_m=total_m + draft.distance_m,
                geohash=draft.geohash,
                speed_kmh=speed_kmh,
                free_flow_kmh=free_flow_kmh,
                source_label=prediction_source_label(estimate, draft.native),
            )
        )
        total_m += draft.distance_m
        total_minutes += minutes
        free_flow_minutes += (distance_km / free_flow_kmh) * 60.0
        weighted_congestion += congestion * draft.distance_m
        segments.append(
            RouteSegment(
                coordinates=[[round(lon, 6), round(lat, 6)] for lon, lat in draft.coordinates],
                speed_kmh=round(speed_kmh, 1),
                congestion_level=congestion_level(congestion),
            )
        )

    overall = 0.0 if total_m <= 0 else weighted_congestion / total_m
    logger.info(
        "Route %d segments, %.2f km, %.1f min, congestion %.0f (xgboost %d)",
        len(segments),
        total_m / 1000.0,
        total_minutes,
        overall,
        sum(1 for draft in drafts if speeds[draft.geohash].source == "xgboost"),
    )
    # Same densified road line the coloured segments use (OSRM verts + cell-boundary splits).
    line = _line_from_drafts(drafts) or _dedupe(coordinates)
    cumulative = cumulative_distances(line)
    # Span ends come from per-segment lengths; pin the axis to the same total.
    cumulative[-1] = total_m
    intermediate = (
        place_waypoints(line, cumulative, waypoints) if waypoints else even_checkpoints(line, cumulative)
    )
    body = RoutePredictResponse(
        total_distance_km=round(total_m / 1000.0, 3),
        predicted_duration_minutes=round(total_minutes, 1),
        segments=segments,
        overall_congestion=round(min(max(overall, 0.0), 100.0), 1),
        polyline_coords=[PolylinePoint(latitude=round(lat, 6), longitude=round(lon, 6)) for lon, lat in line],
        stops=build_stops(line, cumulative, spans, intermediate),
        free_flow_duration_minutes=round(free_flow_minutes, 1),
        total_delay_minutes=round(max(total_minutes - free_flow_minutes, 0.0), 1),
        steps=list(route.steps) or direct_steps(line, total_minutes * 60.0),
    )
    return _ScoredRoute(route, body)


def segment_speed(estimate: CellSpeedEstimate, road_free_flow_kmh: float | None) -> tuple[float, float]:
    """(driven km/h, free-flow km/h) for one segment.

    With an OSRM road speed, the road sets the free-flow base (a motorway is not a
    side street) and the cell model only supplies how congested the area is at
    the scored hour: ``speed = road × (cell speed / cell free-flow)``. Every
    horizon (+0/+1/+3/+6 h) reuses the same road base with its own cell ratio.
    Without one (straight-line fallback), the cell speed is used as before.
    """
    if road_free_flow_kmh is None or not math.isfinite(road_free_flow_kmh) or road_free_flow_kmh <= 0:
        return estimate.speed_kmh, max(estimate.reference_kmh, estimate.speed_kmh)
    base = min(max(road_free_flow_kmh, MIN_ROAD_SPEED_KMH), MAX_ROAD_SPEED_KMH)
    reference = estimate.reference_kmh if estimate.reference_kmh > 0 else estimate.speed_kmh
    ratio = min(max(estimate.speed_kmh / reference, MIN_CONGESTION_RATIO), 1.0) if reference > 0 else 1.0
    return max(base * ratio, MIN_ROAD_SPEED_KMH), base


def _route_options(scored: list[_ScoredRoute], routing_mode: RoutingMode) -> list[RouteOption]:
    """Fastest first; each label names a main road the faster routes have not claimed."""
    best = scored[0].body.predicted_duration_minutes
    used: set[str] = set()
    options: list[RouteOption] = []
    for rank, item in enumerate(scored):
        body = item.body
        road = next((name for name in item.route.roads if name not in used), None)
        if routing_mode == "direct":
            label = "Düz Hat (OSRM yanıt vermedi)"
        elif road:
            used.add(road)
            label = f"{road} Üzerinden"
        else:
            label = f"Alternatif {rank + 1}"
        extra = body.predicted_duration_minutes - best
        if rank == 0:
            badge = "En Hızlı (AI)"
        elif extra < 0.5:
            badge = "Benzer süre"
        else:
            badge = f"+{max(1, round(extra))} dk"
        minutes = body.predicted_duration_minutes
        options.append(
            RouteOption(
                id=f"osrm-{item.route.index}",
                label=label,
                badge=badge,
                is_recommended=rank == 0,
                distance_km=body.total_distance_km,
                duration_minutes=minutes,
                free_flow_minutes=body.free_flow_duration_minutes,
                delay_minutes=body.total_delay_minutes,
                average_speed_kmh=round(body.total_distance_km / (minutes / 60.0), 1) if minutes > 0 else 0.0,
                congestion_ratio=round(body.overall_congestion / 100.0, 3),
                segments=body.segments,
                stops=body.stops,
                polyline=body.polyline_coords,
                steps=body.steps,
            )
        )
    return options


async def predict_driving_route(
    inference: TrafficInferenceService,
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    departure: datetime | None = None,
    horizon_hours: int = 0,
) -> RoutePredictResponse:
    """Query OSRM, then score the line on a worker thread.

    ``horizon_hours`` shifts the departure (default now) so every cell's model
    and profile lookup uses that later hour and weekday.
    """
    import asyncio

    _validate_endpoints(start_lat, start_lon, end_lat, end_lon)
    base = departure if departure is not None else datetime.now(ZoneInfo(inference.settings.timezone))
    scored_at = base + timedelta(hours=horizon_hours)
    key = osrm_cache_key(start_lat, start_lon, end_lat, end_lon)
    geometry = _OSRM_CACHE.get(key)
    if geometry is None:
        try:
            async with httpx.AsyncClient(timeout=_OSRM_TIMEOUT, headers=_headers()) as client:
                routes = await fetch_osrm_routes(start_lat, start_lon, end_lat, end_lon, client=client)
            geometry = RouteGeometry(routes)
            _OSRM_CACHE.put(key, geometry)
        except RoutingError as exc:
            if exc.status_code < 500:
                raise
            logger.warning("OSRM unavailable (%s); scoring a direct fallback line", exc.detail)
            fallback = OsrmRoute(_direct_fallback_line(start_lon, start_lat, end_lon, end_lat), [])
            geometry = RouteGeometry([fallback], "direct")
    else:
        logger.info("OSRM cache hit %s (h=%d)", key, horizon_hours)
    started = time.perf_counter()
    body = await asyncio.to_thread(build_route_alternatives, inference, geometry, scored_at, geometry.mode, horizon_hours)
    logger.info("Route scored for h=%d in %.0f ms", horizon_hours, (time.perf_counter() - started) * 1000.0)
    if inference.settings.route_horizon_prefetch:
        _prefetch_horizons(inference, geometry, base, horizon_hours)
    return body.model_copy(update={"horizon_hours": horizon_hours, "departure_time": scored_at})


ROUTE_HORIZONS = (0, 1, 3, 6)
# One worker: warm-ups queue behind each other instead of competing with live requests for the GIL.
_PREFETCH_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="route-horizon-prefetch")
_PREFETCH_PENDING: set[tuple[int, str]] = set()
_PREFETCH_LOCK = threading.Lock()


def _prefetch_horizons(
    inference: TrafficInferenceService, geometry: RouteGeometry, base: datetime, served: int
) -> None:
    """Score the other horizons' cell speeds in the background so a horizon tap only re-assembles."""
    hour = base.replace(minute=0, second=0, microsecond=0).isoformat()
    token = (id(geometry), hour)
    with _PREFETCH_LOCK:
        if token in _PREFETCH_PENDING:
            return
        _PREFETCH_PENDING.add(token)
    # Nearest horizons first: they are the likeliest next tap.
    order = sorted((h for h in ROUTE_HORIZONS if h != served), key=lambda h: (abs(h - served), h))

    def warm() -> None:
        try:
            cells = geometry.cells(inference)
            for lead in order:
                cached_cell_speeds(inference, cells, base + timedelta(hours=lead), lead)
        except Exception:
            logger.exception("Route horizon prefetch failed")
        finally:
            with _PREFETCH_LOCK:
                _PREFETCH_PENDING.discard(token)

    _PREFETCH_POOL.submit(warm)


def osrm_cache_key(start_lat: float, start_lon: float, end_lat: float, end_lon: float) -> tuple[float, ...]:
    """~11 m rounding, the same 4 decimals the mobile horizon cache uses."""
    return tuple(round(value, OSRM_CACHE_DECIMALS) for value in (start_lat, start_lon, end_lat, end_lon))


class _TtlLru:
    """Small LRU with per-entry expiry; single event loop, so no locking."""

    def __init__(self, max_entries: int, ttl_seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[tuple[float, ...], tuple[float, RouteGeometry]] = OrderedDict()

    def get(self, key: tuple[float, ...]) -> RouteGeometry | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, geometry = entry
        if self._clock() >= expires_at:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return geometry

    def put(self, key: tuple[float, ...], geometry: RouteGeometry) -> None:
        self._entries[key] = (self._clock() + self.ttl_seconds, geometry)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


# OSRM-only: the direct fallback is never cached, so the next request retries OSRM.
_OSRM_CACHE = _TtlLru(OSRM_CACHE_MAX_ENTRIES, OSRM_CACHE_TTL_SECONDS)


def clear_osrm_cache() -> None:
    _OSRM_CACHE.clear()


async def search_places(query: str) -> PlaceSearchResponse:
    """Nominatim text search restricted to the Istanbul bounding box."""
    text = query.strip()
    if len(text) < 2:
        return PlaceSearchResponse(results=[])
    async with httpx.AsyncClient(timeout=httpx.Timeout(12.0, connect=5.0), headers=_headers()) as client:
        hits = await fetch_place_hits(text, client=client)
    return PlaceSearchResponse(results=hits)


async def fetch_osrm_routes(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    *,
    client: httpx.AsyncClient,
) -> list[OsrmRoute]:
    """Up to three distinct driving routes from public OSRM (alternatives, full GeoJSON, steps)."""
    url = OSRM_ROUTE_URL.format(
        lon1=f"{start_lon:.6f}",
        lat1=f"{start_lat:.6f}",
        lon2=f"{end_lon:.6f}",
        lat2=f"{end_lat:.6f}",
    )
    payload = await _get_json(
        client,
        url,
        {
            "overview": "full",
            "geometries": "geojson",
            "steps": "true",
            "annotations": "distance,duration",
            "alternatives": str(MAX_ALTERNATIVES),
        },
        "Rota servisine ulaşılamadı.",
    )
    if not isinstance(payload, dict) or payload.get("code") != "Ok":
        raise RoutingError(422, "Bu iki nokta arasında sürüş rotası bulunamadı.")
    found: list[OsrmRoute] = []
    for position, raw in enumerate(payload.get("routes") or []):
        if not isinstance(raw, dict):
            continue
        coordinates = _route_coordinates(raw)
        if len(coordinates) < 2:
            continue
        found.append(
            OsrmRoute(
                coordinates,
                waypoints_from_osrm(raw),
                ranked_roads(raw),
                position,
                tuple(navigation_steps_from_osrm(raw)),
                osrm_edge_speeds(raw, len(coordinates)),
            )
        )
    if not found:
        raise RoutingError(422, "Bu iki nokta arasında sürüş rotası bulunamadı.")
    return distinct_routes(found)[:MAX_ALTERNATIVES]


def distinct_routes(routes: list[OsrmRoute]) -> list[OsrmRoute]:
    """Drop alternatives that share almost every ~150 m cell with an earlier route."""
    kept: list[tuple[OsrmRoute, set[str]]] = []
    for route in routes:
        cells = {encode(lat, lon, 7) for lon, lat in route.coordinates}
        duplicate = any(
            len(cells & other) / max(len(cells | other), 1) >= DUPLICATE_JACCARD for _, other in kept
        )
        if not duplicate:
            kept.append((route, cells))
    return [route for route, _ in kept]


async def fetch_place_hits(query: str, *, client: httpx.AsyncClient) -> list[PlaceHit]:
    viewbox = f"{ISTANBUL_MIN_LON},{ISTANBUL_MAX_LAT},{ISTANBUL_MAX_LON},{ISTANBUL_MIN_LAT}"
    payload = await _get_json(
        client,
        NOMINATIM_SEARCH_URL,
        {
            "q": query,
            "format": "jsonv2",
            "limit": 6,
            "countrycodes": "tr",
            "viewbox": viewbox,
            "bounded": 1,
            "addressdetails": 0,
        },
        "Adres araması şu an kullanılamıyor.",
    )
    if not isinstance(payload, list):
        raise RoutingError(502, "Adres araması şu an kullanılamıyor.")
    hits: list[PlaceHit] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        try:
            lat = float(item["lat"])
            lon = float(item["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not in_istanbul(lat, lon):
            continue
        label = str(item.get("display_name") or "").strip()
        name = str(item.get("name") or "").strip() or (label.split(",")[0].strip() if label else "")
        if not name:
            continue
        hits.append(PlaceHit(name=name, label=label or name, lat=lat, lon=lon))
    return hits


def _validate_endpoints(start_lat: float, start_lon: float, end_lat: float, end_lon: float) -> None:
    if not in_istanbul(start_lat, start_lon) or not in_istanbul(end_lat, end_lon):
        raise RoutingError(422, "Başlangıç ve varış İstanbul içinde olmalı.")
    if haversine_m(start_lat, start_lon, end_lat, end_lon) < MIN_TRIP_M:
        raise RoutingError(422, "Başlangıç ve varış birbirine çok yakın.")


def _route_coordinates(route: dict) -> list[list[float]]:
    geometry = route.get("geometry") if isinstance(route.get("geometry"), dict) else {}
    coordinates = _as_positions(geometry.get("coordinates"))
    if len(coordinates) >= 2:
        return coordinates
    collected: list[list[float]] = []
    for leg in route.get("legs") or []:
        if not isinstance(leg, dict):
            continue
        for step in leg.get("steps") or []:
            if not isinstance(step, dict):
                continue
            step_geometry = step.get("geometry") if isinstance(step.get("geometry"), dict) else {}
            collected.extend(_as_positions(step_geometry.get("coordinates")))
    return _dedupe(collected)


def osrm_edge_speeds(route: dict, coordinate_count: int) -> tuple[float | None, ...]:
    """Free-flow km/h per geometry edge from OSRM ``annotation`` distance/duration.

    Empty when the annotation is missing or does not line up with the geometry,
    so scoring falls back to cell speeds alone.
    """
    speeds: list[float | None] = []
    for leg in route.get("legs") or []:
        annotation = leg.get("annotation") if isinstance(leg, dict) else None
        if not isinstance(annotation, dict):
            return ()
        distances = annotation.get("distance")
        durations = annotation.get("duration")
        if not isinstance(distances, list) or not isinstance(durations, list) or len(distances) != len(durations):
            return ()
        for distance, duration in zip(distances, durations, strict=True):
            try:
                d, t = float(distance), float(duration)
            except (TypeError, ValueError):
                return ()
            speeds.append(d / t * 3.6 if d > 0 and t > 0 else None)
    if len(speeds) != coordinate_count - 1 or not any(speed is not None for speed in speeds):
        return ()
    return tuple(speeds)


def draft_free_flow_speeds(
    coordinates: list[list[float]], edge_speeds: tuple[float | None, ...], drafts: list[_Draft]
) -> list[float | None]:
    """Time-weighted OSRM free-flow km/h over each draft's stretch of the line.

    Drafts are consecutive pieces of the same line (densifying only adds points on
    existing edges), so walking both by distance lines them up.
    """
    if not edge_speeds or len(edge_speeds) != len(coordinates) - 1:
        return [None] * len(drafts)
    edges = [
        (haversine_m(a[1], a[0], b[1], b[0]), speed)
        for a, b, speed in zip(coordinates[:-1], coordinates[1:], edge_speeds, strict=True)
    ]
    out: list[float | None] = []
    edge_i = 0
    used_in_edge = 0.0
    for draft in drafts:
        remaining = draft.distance_m
        covered = 0.0
        hours = 0.0
        while remaining > 1e-6 and edge_i < len(edges):
            length, speed = edges[edge_i]
            take = min(length - used_in_edge, remaining)
            if take > 0 and speed:
                covered += take
                hours += take / speed
            remaining -= max(take, 0.0)
            used_in_edge += max(take, 0.0)
            if used_in_edge >= length - 1e-9:
                edge_i += 1
                used_in_edge = 0.0
        out.append(covered / hours if hours > 0 else None)
    return out


def _as_positions(raw: object) -> list[list[float]]:
    if not isinstance(raw, list):
        return []
    positions: list[list[float]] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                positions.append([float(item[0]), float(item[1])])
            except (TypeError, ValueError):
                continue
    return positions


def _dedupe(coordinates: list[list[float]]) -> list[list[float]]:
    if not coordinates:
        return []
    unique = [coordinates[0]]
    for point in coordinates[1:]:
        if point[0] != unique[-1][0] or point[1] != unique[-1][1]:
            unique.append(point)
    return unique


def _coalesce_short(drafts: list[_Draft]) -> list[_Draft]:
    """Fold sub-40 m slivers into the neighbouring segment so the map is not speckled."""
    if len(drafts) < 2:
        return drafts
    kept: list[_Draft] = [drafts[0]]
    for draft in drafts[1:]:
        if draft.distance_m < MIN_SEGMENT_M:
            kept[-1].coordinates.extend(draft.coordinates[1:])
            kept[-1].distance_m += draft.distance_m
        else:
            kept.append(draft)
    if kept[0].distance_m < MIN_SEGMENT_M and len(kept) > 1:
        nxt = kept[1]
        nxt.coordinates = kept[0].coordinates[:-1] + nxt.coordinates
        nxt.distance_m += kept[0].distance_m
        kept = kept[1:]
    return kept


def _direct_fallback_line(
    start_lon: float, start_lat: float, end_lon: float, end_lat: float, steps: int = 24
) -> list[list[float]]:
    """Straight line used when OSRM times out, so the client still gets a scored route."""
    return [
        [
            start_lon + (end_lon - start_lon) * i / steps,
            start_lat + (end_lat - start_lat) * i / steps,
        ]
        for i in range(steps + 1)
    ]


def _bucket(lat: float, lon: float) -> tuple[int, int]:
    return int(round(lat * 100)), int(round(lon * 100))


def _headers() -> dict[str, str]:
    return {"User-Agent": USER_AGENT, "Accept": "application/json", "Accept-Language": "tr"}


async def _get_json(client: httpx.AsyncClient, url: str, params: dict[str, object], failure: str) -> object:
    try:
        response = await client.get(url, params=params)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.info("Upstream request failed: %s", exc)
        raise RoutingError(502, failure) from exc
