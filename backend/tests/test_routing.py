"""Anywhere-to-anywhere routing: geohash segmentation, travel time, and the HTTP API."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.models.handover import HandoverTrafficOnlyModel
from app.schemas.route import RoutePredictResponse
from app.services.geohash import decode_bounds, encode, neighbors
from app.services.inference import TrafficHistoryStore, TrafficInferenceService
from app.services.navigation_steps import navigation_steps_from_osrm, turkish_instruction
from app.services.route_stops import Waypoint, ranked_roads, waypoints_from_osrm
from app.services.routing_service import (
    _PREFETCH_POOL,
    OsrmRoute,
    RouteGeometry,
    RoutingError,
    _TtlLru,
    build_route_alternatives,
    build_route_from_geometry,
    congestion_level,
    densify_at_cell_boundaries,
    distinct_routes,
    fetch_osrm_routes,
    osrm_cache_key,
    predict_driving_route,
    split_linestring,
)
from app.services.table_io import read_table
from app.services.weather import StaticWeatherProvider

API = "/api/v1"
IST = ZoneInfo("Europe/Istanbul")
PARQUET = Path(__file__).resolve().parents[1] / "models" / "xgb_v003_traffic_only" / "cell_encoding.parquet"


class _ScriptedHandover:
    """Stands in for xgb_v003: every eligible cell returns one scripted speed."""

    display_name = "XGBoost v003 (Traffic-Only)"
    registry_dir = None

    def __init__(self, speed: float | None) -> None:
        self.speed = speed
        self.calls: list[list[str]] = []
        self.leads: list[float] = []

    def supports(self, location_id: str) -> bool:
        return len(location_id) == 6

    def predict_many(
        self, frames: dict, reference_time: pd.Timestamp, *, horizon: int = 1, lead_hours: float = 0
    ) -> dict[str, float | None]:
        self.calls.append(list(frames))
        self.leads.append(lead_hours)
        return {cell: self.speed for cell in frames}


def _service(handover: _ScriptedHandover, history: TrafficHistoryStore | None = None) -> TrafficInferenceService:
    root = Path(__file__).resolve().parents[1]
    settings = Settings(
        data_dir=root / "data",
        handover_model_dir=root / "missing-handover-for-tests",
        serving_use_live_weather=False,
        ispark_worker_enabled=False,
        ispark_use_mock=True,
    )
    return TrafficInferenceService(
        None,
        settings=settings,
        history=history or TrafficHistoryStore(),
        weather_provider=StaticWeatherProvider(),
        handover=handover,  # type: ignore[arg-type]
    )


def test_geohash_matches_the_standard_vector() -> None:
    # Well-known geohash of (57.64911, 10.40744); precision 6 is the trained cell size.
    assert encode(57.64911, 10.40744, 6) == "u4pruy"
    lat_min, lat_max, lon_min, lon_max = decode_bounds("u4pruy")
    assert lat_min <= 57.64911 <= lat_max
    assert lon_min <= 10.40744 <= lon_max


def test_geohash_roundtrip_and_neighbors() -> None:
    for cell in ("u4pruy", "sxk8zb", "sxk3xg"):
        lat_min, lat_max, lon_min, lon_max = decode_bounds(cell)
        assert encode((lat_min + lat_max) / 2, (lon_min + lon_max) / 2, 6) == cell
    adjacent = neighbors("sxk8zb")
    assert len(adjacent) == 8
    assert "sxk8zb" not in adjacent
    assert len(set(adjacent)) == 8


def test_inventory_centers_use_the_same_precision6_alphabet() -> None:
    if not PARQUET.is_file():
        pytest.skip("xgb_v003 cell encoding is not in this checkout")
    frame = read_table(PARQUET, columns=["geohash", "cell_lat", "cell_lon"])
    assert len(frame) == 2458
    mismatches = 0
    for row in frame.itertuples(index=False):
        if encode(float(row.cell_lat), float(row.cell_lon), 6) != str(row.geohash):
            mismatches += 1
    # A handful of centroids sit on a cell edge; the alphabet itself must still match.
    assert mismatches < 30


def test_profile_speed_prefers_the_same_weekday_and_hour() -> None:
    index = pd.date_range("2024-03-04", periods=48, freq="h")  # Monday 00:00, then Tuesday
    speeds = [12.0 if ts.dayofweek == 0 and ts.hour == 8 else 40.0 for ts in index]
    frame = pd.DataFrame(
        {"avg_speed": speeds, "min_speed": 5.0, "max_speed": 50.0, "vehicle_count": 10.0},
        index=index,
    )
    store = TrafficHistoryStore({"sxk8zb": frame})
    assert store.profile_speed("sxk8zb", 8, 0) == pytest.approx(12.0)
    assert store.profile_speed("sxk8zb", 8, 1) == pytest.approx(40.0)
    anchor = store.seasonal_anchor("sxk8zb", 8, 0)
    assert anchor is not None and anchor.hour == 8 and anchor.dayofweek == 0


def test_linestring_is_split_by_geohash_and_travel_time_is_distance_over_speed() -> None:
    # ~1.11 km due north. One cell at 60 km/h is about 1.1 minutes.
    line = [[29.0, 41.0], [29.0, 41.005], [29.0, 41.010]]
    service = _service(_ScriptedHandover(60.0))
    body = build_route_from_geometry(service, line, datetime(2024, 3, 4, 8, 15, tzinfo=IST))

    assert isinstance(body, RoutePredictResponse)
    assert body.total_distance_km == pytest.approx(1.11, abs=0.05)
    assert body.predicted_duration_minutes == pytest.approx(1.1, abs=0.15)
    assert body.segments
    assert all(segment.speed_kmh == 60.0 for segment in body.segments)
    assert all(segment.congestion_level == "green" for segment in body.segments)
    assert body.polyline_coords[0].longitude == 29.0
    assert body.polyline_coords[0].latitude == 41.0
    assert service.handover.calls  # type: ignore[attr-defined]


def test_coloured_segments_keep_osrm_vertices_and_split_mid_edge_cell_changes() -> None:
    # Two OSRM vertices ~3.3 km apart: densify must insert the geohash boundary on the chord
    # so the coloured polyline does not defer the cell change to the far endpoint.
    start = [29.0, 41.0]
    end = [29.0, 41.03]
    originals = [start, end]
    service = _service(_ScriptedHandover(40.0))
    from app.services.routing_service import _cell_index

    index = _cell_index(service)
    densified = densify_at_cell_boundaries(originals, index)
    assert densified[0] == start and densified[-1] == end
    assert len(densified) > 2
    for lon, lat in originals:
        assert any(abs(point[0] - lon) < 1e-12 and abs(point[1] - lat) < 1e-12 for point in densified)

    drafts = split_linestring(originals, index)
    assert len(drafts) >= 2
    # Shared join: end of segment N == start of segment N+1 (road-locked, no gap).
    for left, right in zip(drafts, drafts[1:]):
        assert left.coordinates[-1] == right.coordinates[0]

    body = build_route_from_geometry(service, originals, datetime(2024, 3, 4, 8, 15, tzinfo=IST))
    rebuilt = [coord for segment in body.segments for coord in segment.coordinates]
    # Deduped joins: polyline_coords reconstructs the same densified road line.
    assert body.polyline_coords[0].longitude == pytest.approx(29.0)
    assert body.polyline_coords[0].latitude == pytest.approx(41.0)
    assert body.polyline_coords[-1].latitude == pytest.approx(41.03)
    assert len(body.polyline_coords) == len(densified)
    assert len(rebuilt) >= len(body.polyline_coords)  # shared joins duplicated across segments
    assert body.total_distance_km == pytest.approx(3.34, abs=0.05)


def test_refused_model_falls_back_to_the_historical_profile() -> None:
    index = pd.date_range("2024-03-04", periods=20, freq="h")
    frame = pd.DataFrame(
        {"avg_speed": 22.0, "min_speed": 10.0, "max_speed": 40.0, "vehicle_count": 4.0},
        index=index,
    )
    service = _service(_ScriptedHandover(None), TrafficHistoryStore({"sxk8zb": frame}))
    from app.services.segment_speeds import estimate_cell_speeds

    estimate = estimate_cell_speeds(service, ["sxk8zb"], datetime(2024, 3, 4, 11, 0, tzinfo=IST))
    assert estimate["sxk8zb"].source == "profile"
    assert estimate["sxk8zb"].speed_kmh == pytest.approx(22.0)
    assert estimate["sxk8zb"].reference_kmh == pytest.approx(70.0)


def test_congestion_bands() -> None:
    assert congestion_level(0) == "green"
    assert congestion_level(29.9) == "green"
    assert congestion_level(30) == "orange"
    assert congestion_level(59.9) == "orange"
    assert congestion_level(60) == "red"
    assert congestion_level(100) == "red"


def test_route_endpoint_returns_scored_segments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service(_ScriptedHandover(33.0))

    async def fake_routes(*args, **kwargs) -> list[OsrmRoute]:
        detour = OsrmRoute(
            [[29.02, 40.99], [29.06, 40.99], [29.06, 41.01], [29.04, 41.01]], [], ("Sahil Yolu",), index=0
        )
        direct = OsrmRoute(
            [[29.02, 40.99], [29.03, 41.00], [29.04, 41.01]],
            [Waypoint("Kadıköy Rıhtım", 41.00, 29.03)],
            ("D-100", "Sahil Yolu"),
            index=1,
        )
        return [detour, direct]

    monkeypatch.setattr("app.services.routing_service.fetch_osrm_routes", fake_routes)
    settings = Settings(
        data_dir=tmp_path / "data",
        model_artifacts_dir=tmp_path / "artifacts",
        handover_model_dir=tmp_path / "no-model",
        serving_use_live_weather=False,
        ispark_use_mock=True,
        ispark_worker_enabled=False,
        ispark_database_url=f"sqlite:///{(tmp_path / 'ispark.db').as_posix()}",
    )
    with TestClient(create_app(settings, inference_service=service)) as client:
        ok = client.post(
            f"{API}/route/predict",
            json={"start": {"lat": 40.99, "lon": 29.02}, "end": {"lat": 41.02, "lon": 29.05}},
        )
        assert ok.status_code == 200, ok.text
        body = RoutePredictResponse.model_validate(ok.json())
        assert body.total_distance_km > 0
        assert body.predicted_duration_minutes > 0
        assert body.segments
        assert {segment.congestion_level for segment in body.segments} <= {"green", "orange", "red"}
        assert body.polyline_coords[0].latitude == pytest.approx(40.99)
        assert 0.0 <= body.overall_congestion <= 100.0
        assert [stop.name for stop in body.stops] == ["Başlangıç Noktası", "Kadıköy Rıhtım", "Varış Noktası"]
        assert body.routing_mode == "osrm"

        # Both OSRM routes are scored; the faster one fills the top level and comes first.
        options = body.alternatives
        assert [o.id for o in options] == ["osrm-1", "osrm-0"]
        assert options[0].duration_minutes < options[1].duration_minutes
        assert options[0].is_recommended and not options[1].is_recommended
        assert options[0].label == "D-100 Üzerinden" and options[1].label == "Sahil Yolu Üzerinden"
        assert options[0].badge == "En Hızlı (AI)" and options[1].badge.startswith("+")
        assert options[0].duration_minutes == body.predicted_duration_minutes
        assert options[0].distance_km == body.total_distance_km
        assert options[0].stops == body.stops and options[0].polyline == body.polyline_coords
        assert 0.0 <= options[1].congestion_ratio <= 1.0 and options[1].stops

        outside = client.post(
            f"{API}/route/predict",
            json={"start": {"lat": 39.0, "lon": 32.0}, "end": {"lat": 41.0, "lon": 29.0}},
        )
        assert outside.status_code == 422

        close = client.post(
            f"{API}/route/predict",
            json={"start": {"lat": 41.01, "lon": 29.01}, "end": {"lat": 41.0101, "lon": 29.0101}},
        )
        assert close.status_code == 422

        empty = client.get(f"{API}/route/search", params={"q": "a"})
        assert empty.status_code == 200 and empty.json() == {"results": []}

    async def fake_places(query: str, *, client: object) -> list:
        from app.schemas.route import PlaceHit

        return [PlaceHit(name="Kadıköy", label="Kadıköy, İstanbul", lat=40.99, lon=29.03)]

    monkeypatch.setattr("app.services.routing_service.fetch_place_hits", fake_places)
    with TestClient(create_app(settings, inference_service=service)) as client:
        found = client.get(f"{API}/route/search", params={"q": "Kadıköy"})
        assert found.status_code == 200, found.text
        assert found.json()["results"][0]["name"] == "Kadıköy"


def test_osrm_steps_become_named_turkish_stops() -> None:
    route = {
        "legs": [
            {
                "steps": [
                    {"name": "Bağdat Caddesi", "maneuver": {"type": "depart", "location": [29.0, 41.0]}},
                    {"name": "Bağdat Caddesi", "maneuver": {"type": "continue", "location": [29.0, 41.01]}},
                    {
                        "name": "Kartal Geçişi",
                        "ref": "D 100;E 80",
                        "maneuver": {"type": "on ramp", "modifier": "right", "location": [29.0, 41.02]},
                    },
                    {"name": "", "maneuver": {"type": "turn", "location": [29.0, 41.03]}},
                    {"name": "", "maneuver": {"type": "arrive", "location": [29.0, 41.04]}},
                ]
            }
        ]
    }
    waypoints = waypoints_from_osrm(route)
    assert [w.name for w in waypoints] == ["D-100 Karayolu / Kartal Geçişi / Bağlantı Yolu Girişi"]
    assert (waypoints[0].lat, waypoints[0].lon) == (41.02, 29.0)


def test_stops_add_up_to_the_route_and_expose_leg_metrics() -> None:
    # ~4.4 km due north; the scripted model returns 30 km/h against a 70 km/h free flow.
    line = [[29.0, 41.0 + 0.001 * i] for i in range(41)]
    service = _service(_ScriptedHandover(30.0))
    waypoint = Waypoint("Orta Kavşak", 41.02, 29.0)
    body = build_route_from_geometry(service, line, datetime(2024, 3, 4, 8, 15, tzinfo=IST), [waypoint])

    stops = body.stops
    assert [s.name for s in stops] == ["Başlangıç Noktası", "Orta Kavşak", "Varış Noktası"]
    assert [s.stop_index for s in stops] == [0, 1, 2]
    assert stops[0].estimated_arrival_min == 0 and stops[0].segment_distance_km == 0
    assert stops[1].distance_from_start_km == pytest.approx(2.224, abs=0.01)
    assert stops[-1].distance_from_start_km == pytest.approx(body.total_distance_km, abs=0.002)
    assert sum(s.segment_distance_km for s in stops) == pytest.approx(body.total_distance_km, abs=0.005)
    assert stops[-1].estimated_arrival_min == pytest.approx(body.predicted_duration_minutes, abs=0.06)
    assert sum(s.delay_min for s in stops) == pytest.approx(body.total_delay_minutes, abs=0.06)
    for stop in stops[1:]:
        assert stop.predicted_speed_kmh == pytest.approx(30.0, abs=0.1)
        assert stop.free_flow_speed_kmh >= stop.predicted_speed_kmh
        assert stop.congestion_level in {"smooth", "moderate", "heavy"}
        assert len(stop.geohash) == 6
        assert stop.prediction_source.startswith("XGBoost v003")
        assert stop.delay_min > 0
    assert body.free_flow_duration_minutes < body.predicted_duration_minutes


def test_direct_fallback_line_gets_even_checkpoints() -> None:
    line = [[28.95 + 0.0025 * i, 41.0] for i in range(41)]  # ~8.4 km east
    body = build_route_from_geometry(_service(_ScriptedHandover(45.0)), line, routing_mode="direct")
    names = [s.name for s in body.stops]
    assert names[0] == "Başlangıç Noktası" and names[-1] == "Varış Noktası"
    assert names[1:-1] == [f"Ara Nokta {n}" for n in range(1, len(names) - 1)]
    assert len(names) >= 4
    distances = [s.distance_from_start_km for s in body.stops]
    assert distances == sorted(distances)
    assert body.routing_mode == "direct"


def test_horizon_shifts_the_scored_hour(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Model refuses, no history: speeds come from the hour-of-day default (05:00 → 58, 08:00 → 26 km/h).
    service = _service(_ScriptedHandover(None))

    async def fake_routes(*args, **kwargs) -> list[OsrmRoute]:
        return [
            OsrmRoute([[29.02, 40.99], [29.03, 41.00], [29.04, 41.01]], [], index=0),
            OsrmRoute([[29.02, 40.99], [29.05, 40.99], [29.04, 41.01]], [], index=1),
        ]

    monkeypatch.setattr("app.services.routing_service.fetch_osrm_routes", fake_routes)
    settings = Settings(
        data_dir=tmp_path / "data",
        model_artifacts_dir=tmp_path / "artifacts",
        handover_model_dir=tmp_path / "no-model",
        serving_use_live_weather=False,
        ispark_use_mock=True,
        ispark_worker_enabled=False,
        ispark_database_url=f"sqlite:///{(tmp_path / 'ispark.db').as_posix()}",
    )
    trip = {"start": {"lat": 40.99, "lon": 29.02}, "end": {"lat": 41.02, "lon": 29.05}, "departure_time": "2024-03-04T05:10:00+03:00"}
    with TestClient(create_app(settings, inference_service=service)) as client:
        now = RoutePredictResponse.model_validate(client.post(f"{API}/route/predict", json=trip).json())
        later = RoutePredictResponse.model_validate(
            client.post(f"{API}/route/predict", json={**trip, "horizon_hours": 3}).json()
        )
        bad = client.post(f"{API}/route/predict", json={**trip, "horizon_hours": 2})

    assert service.handover.leads == [0, 3]  # type: ignore[attr-defined]  # one batch for both alternatives
    assert now.horizon_hours == 0 and later.horizon_hours == 3
    assert len(now.alternatives) == len(later.alternatives) == 2
    for option in later.alternatives:
        assert all(s.predicted_speed_kmh == pytest.approx(26.0) for s in option.stops[1:])
    assert later.departure_time is not None and later.departure_time.hour == 8
    assert all(s.predicted_speed_kmh == pytest.approx(58.0) for s in now.stops[1:])
    assert all(s.predicted_speed_kmh == pytest.approx(26.0) for s in later.stops[1:])
    assert later.predicted_duration_minutes > now.predicted_duration_minutes
    assert bad.status_code == 422


_TRIP = (40.99, 29.02, 41.02, 29.05)
_DEPARTURE = datetime(2024, 3, 4, 5, 10, tzinfo=IST)


def _counting_osrm(monkeypatch: pytest.MonkeyPatch, *, fail_first: bool = False) -> list[int]:
    calls: list[int] = []

    async def fake_routes(*args, **kwargs) -> list[OsrmRoute]:
        calls.append(1)
        if fail_first and len(calls) == 1:
            raise RoutingError(502, "Rota servisine ulaşılamadı.")
        return [
            OsrmRoute([[29.02, 40.99], [29.03, 41.00], [29.04, 41.01]], [], ("D-100",), index=0),
            OsrmRoute([[29.02, 40.99], [29.05, 40.99], [29.04, 41.01]], [], ("Sahil Yolu",), index=1),
        ]

    monkeypatch.setattr("app.services.routing_service.fetch_osrm_routes", fake_routes)
    return calls


def test_horizon_switches_reuse_the_osrm_geometry_and_cell_speeds(monkeypatch: pytest.MonkeyPatch) -> None:
    osrm_calls = _counting_osrm(monkeypatch)
    handover = _ScriptedHandover(40.0)
    service = _service(handover)

    async def run(h: int) -> RoutePredictResponse:
        return await predict_driving_route(service, *_TRIP, departure=_DEPARTURE, horizon_hours=h)

    first = {h: asyncio.run(run(h)) for h in (0, 1, 3, 6)}
    model_calls = len(handover.calls)
    again = {h: asyncio.run(run(h)) for h in (6, 3, 1, 0)}

    assert osrm_calls == [1]  # one OSRM round-trip for all four horizons
    assert handover.leads == [0, 1, 3, 6]  # each horizon scored once ...
    assert len(handover.calls) == model_calls  # ... and served from the speed cache afterwards
    for h in (0, 1, 3, 6):
        assert again[h] == first[h]
        assert [o.id for o in again[h].alternatives] == [o.id for o in first[h].alternatives]

    # Nearby taps (< ~11 m) share the cache entry; another destination does not.
    asyncio.run(predict_driving_route(service, 40.99001, 29.02001, 41.02, 29.05, departure=_DEPARTURE))
    asyncio.run(predict_driving_route(service, 40.99, 29.02, 41.03, 29.05, departure=_DEPARTURE))
    assert osrm_calls == [1, 1]


def test_direct_fallback_is_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    osrm_calls = _counting_osrm(monkeypatch, fail_first=True)
    service = _service(_ScriptedHandover(40.0))
    down = asyncio.run(predict_driving_route(service, *_TRIP, departure=_DEPARTURE))
    up = asyncio.run(predict_driving_route(service, *_TRIP, departure=_DEPARTURE, horizon_hours=1))
    assert down.routing_mode == "direct" and up.routing_mode == "osrm"
    assert len(osrm_calls) == 2


def test_prefetch_warms_the_other_horizons(monkeypatch: pytest.MonkeyPatch) -> None:
    _counting_osrm(monkeypatch)
    monkeypatch.setenv("TRAFIK_ROUTE_HORIZON_PREFETCH", "true")
    handover = _ScriptedHandover(40.0)
    service = _service(handover)

    asyncio.run(predict_driving_route(service, *_TRIP, departure=_DEPARTURE))
    _PREFETCH_POOL.submit(lambda: None).result(timeout=30)  # single worker: waits for the warm-up
    assert sorted(handover.leads) == [0, 1, 3, 6]

    warmed = len(handover.calls)
    started = time.perf_counter()
    body = asyncio.run(predict_driving_route(service, *_TRIP, departure=_DEPARTURE, horizon_hours=3))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    _PREFETCH_POOL.submit(lambda: None).result(timeout=30)
    assert len(handover.calls) == warmed
    assert body.horizon_hours == 3 and len(body.alternatives) == 2
    assert elapsed_ms < 100.0, elapsed_ms


def test_osrm_cache_expires_and_evicts_least_recent() -> None:
    now = [0.0]
    cache = _TtlLru(max_entries=2, ttl_seconds=300.0, clock=lambda: now[0])
    a, b, c = (RouteGeometry([OsrmRoute([[29.0, 41.0], [29.1, 41.0]], [], index=i)]) for i in range(3))
    cache.put((1.0,), a)
    cache.put((2.0,), b)
    assert cache.get((1.0,)) is a  # touch: (2.0,) is now least recent
    cache.put((3.0,), c)
    assert cache.get((2.0,)) is None and cache.get((1.0,)) is a and cache.get((3.0,)) is c
    now[0] = 300.0
    assert cache.get((1.0,)) is None and len(cache) == 1
    assert osrm_cache_key(40.123456, 29.000049, 41.0, 29.0) == (40.1235, 29.0, 41.0, 29.0)


def test_near_duplicate_osrm_alternatives_are_dropped() -> None:
    line = [[29.0 + 0.001 * i, 41.0] for i in range(60)]
    almost = [list(point) for point in line]
    almost[30] = [almost[30][0], 41.00002]  # a few metres off at one vertex
    other = [[29.0 + 0.001 * i, 41.0 + (0.01 if 10 < i < 50 else 0.0)] for i in range(60)]
    kept = distinct_routes([OsrmRoute(line, [], index=0), OsrmRoute(almost, [], index=1), OsrmRoute(other, [], index=2)])
    assert [route.index for route in kept] == [0, 2]


def test_ranked_roads_name_the_main_corridor() -> None:
    route = {
        "legs": [
            {
                "steps": [
                    {"name": "Bağdat Caddesi", "distance": 800},
                    {"name": "E5 Yanyol", "ref": "D 100;E 80", "distance": 9000},
                    {"name": "Kennedy Caddesi", "distance": 3000},
                    {"name": "Transit Avrupa Motorway", "ref": "O-2", "distance": 1200},
                ]
            }
        ]
    }
    assert ranked_roads(route) == ("D-100", "Sahil Yolu", "TEM", "Bağdat Caddesi")


_OSRM_STEPS = [
    {
        "name": "Bağdat Caddesi",
        "distance": 420.5,
        "duration": 50.2,
        "maneuver": {"type": "depart", "bearing_after": 2, "location": [29.02, 40.99]},
    },
    {
        "name": "Ahmet Kılıç Bulvarı",
        "distance": 300,
        "duration": 30,
        "maneuver": {"type": "turn", "modifier": "right", "location": [29.025, 40.995]},
    },
    {
        "name": "",
        "ref": "D 100;E 80",
        "distance": 900,
        "duration": 60,
        "maneuver": {"type": "new name", "modifier": "straight", "location": [29.03, 41.0]},
    },
    {
        "name": "Sahil Yolu",
        "distance": 250,
        "duration": 25,
        "maneuver": {"type": "roundabout", "modifier": "right", "exit": 2, "location": [29.035, 41.005]},
    },
    {
        "name": "",
        "distance": 120,
        "duration": 12,
        "maneuver": {"type": "fork", "modifier": "slight left", "location": [29.038, 41.008]},
    },
    {
        "name": "Sahil Yolu",
        "distance": 0,
        "duration": 0,
        "maneuver": {"type": "arrive", "location": [29.04, 41.01]},
    },
]


def test_osrm_steps_become_turkish_navigation_steps() -> None:
    steps = navigation_steps_from_osrm({"legs": [{"steps": _OSRM_STEPS}]})

    assert [s.index for s in steps] == list(range(6))
    assert [s.instruction_tr for s in steps] == [
        "Kuzey yönünde ilerleyin • Bağdat Caddesi",
        "Sağa dönün • Ahmet Kılıç Bulvarı",
        "Düz devam edin • D-100",
        "Döner kavşaktan 2. çıkıştan çıkın • Sahil Yolu",
        "Yol ayrımında soldan devam edin",
        "Hedefe ulaştınız",
    ]
    assert [s.maneuver_type for s in steps] == ["depart", "turn", "continue", "roundabout", "fork", "arrive"]
    assert [s.modifier for s in steps] == [None, "right", "straight", "right", "slight left", None]
    assert steps[2].street_name == "D-100"
    assert steps[0].location == [40.99, 29.02]  # [lat, lon], flipped from OSRM's [lon, lat]
    assert steps[0].distance_m == pytest.approx(420.5) and steps[0].duration_s == pytest.approx(50.2)


def test_turkish_instruction_covers_ramps_merges_and_turns() -> None:
    assert turkish_instruction("turn", "left", None, "") == "Sola dönün"
    assert turkish_instruction("turn", "uturn", None, "") == "U dönüşü yapın"
    assert turkish_instruction("end of road", "right", None, "Kennedy Caddesi") == (
        "Yolun sonunda sağa dönün • Kennedy Caddesi"
    )
    assert turkish_instruction("merge", "slight right", None, "TEM") == "Sağdan trafiğe katılın • TEM"
    assert turkish_instruction("on ramp", "left", None, "") == "Soldaki bağlantı yoluna girin"
    assert turkish_instruction("off ramp", "slight right", None, "") == "Sağdaki çıkışı kullanın"
    assert turkish_instruction("roundabout", None, None, "") == "Döner kavşağa girin"
    assert turkish_instruction("arrive", "left", None, "Bağdat Caddesi") == "Hedefe ulaştınız"


def test_fetch_osrm_routes_attaches_steps_to_every_alternative() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["steps"] == "true"
        geometry = {"coordinates": [[29.02, 40.99], [29.03, 41.0], [29.04, 41.01]]}
        detour = {"coordinates": [[29.02, 40.99], [29.06, 40.99], [29.06, 41.01], [29.04, 41.01]]}
        return httpx.Response(
            200,
            json={
                "code": "Ok",
                "routes": [
                    {"geometry": geometry, "legs": [{"steps": _OSRM_STEPS}]},
                    {"geometry": detour, "legs": [{"steps": [_OSRM_STEPS[0], _OSRM_STEPS[-1]]}]},
                ],
            },
        )

    async def run() -> list[OsrmRoute]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_osrm_routes(40.99, 29.02, 41.01, 29.04, client=client)

    routes = asyncio.run(run())
    assert [len(route.steps) for route in routes] == [6, 2]

    body = build_route_alternatives(_service(_ScriptedHandover(40.0)), routes, _DEPARTURE)
    assert all(option.steps for option in body.alternatives)
    assert body.steps == body.alternatives[0].steps
    assert body.steps[-1].maneuver_type == "arrive"
    by_id = {option.id: option for option in body.alternatives}
    assert len(by_id["osrm-0"].steps) == 6 and len(by_id["osrm-1"].steps) == 2


def test_direct_fallback_still_gets_depart_and_arrive_steps() -> None:
    line = [[28.95 + 0.0025 * i, 41.0] for i in range(41)]
    body = build_route_from_geometry(_service(_ScriptedHandover(45.0)), line, routing_mode="direct")
    assert [s.maneuver_type for s in body.steps] == ["depart", "arrive"]
    assert body.steps[0].instruction_tr == "Doğu yönünde ilerleyin"
    assert body.steps[1].instruction_tr == "Hedefe ulaştınız"
    assert body.steps[1].location == [41.0, round(28.95 + 0.0025 * 40, 6)]
    assert body.steps[0].duration_s == pytest.approx(body.predicted_duration_minutes * 60.0, rel=0.01)


def test_osrm_annotations_become_edge_speeds_and_misaligned_ones_are_dropped() -> None:
    from app.services.routing_service import osrm_edge_speeds

    raw = {"legs": [{"annotation": {"distance": [1000.0, 0.0, 500.0], "duration": [36.0, 0.0, 30.0]}}]}
    assert osrm_edge_speeds(raw, 4) == pytest.approx((100.0, None, 60.0))  # type: ignore[arg-type]
    assert osrm_edge_speeds(raw, 3) == ()  # geometry and annotation do not line up
    assert osrm_edge_speeds({"legs": [{"steps": []}]}, 4) == ()


def test_draft_road_speed_is_time_weighted_over_its_edges() -> None:
    from app.services.routing_service import _Draft, draft_free_flow_speeds
    from app.services.geohash import path_length_m

    line = [[29.0, 41.0], [29.0, 41.01], [29.0, 41.02]]  # two equal ~1.11 km edges
    whole = _Draft("x", line, path_length_m(line))
    # 1.11 km at 60 + 1.11 km at 120 → harmonic mean 80 km/h, not the arithmetic 90.
    assert draft_free_flow_speeds(line, (60.0, 120.0), [whole]) == [pytest.approx(80.0, rel=1e-3)]
    first = _Draft("a", line[:2], path_length_m(line[:2]))
    second = _Draft("b", line[1:], path_length_m(line[1:]))
    assert draft_free_flow_speeds(line, (60.0, 120.0), [first, second]) == [
        pytest.approx(60.0, rel=1e-3),
        pytest.approx(120.0, rel=1e-3),
    ]
    assert draft_free_flow_speeds(line, (), [whole]) == [None]


def test_segment_speed_puts_cell_congestion_on_the_road_free_flow() -> None:
    from app.services.routing_service import segment_speed
    from app.services.segment_speeds import CellSpeedEstimate

    half_congested = CellSpeedEstimate(speed_kmh=40.0, reference_kmh=80.0, source="xgboost")
    # A motorway in a cell whose area average is 40/80: half of the motorway's free flow.
    assert segment_speed(half_congested, 110.0) == (pytest.approx(55.0), pytest.approx(110.0))
    # Straight-line fallback (no road speed) keeps the cell speed.
    assert segment_speed(half_congested, None) == (40.0, 80.0)
    # A free-flowing cell never pushes the road above its own free flow.
    fast_cell = CellSpeedEstimate(speed_kmh=90.0, reference_kmh=70.0, source="xgboost")
    assert segment_speed(fast_cell, 50.0) == (pytest.approx(50.0), pytest.approx(50.0))


def test_motorway_route_uses_osrm_free_flow_for_every_horizon() -> None:
    from app.services.segment_speeds import estimate_cell_speeds

    line = [[29.0, 41.0], [29.0, 41.01], [29.0, 41.02]]
    motorway = OsrmRoute(line, [], edge_speeds_kmh=(110.0, 110.0))
    service = _service(_ScriptedHandover(40.0))
    for lead in (0, 3):
        departure = datetime(2024, 3, 4, 8, 15, tzinfo=IST)
        body = build_route_alternatives(service, [motorway], departure, lead_hours=lead)
        km = body.total_distance_km
        # Free flow is the road's own speed whatever the horizon...
        assert body.free_flow_duration_minutes == pytest.approx(km / 110.0 * 60.0, rel=0.02)
        # ...and the driven speed is that road speed times the cell's congestion ratio.
        cells = {segment_cell for segment_cell in {encode(lat, lon, 6) for lon, lat in line}}
        estimates = estimate_cell_speeds(service, sorted(cells), departure, lead)
        ratio = min(e.speed_kmh / e.reference_kmh for e in estimates.values())
        assert min(segment.speed_kmh for segment in body.segments) == pytest.approx(110.0 * ratio, abs=0.2)
        assert all(segment.speed_kmh > 40.0 for segment in body.segments)  # faster than the cell average


def test_scripted_handover_satisfies_the_protocol_used_above() -> None:
    # The stand-in is intentionally not the real class; this guards a rename of predict_many.
    assert hasattr(HandoverTrafficOnlyModel, "predict_many")
