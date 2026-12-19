/** Point used by corridor geofencing. Compatible with react-native-maps `LatLng`. */
export interface GeoPoint {
  latitude: number;
  longitude: number;
}

const EARTH_RADIUS_M = 6_371_000;

function toRadians(degrees: number): number {
  return (degrees * Math.PI) / 180;
}

/** Great-circle distance in meters. */
export function haversineMeters(a: GeoPoint, b: GeoPoint): number {
  const dLat = toRadians(b.latitude - a.latitude);
  const dLon = toRadians(b.longitude - a.longitude);
  const lat1 = toRadians(a.latitude);
  const lat2 = toRadians(b.latitude);
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLon / 2) ** 2;
  return 2 * EARTH_RADIUS_M * Math.asin(Math.min(1, Math.sqrt(h)));
}

/**
 * Distance from a point to a segment, in meters.
 * Local equirectangular projection is accurate to a few meters inside a city.
 */
export function distanceToSegmentMeters(point: GeoPoint, start: GeoPoint, end: GeoPoint): number {
  const lat0 = toRadians((start.latitude + end.latitude) / 2);
  const east = (longitude: number) => toRadians(longitude) * EARTH_RADIUS_M * Math.cos(lat0);
  const north = (latitude: number) => toRadians(latitude) * EARTH_RADIUS_M;
  const ax = east(start.longitude);
  const ay = north(start.latitude);
  const bx = east(end.longitude);
  const by = north(end.latitude);
  const px = east(point.longitude);
  const py = north(point.latitude);
  const dx = bx - ax;
  const dy = by - ay;
  const lengthSquared = dx * dx + dy * dy;
  const t =
    lengthSquared === 0 ? 0 : Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lengthSquared));
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

/** Corridor match radius. A driver on the adjacent frontage road stays outside. */
export const CORRIDOR_RADIUS_METERS = 200;
/** Above this speed, and inside the corridor, GPS drives the prediction. */
export const GPS_ACTIVE_SPEED_KMH = 10;
/** Below this speed the reading is treated as stationary and manual control returns. */
export const GPS_IDLE_SPEED_KMH = 5;

export type GpsMotionStatus = 'GPS_ACTIVE_ON_CORRIDOR' | 'GPS_IDLE_OR_OFF_CORRIDOR';

/**
 * `coords.speed` is m/s. Android reports `-1` when the fix has no speed yet;
 * that is not motion, so non-positive values become 0 km/h.
 */
export function speedMpsToKmh(metersPerSecond: number | null | undefined): number {
  const raw = metersPerSecond != null && Number.isFinite(metersPerSecond) && metersPerSecond > 0 ? metersPerSecond : 0;
  return Math.round(raw * 3.6);
}

/**
 * On-corridor and faster than 10 km/h → active.
 * Off-corridor or slower than 5 km/h → idle.
 * The band in between keeps the previous status so the badge does not flicker.
 */
export function classifyGpsMotion(
  distanceMeters: number,
  speedKmh: number,
  previous: GpsMotionStatus,
): GpsMotionStatus {
  const onCorridor = Number.isFinite(distanceMeters) && distanceMeters <= CORRIDOR_RADIUS_METERS;
  if (onCorridor && speedKmh > GPS_ACTIVE_SPEED_KMH) return 'GPS_ACTIVE_ON_CORRIDOR';
  if (!onCorridor || speedKmh < GPS_IDLE_SPEED_KMH) return 'GPS_IDLE_OR_OFF_CORRIDOR';
  return previous;
}

/** Shortest distance from a point to a polyline, in meters. */
export function distanceToPathMeters(point: GeoPoint, path: readonly GeoPoint[]): number {
  if (path.length === 0) return Number.POSITIVE_INFINITY;
  if (path.length === 1) return haversineMeters(point, path[0]);
  let best = Number.POSITIVE_INFINITY;
  for (let index = 1; index < path.length; index += 1) {
    best = Math.min(best, distanceToSegmentMeters(point, path[index - 1], path[index]));
  }
  return best;
}
