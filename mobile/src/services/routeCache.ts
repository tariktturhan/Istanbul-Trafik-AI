/**
 * Short-lived cache of `POST /route/predict` responses per trip and horizon,
 * so tapping back to an already scored horizon needs no network round-trip.
 */
import type { RouteHorizon, RoutePoint, RoutePredictResponse } from '../types/api';

export const ROUTE_CACHE_TTL_MS = 3 * 60 * 1000;
const MAX_ENTRIES = 32;

interface Entry {
  storedAt: number;
  route: RoutePredictResponse;
}

const entries = new Map<string, Entry>();

export function routeCacheKey(origin: RoutePoint, dest: RoutePoint, horizonHours: RouteHorizon): string {
  return `${origin.lat.toFixed(4)},${origin.lon.toFixed(4)}->${dest.lat.toFixed(4)},${dest.lon.toFixed(4)}@h=${horizonHours}`;
}

export function getCachedRoute(key: string, now = Date.now()): RoutePredictResponse | null {
  const entry = entries.get(key);
  if (!entry) return null;
  if (now - entry.storedAt >= ROUTE_CACHE_TTL_MS) {
    entries.delete(key);
    return null;
  }
  return entry.route;
}

export function putCachedRoute(key: string, route: RoutePredictResponse, now = Date.now()): void {
  // Re-insert so Map order stays least-recently-stored first.
  entries.delete(key);
  entries.set(key, { storedAt: now, route });
  while (entries.size > MAX_ENTRIES) {
    const oldest = entries.keys().next().value;
    if (oldest === undefined) break;
    entries.delete(oldest);
  }
}
