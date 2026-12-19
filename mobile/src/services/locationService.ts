import * as Location from 'expo-location';

import {
  classifyGpsMotion,
  CORRIDOR_RADIUS_METERS,
  distanceToPathMeters,
  GPS_ACTIVE_SPEED_KMH,
  GPS_IDLE_SPEED_KMH,
  speedMpsToKmh,
  type GeoPoint,
  type GpsMotionStatus,
} from './geo';

export {
  classifyGpsMotion,
  CORRIDOR_RADIUS_METERS,
  GPS_ACTIVE_SPEED_KMH,
  GPS_IDLE_SPEED_KMH,
  speedMpsToKmh,
  type GpsMotionStatus,
};

export interface GpsFix {
  latitude: number;
  longitude: number;
  speedKmh: number;
  distanceMeters: number;
  status: GpsMotionStatus;
}

export function evaluateFix(
  coords: { latitude: number; longitude: number; speed: number | null },
  path: readonly GeoPoint[],
  previous: GpsMotionStatus,
): GpsFix {
  const point = { latitude: coords.latitude, longitude: coords.longitude };
  const distanceMeters = distanceToPathMeters(point, path);
  const speedKmh = speedMpsToKmh(coords.speed);
  return {
    ...point,
    speedKmh,
    distanceMeters,
    status: classifyGpsMotion(distanceMeters, speedKmh, previous),
  };
}

export type LocateResult = 'located' | 'denied' | 'unavailable';

const FRESH_FIX_TIMEOUT_MS = 6000;

/**
 * Two-step fix for the route origin: the cached last-known position first
 * (instant), then a fresh Balanced fix capped at {@link FRESH_FIX_TIMEOUT_MS}.
 * `onFix` may run twice. Never throws.
 */
export async function acquireUserLocation(
  onFix: (point: GeoPoint) => void,
  timeoutMs = FRESH_FIX_TIMEOUT_MS,
): Promise<LocateResult> {
  let granted = false;
  try {
    granted = await requestForegroundLocation();
  } catch (error) {
    console.warn('[location] permission check failed', error);
  }
  if (!granted) return 'denied';

  let located = false;
  try {
    const last = await Location.getLastKnownPositionAsync({});
    if (last) {
      located = true;
      onFix({ latitude: last.coords.latitude, longitude: last.coords.longitude });
    }
  } catch (error) {
    console.warn('[location] last known position unavailable', error);
  }

  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const fresh = await Promise.race([
      Location.getCurrentPositionAsync({ accuracy: Location.Accuracy.Balanced }),
      new Promise<null>((resolve) => {
        timer = setTimeout(() => resolve(null), timeoutMs);
      }),
    ]);
    if (fresh) {
      located = true;
      onFix({ latitude: fresh.coords.latitude, longitude: fresh.coords.longitude });
    } else {
      console.warn(`[location] fresh fix timed out after ${timeoutMs} ms`);
    }
  } catch (error) {
    console.warn('[location] fresh fix failed', error);
  } finally {
    if (timer) clearTimeout(timer);
  }
  return located ? 'located' : 'unavailable';
}

let pendingPermission: Promise<boolean> | null = null;

/** Shared by the map origin and corridor GPS so their first prompts do not race. */
export function requestForegroundLocation(): Promise<boolean> {
  pendingPermission ??= (async () => {
    const current = await Location.getForegroundPermissionsAsync();
    if (current.granted) return true;
    const next = await Location.requestForegroundPermissionsAsync();
    return next.granted;
  })().finally(() => {
    pendingPermission = null;
  });
  return pendingPermission;
}

export function watchHighAccuracyPosition(
  onFix: (coords: Location.LocationObjectCoords) => void,
  onError?: (message: string) => void,
): Promise<Location.LocationSubscription> {
  return Location.watchPositionAsync(
    {
      accuracy: Location.Accuracy.High,
      timeInterval: 2000,
      distanceInterval: 5,
    },
    (location) => onFix(location.coords),
    (message) => onError?.(message),
  );
}
