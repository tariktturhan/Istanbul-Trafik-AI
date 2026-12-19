import { useEffect, useRef, useState } from 'react';

import type { GeoPoint } from '../services/geo';
import {
  evaluateFix,
  requestForegroundLocation,
  watchHighAccuracyPosition,
  type GpsMotionStatus,
} from '../services/locationService';

export type GpsPermission = 'unknown' | 'granted' | 'denied';

export interface CorridorGpsState {
  status: GpsMotionStatus;
  speedKmh: number;
  distanceMeters: number | null;
  permission: GpsPermission;
  error: string | null;
}

const IDLE: CorridorGpsState = {
  status: 'GPS_IDLE_OR_OFF_CORRIDOR',
  speedKmh: 0,
  distanceMeters: null,
  permission: 'unknown',
  error: null,
};

/**
 * Foreground GPS watch. While `enabled` is false the radio is not started.
 * Switching `trackKey` (the selected corridor) drops back to idle until the
 * next fix is scored against that corridor, so a speed from corridor A is
 * never written onto corridor B.
 */
export function useCorridorGps(enabled: boolean, trackKey: string, path: readonly GeoPoint[]): CorridorGpsState {
  const pathRef = useRef(path);
  pathRef.current = path;
  const [state, setState] = useState<CorridorGpsState>(IDLE);
  const [boundKey, setBoundKey] = useState(trackKey);
  const statusRef = useRef<GpsMotionStatus>(IDLE.status);

  if (boundKey !== trackKey) {
    statusRef.current = 'GPS_IDLE_OR_OFF_CORRIDOR';
    setBoundKey(trackKey);
    setState((prev) => ({ ...prev, status: 'GPS_IDLE_OR_OFF_CORRIDOR', distanceMeters: null }));
  } else {
    statusRef.current = state.status;
  }

  useEffect(() => {
    if (!enabled) {
      statusRef.current = 'GPS_IDLE_OR_OFF_CORRIDOR';
      setState((prev) => ({
        ...IDLE,
        permission: prev.permission,
      }));
      return;
    }

    let cancelled = false;
    let subscription: { remove: () => void } | null = null;

    void (async () => {
      try {
        const granted = await requestForegroundLocation();
        if (cancelled) return;
        if (!granted) {
          setState({ ...IDLE, permission: 'denied', error: 'Konum izni verilmedi.' });
          return;
        }
        setState((prev) => ({ ...prev, permission: 'granted', error: null }));
        subscription = await watchHighAccuracyPosition(
          (coords) => {
            const fix = evaluateFix(coords, pathRef.current, statusRef.current);
            statusRef.current = fix.status;
            setState({
              status: fix.status,
              speedKmh: fix.speedKmh,
              distanceMeters: fix.distanceMeters,
              permission: 'granted',
              error: null,
            });
          },
          (message) => {
            statusRef.current = 'GPS_IDLE_OR_OFF_CORRIDOR';
            setState((prev) => ({
              ...prev,
              status: 'GPS_IDLE_OR_OFF_CORRIDOR',
              error: message || 'Konum güncellemesi alınamadı.',
            }));
          },
        );
        if (cancelled) subscription.remove();
      } catch (err) {
        if (cancelled) return;
        statusRef.current = 'GPS_IDLE_OR_OFF_CORRIDOR';
        setState({
          ...IDLE,
          permission: 'denied',
          error: err instanceof Error ? err.message : 'Konum servisi başlatılamadı.',
        });
      }
    })();

    return () => {
      cancelled = true;
      subscription?.remove();
    };
  }, [enabled]);

  return state;
}
