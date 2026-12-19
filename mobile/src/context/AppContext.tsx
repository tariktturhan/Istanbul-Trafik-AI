import React, { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';

import { CORRIDORS, DEFAULT_CORRIDOR_ID, getCorridor, type Corridor } from '../data/corridors';
import { useCorridorGps, type GpsPermission } from '../hooks/useCorridorGps';
import type { GpsMotionStatus } from '../services/locationService';
import { FALLBACK_WEATHER, getCurrentWeather, type CurrentWeather } from '../services/weather';
import { loadTrips, mergeTrip, saveTrips, withoutTrip, type TripRecord } from '../services/tripHistory';
import {
  EMPTY_STORE,
  loadProfileStore,
  MAX_PROFILES,
  saveProfileStore,
  type ProfileStore,
  type VehicleProfile,
} from '../services/vehicleProfiles';

const WEATHER_REFRESH_MS = 15 * 60 * 1000;

interface AppContextValue {
  /** Vehicle profiles saved on this device. */
  vehicles: VehicleProfile[];
  activeVehicle: VehicleProfile | null;
  /** False until the stored profiles have been read from the device. */
  vehiclesLoaded: boolean;
  /** Inserts or replaces a profile by id; a new profile becomes active when none is. Callers enforce MAX_PROFILES. */
  upsertVehicle: (profile: VehicleProfile) => void;
  removeVehicle: (id: string) => void;
  setActiveVehicle: (id: string) => void;
  /** Searched routes, newest first. */
  trips: TripRecord[];
  addTrip: (trip: TripRecord) => void;
  deleteTrip: (id: string) => void;
  clearTrips: () => void;
  corridor: Corridor;
  selectCorridor: (id: string) => void;
  /** Speed sent to `/predict`. GPS overwrites it while the driver is moving on the corridor. */
  currentSpeed: number;
  setCurrentSpeed: (speed: number) => void;
  /** When true, a fix on the selected corridor overwrites `currentSpeed`. */
  gpsAuto: boolean;
  setGpsAuto: (enabled: boolean) => void;
  gpsStatus: GpsMotionStatus;
  gpsSpeedKmh: number;
  gpsPermission: GpsPermission;
  gpsError: string | null;
  weather: CurrentWeather;
  refreshWeather: () => Promise<void>;
  alertsEnabled: boolean;
  setAlertsEnabled: (enabled: boolean) => void;
}

const AppContext = createContext<AppContextValue | undefined>(undefined);

export function AppProvider({ children }: { children: ReactNode }) {
  const [corridorId, setCorridorId] = useState(DEFAULT_CORRIDOR_ID);
  const [speeds, setSpeeds] = useState<Record<string, number>>(() =>
    Object.fromEntries(CORRIDORS.map((c) => [c.id, c.defaultSpeed])),
  );
  const [weather, setWeather] = useState<CurrentWeather>(FALLBACK_WEATHER);
  const [alertsEnabled, setAlertsEnabled] = useState(true);
  const [gpsAuto, setGpsAuto] = useState(true);
  const [profiles, setProfiles] = useState<ProfileStore>(EMPTY_STORE);
  const [vehiclesLoaded, setVehiclesLoaded] = useState(false);

  useEffect(() => {
    let cancelled = false;
    void loadProfileStore().then((store) => {
      if (cancelled) return;
      setProfiles(store);
      setVehiclesLoaded(true);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // Persist only after the first read, so the empty default never overwrites saved profiles.
  useEffect(() => {
    if (!vehiclesLoaded) return;
    void saveProfileStore(profiles);
  }, [profiles, vehiclesLoaded]);

  const upsertVehicle = useCallback((profile: VehicleProfile) => {
    setProfiles((prev) => {
      const exists = prev.profiles.some((p) => p.id === profile.id);
      const nextProfiles = exists
        ? prev.profiles.map((p) => (p.id === profile.id ? profile : p))
        : [...prev.profiles, profile].slice(0, MAX_PROFILES);
      return { profiles: nextProfiles, activeId: prev.activeId ?? profile.id };
    });
  }, []);

  const removeVehicle = useCallback((id: string) => {
    setProfiles((prev) => {
      const nextProfiles = prev.profiles.filter((p) => p.id !== id);
      const activeId = prev.activeId === id ? (nextProfiles[0]?.id ?? null) : prev.activeId;
      return { profiles: nextProfiles, activeId };
    });
  }, []);

  const setActiveVehicle = useCallback((id: string) => {
    setProfiles((prev) => (prev.profiles.some((p) => p.id === id) ? { ...prev, activeId: id } : prev));
  }, []);

  const [trips, setTrips] = useState<TripRecord[]>([]);
  const [tripsLoaded, setTripsLoaded] = useState(false);

  useEffect(() => {
    let cancelled = false;
    void loadTrips().then((stored) => {
      if (cancelled) return;
      setTrips(stored);
      setTripsLoaded(true);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!tripsLoaded) return;
    void saveTrips(trips);
  }, [trips, tripsLoaded]);

  const addTrip = useCallback((trip: TripRecord) => {
    setTrips((prev) => mergeTrip(prev, trip));
  }, []);

  const deleteTrip = useCallback((id: string) => {
    setTrips((prev) => withoutTrip(prev, id));
  }, []);

  const clearTripList = useCallback(() => setTrips([]), []);

  const activeVehicle = useMemo(
    () => profiles.profiles.find((p) => p.id === profiles.activeId) ?? null,
    [profiles],
  );

  const refreshWeather = useCallback(async () => {
    setWeather(await getCurrentWeather());
  }, []);

  useEffect(() => {
    void refreshWeather();
    const timer = setInterval(() => void refreshWeather(), WEATHER_REFRESH_MS);
    return () => clearInterval(timer);
  }, [refreshWeather]);

  const corridor = getCorridor(corridorId);
  const currentSpeed = speeds[corridor.id] ?? corridor.defaultSpeed;
  const gps = useCorridorGps(gpsAuto, corridor.id, corridor.path);

  const setCurrentSpeed = useCallback(
    (speed: number) => {
      const clamped = Math.max(0, Math.min(150, Math.round(speed)));
      setSpeeds((prev) => (prev[corridorId] === clamped ? prev : { ...prev, [corridorId]: clamped }));
    },
    [corridorId],
  );

  useEffect(() => {
    if (!gpsAuto || gps.status !== 'GPS_ACTIVE_ON_CORRIDOR') return;
    setCurrentSpeed(gps.speedKmh);
  }, [gpsAuto, gps.status, gps.speedKmh, setCurrentSpeed]);

  const value = useMemo<AppContextValue>(
    () => ({
      vehicles: profiles.profiles,
      activeVehicle,
      vehiclesLoaded,
      upsertVehicle,
      removeVehicle,
      setActiveVehicle,
      trips,
      addTrip,
      deleteTrip,
      clearTrips: clearTripList,
      corridor,
      selectCorridor: setCorridorId,
      currentSpeed,
      setCurrentSpeed,
      gpsAuto,
      setGpsAuto,
      gpsStatus: gps.status,
      gpsSpeedKmh: gps.speedKmh,
      gpsPermission: gps.permission,
      gpsError: gps.error,
      weather,
      refreshWeather,
      alertsEnabled,
      setAlertsEnabled,
    }),
    [
      profiles.profiles,
      activeVehicle,
      vehiclesLoaded,
      upsertVehicle,
      removeVehicle,
      setActiveVehicle,
      trips,
      addTrip,
      deleteTrip,
      clearTripList,
      corridor,
      currentSpeed,
      setCurrentSpeed,
      gpsAuto,
      gps.status,
      gps.speedKmh,
      gps.permission,
      gps.error,
      weather,
      refreshWeather,
      alertsEnabled,
    ],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp(): AppContextValue {
  const value = useContext(AppContext);
  if (!value) throw new Error('useApp must be used inside <AppProvider>');
  return value;
}
