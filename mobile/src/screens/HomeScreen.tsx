import { Activity, BrainCircuit, Car, CircleCheck, ListOrdered, Navigation, RefreshCw, TriangleAlert } from 'lucide-react-native';
import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ActivityIndicator, AppState, Keyboard, Platform, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import MapView, { type MapMarker, Marker, Polyline, PROVIDER_GOOGLE, type Region } from 'react-native-maps';
import Animated, { FadeInUp } from 'react-native-reanimated';
import { SafeAreaView } from 'react-native-safe-area-context';
import { CityWakeCard } from '../components/CityWakeCard';
import { CorridorSelector } from '../components/CorridorSelector';
import { NavigationOverlay } from '../components/NavigationOverlay';
import { OfflineBanner } from '../components/OfflineBanner';
import { ParkingMarker } from '../components/ParkingMarker';
import { RouteSearchBar, type SearchField } from '../components/RouteSearchBar';
import { RouteStopsModal } from '../components/RouteStopsModal';
import { WeatherBadge } from '../components/WeatherBadge';
import { useApp } from '../context/AppContext';
import { CORRIDORS } from '../data/corridors';
import { useParking, usePrediction } from '../hooks/useTrafficData';
import type { TabScreenProps } from '../navigation/types';
import { predictRoute, searchPlaces, estimateFuel, getHealth, ApiError, isTransientRouteError } from '../services/api';
import { getCachedRoute, putCachedRoute, routeCacheKey } from '../services/routeCache';
import { haversineMeters } from '../services/geo';
import { acquireUserLocation } from '../services/locationService';
import { newTripId, type TripRecord } from '../services/tripHistory';
import {
  consumptionUnit,
  displayVehicleName,
  fuelLabel,
  isElectric,
  type VehicleProfile,
} from '../services/vehicleProfiles';
import {
  cardStyle,
  colors,
  congestionColor,
  darkMapStyle,
  glow,
  palette,
  radius,
  spacing,
  tabBarStyle,
  typography,
  withAlpha,
} from '../theme';
import type {
  FuelEstimateResponse,
  PlaceHit,
  RouteHorizon,
  RouteLatLng,
  RouteOption,
  RoutePredictResponse,
  RouteStop,
} from '../types/api';
import {
  congestionPercent,
  findHorizon,
  firstHeavyHorizon,
  formatChange,
  horizonHours,
  percentChange,
} from '../utils/format';

const ISTANBUL_REGION: Region = {
  latitude: 41.03,
  longitude: 29.02,
  latitudeDelta: 0.32,
  longitudeDelta: 0.32,
};

const GPS_ORIGIN_LABEL = 'Mevcut GPS konumu';
const ROUTE_RETRY_MESSAGE = 'Bağlantı gecikti — Tekrar Dene';
/** How often to re-check the backend while mock data is on screen. */
const BACKEND_PROBE_MS = 5_000;

interface MapPoint {
  latitude: number;
  longitude: number;
  label: string;
}

function isInIstanbul(point: { latitude: number; longitude: number }): boolean {
  return point.latitude >= 40.7 && point.latitude <= 41.45 && point.longitude >= 27.85 && point.longitude <= 29.8;
}

const ROUTE_GREEN = '#10B981';
const ROUTE_AMBER = '#F59E0B';
const ROUTE_RED = '#EF4444';
const INACTIVE_ROUTE_COLOR = 'rgba(100, 116, 139, 0.55)';
const TRAVELED_ROUTE_COLOR = 'rgba(100, 116, 139, 0.45)';
const NAV_CASE_COLOR = 'rgba(7, 13, 25, 0.92)';
const NAV_CYAN = '#00D4FF';
const NAV_NAVY = '#070D19';
const NAV_CORE_WIDTH = 7;
const NAV_CASE_WIDTH = 9;

function segmentColor(level: string): string {
  if (level === 'red') return ROUTE_RED;
  if (level === 'orange' || level === 'yellow') return ROUTE_AMBER;
  return ROUTE_GREEN;
}

/** The selected alternative in the top-level response shape the card and stops modal read. */
function optionAsRoute(route: RoutePredictResponse, option: RouteOption): RoutePredictResponse {
  return {
    ...route,
    total_distance_km: option.distance_km,
    predicted_duration_minutes: option.duration_minutes,
    segments: option.segments,
    overall_congestion: option.congestion_ratio * 100,
    polyline_coords: option.polyline,
    stops: option.stops,
    free_flow_duration_minutes: option.free_flow_minutes,
    total_delay_minutes: option.delay_minutes,
    steps: option.steps,
  };
}

function pairToLatLng(pair: readonly number[]): RouteLatLng {
  return { latitude: pair[1], longitude: pair[0] };
}

function lerpLatLng(a: RouteLatLng, b: RouteLatLng, t: number): RouteLatLng {
  return {
    latitude: a.latitude + (b.latitude - a.latitude) * t,
    longitude: a.longitude + (b.longitude - a.longitude) * t,
  };
}

/** Split AI congestion segments at live/demo progress without rounding GeoJSON coordinates. */
function splitNavSegments(
  segments: RoutePredictResponse['segments'],
  alongMeters: number,
): { traveled: RouteLatLng[]; ahead: Array<{ color: string; coordinates: RouteLatLng[] }> } {
  const traveled: RouteLatLng[] = [];
  const ahead: Array<{ color: string; coordinates: RouteLatLng[] }> = [];
  let cursor = 0;
  const cut = Math.max(0, alongMeters);

  for (const segment of segments) {
    const points = segment.coordinates.filter((pair) => pair.length >= 2).map(pairToLatLng);
    if (points.length < 2) continue;
    const behind: RouteLatLng[] = [];
    const remaining: RouteLatLng[] = [];
    for (let index = 1; index < points.length; index += 1) {
      const start = points[index - 1];
      const end = points[index];
      const length = haversineMeters(start, end);
      const startAlong = cursor;
      const endAlong = cursor + length;
      cursor = endAlong;
      if (endAlong <= cut) {
        if (behind.length === 0) behind.push(start);
        behind.push(end);
      } else if (startAlong >= cut) {
        if (remaining.length === 0) remaining.push(start);
        remaining.push(end);
      } else {
        const ratio = length <= 0 ? 1 : (cut - startAlong) / length;
        const mid = lerpLatLng(start, end, ratio);
        if (behind.length === 0) behind.push(start);
        behind.push(mid);
        remaining.push(mid, end);
      }
    }
    if (behind.length >= 2) {
      if (traveled.length === 0) traveled.push(behind[0]);
      traveled.push(...behind.slice(1));
    }
    if (remaining.length >= 2) {
      ahead.push({ color: segmentColor(segment.congestion_level), coordinates: remaining });
    }
  }

  return { traveled, ahead };
}

function sample<T>(points: T[], count: number): T[] {
  const stride = Math.max(1, Math.floor(points.length / count));
  return points.filter((_, index) => index % stride === 0);
}

/** Where an alternative strays farthest from the active line, so its duration pill does not sit on it. */
function pillAnchor(line: RouteLatLng[], active: RouteLatLng[]): RouteLatLng | null {
  if (line.length < 2) return null;
  const middle = line[Math.floor(line.length / 2)];
  const candidates = sample(line.slice(Math.floor(line.length * 0.2), Math.ceil(line.length * 0.8)), 40);
  const reference = sample(active, 40);
  if (candidates.length === 0 || reference.length === 0) return middle;
  let best = middle;
  let bestGap = -1;
  for (const point of candidates) {
    let gap = Infinity;
    for (const other of reference) gap = Math.min(gap, haversineMeters(point, other));
    if (gap > bestGap) {
      bestGap = gap;
      best = point;
    }
  }
  return best;
}

interface FuelState {
  key: string;
  estimate: FuelEstimateResponse | null;
  error: string | null;
}

export function HomeScreen({ navigation }: TabScreenProps<'Home'>) {
  const { corridor, selectCorridor, currentSpeed, weather, refreshWeather, activeVehicle, addTrip } = useApp();
  const prediction = usePrediction();
  const parking = useParking();
  const [showParking, setShowParking] = useState(false);
  const mapRef = useRef<MapView>(null);
  const ignoreNextMapPress = useRef(false);

  const [gps, setGps] = useState<MapPoint | null>(null);
  const [gpsHint, setGpsHint] = useState('Konum alınıyor…');
  const [locationGranted, setLocationGranted] = useState(false);
  const locateSeq = useRef(0);
  const gpsRef = useRef<MapPoint | null>(null);
  const centeredOnUser = useRef(false);
  const [originText, setOriginText] = useState('');
  const [destText, setDestText] = useState('');
  const [originPick, setOriginPick] = useState<MapPoint | null>(null);
  const [destPick, setDestPick] = useState<MapPoint | null>(null);
  const [activeField, setActiveField] = useState<SearchField | null>(null);
  const [suggestions, setSuggestions] = useState<PlaceHit[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [route, setRoute] = useState<RoutePredictResponse | null>(null);
  const [routeLoading, setRouteLoading] = useState(false);
  const [routeError, setRouteError] = useState<string | null>(null);
  /** The last failure was a connection hiccup (not a 4xx): offer "Tekrar Dene". */
  const [routeRetryable, setRouteRetryable] = useState(false);
  const [routeAttempt, setRouteAttempt] = useState(0);
  const routeAbort = useRef<AbortController | null>(null);
  const [stopsVisible, setStopsVisible] = useState(false);
  const [focusedStop, setFocusedStop] = useState<RouteStop | null>(null);
  const [horizon, setHorizon] = useState<RouteHorizon>(0);
  /** null follows the AI-fastest alternative. */
  const [selectedRouteId, setSelectedRouteId] = useState<string | null>(null);
  const [pillTracksViews, setPillTracksViews] = useState(true);
  const [parkingTracksViews, setParkingTracksViews] = useState(true);
  const [cityAwake, setCityAwake] = useState(false);
  /** Snapshot of the route being driven; non-null while turn-by-turn navigation is open. */
  const [navRoute, setNavRoute] = useState<RoutePredictResponse | null>(null);
  const [navDemo, setNavDemo] = useState(false);
  const [navAlong, setNavAlong] = useState(0);
  const navigating = navRoute !== null;
  const wakeSettled = Number(prediction.data !== undefined || !prediction.loading) + Number(parking.data !== undefined || !parking.loading);
  const parkingCount = parking.data?.data.facilities.length ?? 0;
  const reloadParking = parking.reload;

  const parkingRetried = useRef(false);
  const reloadPrediction = prediction.reload;
  const showingFallback = prediction.data?.source === 'fallback' || parking.data?.source === 'fallback';

  // The app often opens while the backend is still loading its traffic history
  // (~35 s). Instead of staying on mock data, keep probing /health and pull the
  // live data as soon as the backend answers.
  useEffect(() => {
    if (!showingFallback) return;
    let cancelled = false;
    let probing = false;
    const probe = () => {
      if (probing) return;
      probing = true;
      getHealth()
        .then(() => {
          if (cancelled) return;
          console.log('[api] backend reachable again — reloading live data');
          void reloadPrediction();
          void reloadParking();
        })
        .catch(() => undefined)
        .finally(() => {
          probing = false;
        });
    };
    const timer = setInterval(probe, BACKEND_PROBE_MS);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [showingFallback, reloadPrediction, reloadParking]);

  useEffect(() => {
    if (!showParking) {
      parkingRetried.current = false;
      return;
    }
    if (parkingCount > 0 || parking.loading || parkingRetried.current) return;
    parkingRetried.current = true;
    void reloadParking();
  }, [showParking, parkingCount, parking.loading, reloadParking]);

  // Custom marker views must be tracked until they lay out, otherwise
  // the map snapshots an empty bitmap and the pins stay invisible.
  useEffect(() => {
    if (!showParking) return;
    setParkingTracksViews(true);
    const timer = setTimeout(() => setParkingTracksViews(false), 1200);
    return () => clearTimeout(timer);
  }, [showParking, parking.data]);
  const focusedMarkerRef = useRef<MapMarker>(null);
  const searchSeq = useRef(0);
  const routeSeq = useRef(0);
  const routeTripKey = useRef<string | null>(null);
  const fittedTripKey = useRef<string | null>(null);

  const originPoint = originPick ?? (originText.trim() ? null : gps);
  const routeMode = destPick != null;

  const alternatives = useMemo(() => route?.alternatives ?? [], [route]);
  const selectedOption = alternatives.find((option) => option.id === selectedRouteId) ?? alternatives[0] ?? null;
  const selectedIndex = selectedOption ? alternatives.indexOf(selectedOption) : -1;
  const activeRoute = useMemo(
    () => (route && selectedOption ? optionAsRoute(route, selectedOption) : route),
    [route, selectedOption],
  );
  const inactiveOptions = navigating ? [] : alternatives.filter((option) => option !== selectedOption);
  const pillAnchors = useMemo(() => {
    const active = selectedOption?.polyline ?? [];
    const anchors: Record<string, RouteLatLng | null> = {};
    for (const option of alternatives) {
      if (option !== selectedOption) anchors[option.id] = pillAnchor(option.polyline, active);
    }
    return anchors;
  }, [alternatives, selectedOption]);

  useEffect(() => {
    setPillTracksViews(true);
    const timer = setTimeout(() => setPillTracksViews(false), 1200);
    return () => clearTimeout(timer);
  }, [route, selectedOption]);

  // Fuel and CO2 for the chosen alternative and the active vehicle. Stale results are dropped via `key`.
  const fuelKey =
    selectedOption && activeVehicle
      ? `${selectedOption.id}|${activeVehicle.id}|${activeVehicle.fuel}|${activeVehicle.consumption}`
      : null;
  const [fuelState, setFuelState] = useState<FuelState | null>(null);
  const fuelCurrent = fuelState && fuelKey && fuelState.key === fuelKey ? fuelState : null;
  const fuelEstimate = fuelCurrent?.estimate ?? null;
  const fuelError = fuelCurrent?.error ?? null;
  const fuelLoading = fuelKey !== null && fuelCurrent === null;

  useEffect(() => {
    if (!fuelKey || !selectedOption || !activeVehicle) {
      setFuelState(null);
      return;
    }
    const controller = new AbortController();
    setFuelState(null);
    const segments = selectedOption.segments
      .filter((segment) => segment.coordinates.length >= 2)
      .map((segment) => ({ coordinates: segment.coordinates, speed_kmh: segment.speed_kmh }));
    estimateFuel(
      {
        vehicle: { fuel_type: activeVehicle.fuel, consumption_per_100km: activeVehicle.consumption },
        segments,
      },
      { signal: controller.signal },
    )
      .then((estimate) => setFuelState({ key: fuelKey, estimate, error: null }))
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setFuelState({
          key: fuelKey,
          estimate: null,
          error: error instanceof Error ? error.message : 'Yakıt hesaplanamadı',
        });
      });
    return () => controller.abort();
    // selectedOption identity changes with every calculated route, so the key alone is not enough.
  }, [fuelKey, selectedOption]);

  // Searched routes are kept per device. Vehicle routes wait for the fuel estimate so the entry is complete.
  const lastRecorded = useRef<string | null>(null);
  useEffect(() => {
    if (!route || !selectedOption || !originPoint || !destPick) {
      lastRecorded.current = null;
      return;
    }
    if (activeVehicle && fuelCurrent === null) return;
    const recordKey = `${routeTripKey.current}|${selectedOption.id}|${activeVehicle?.id ?? ''}|${selectedOption.distance_km}`;
    if (lastRecorded.current === recordKey) return;
    lastRecorded.current = recordKey;
    const electricTrip = activeVehicle ? isElectric(activeVehicle.fuel) : false;
    const trip: TripRecord = {
      id: newTripId(),
      originLabel: originPoint.label,
      destinationLabel: destPick.label,
      originLat: originPoint.latitude,
      originLon: originPoint.longitude,
      destLat: destPick.latitude,
      destLon: destPick.longitude,
      distanceKm: selectedOption.distance_km,
      durationMinutes: selectedOption.duration_minutes,
      vehicleId: activeVehicle?.id ?? null,
      vehicleName: activeVehicle ? displayVehicleName(activeVehicle) : null,
      fuelLitres: fuelEstimate && !electricTrip ? fuelEstimate.fuel_litres : null,
      energyKwh: fuelEstimate && electricTrip ? fuelEstimate.energy_kwh : null,
      co2Kg: fuelEstimate ? fuelEstimate.co2_kg : null,
      searchedAt: Date.now(),
    };
    addTrip(trip);
  }, [route, selectedOption, originPoint, destPick, activeVehicle, fuelCurrent, fuelEstimate, addTrip]);

  const selectRoute = useCallback((id: string) => {
    setSelectedRouteId(id);
    setFocusedStop(null);
  }, []);

  // Polyline/marker taps can also reach the map's onPress; drop that one press only.
  const swallowMapPress = useCallback(() => {
    ignoreNextMapPress.current = true;
    setTimeout(() => {
      ignoreNextMapPress.current = false;
    }, 400);
  }, []);

  useEffect(() => {
    navigation.setOptions({ tabBarStyle: navigating ? { display: 'none' } : tabBarStyle });
  }, [navigation, navigating]);

  const startNavigation = useCallback(() => {
    if (!activeRoute || activeRoute.polyline_coords.length < 2) return;
    Keyboard.dismiss();
    setStopsVisible(false);
    setFocusedStop(null);
    setActiveField(null);
    setSuggestions([]);
    setNavDemo(false);
    setNavAlong(0);
    setNavRoute(activeRoute);
  }, [activeRoute]);

  const exitNavigation = useCallback(() => {
    const line = navRoute?.polyline_coords ?? [];
    setNavRoute(null);
    setNavDemo(false);
    setNavAlong(0);
    mapRef.current?.animateCamera({ pitch: 0, heading: 0 }, { duration: 300 });
    setTimeout(() => {
      if (line.length < 2) return;
      mapRef.current?.fitToCoordinates(line, {
        edgePadding: { top: 240, right: 48, bottom: 320, left: 48 },
        animated: true,
      });
    }, 350);
  }, [navRoute]);

  const focusCorridor = useCallback(() => {
    mapRef.current?.fitToCoordinates(corridor.path, {
      edgePadding: { top: 220, right: 70, bottom: 260, left: 70 },
      animated: true,
    });
  }, [corridor]);

  useEffect(() => {
    if (routeMode) return;
    focusCorridor();
  }, [focusCorridor, routeMode]);

  const locateUser = useCallback(async () => {
    const seq = ++locateSeq.current;
    setGpsHint('Konum alınıyor…');
    const result = await acquireUserLocation((point) => {
      if (seq !== locateSeq.current) return;
      setLocationGranted(true);
      // Ignore sub-50 m refinements so the cached → fresh update does not re-request the route.
      setGps((current) =>
        current && haversineMeters(current, point) < 50 ? current : { ...point, label: GPS_ORIGIN_LABEL },
      );
      setGpsHint(GPS_ORIGIN_LABEL);
    });
    if (seq !== locateSeq.current) return;
    setLocationGranted(result !== 'denied');
    if (result === 'denied') setGpsHint('Konum izni yok — dokunarak tekrar deneyin');
    else if (result === 'unavailable') setGpsHint('Konum alınamadı — dokunarak tekrar deneyin');
  }, []);

  useEffect(() => {
    void locateUser();
    return () => {
      locateSeq.current += 1;
    };
  }, [locateUser]);

  // Permission granted in Settings, or GPS switched on, while the app was in the background.
  useEffect(() => {
    const subscription = AppState.addEventListener('change', (next) => {
      if (next === 'active' && !gpsRef.current) void locateUser();
    });
    return () => subscription.remove();
  }, [locateUser]);

  useEffect(() => {
    gpsRef.current = gps;
    if (!gps || centeredOnUser.current) return;
    centeredOnUser.current = true;
    if (routeMode || originPick || originText.trim()) return;
    if (!isInIstanbul(gps)) return;
    mapRef.current?.animateToRegion(
      { latitude: gps.latitude, longitude: gps.longitude, latitudeDelta: 0.06, longitudeDelta: 0.06 },
      700,
    );
  }, [gps, routeMode, originPick, originText]);

  useEffect(() => {
    const query = (activeField === 'origin' ? originText : destText).trim();
    if (!activeField || query.length < 2) {
      setSuggestions([]);
      setSearchError(null);
      setSearching(false);
      return;
    }
    const seq = ++searchSeq.current;
    const timer = setTimeout(() => {
      setSearching(true);
      void searchPlaces(query)
        .then((data) => {
          if (seq !== searchSeq.current) return;
          setSuggestions(data.results);
          setSearchError(data.results.length === 0 ? 'Sonuç bulunamadı' : null);
        })
        .catch((error: unknown) => {
          if (seq !== searchSeq.current) return;
          setSuggestions([]);
          setSearchError(error instanceof Error ? error.message : 'Arama yapılamadı');
        })
        .finally(() => {
          if (seq === searchSeq.current) setSearching(false);
        });
    }, 350);
    return () => clearTimeout(timer);
  }, [activeField, originText, destText]);

  useEffect(() => {
    if (!originPoint || !destPick) {
      setRoute(null);
      setRouteError(null);
      setRouteRetryable(false);
      setRouteLoading(false);
      return;
    }
    const seq = ++routeSeq.current;
    const tripKey = `${originPoint.latitude},${originPoint.longitude}>${destPick.latitude},${destPick.longitude}`;
    const start = { lat: originPoint.latitude, lon: originPoint.longitude };
    const end = { lat: destPick.latitude, lon: destPick.longitude };
    const cacheKey = routeCacheKey(start, end, horizon);
    const showRoute = (data: RoutePredictResponse) => {
      // A new trip starts on the AI pick; a horizon switch keeps the chosen alternative.
      if (routeTripKey.current !== tripKey) setSelectedRouteId(null);
      routeTripKey.current = tripKey;
      setRoute(data);
    };

    const cached = getCachedRoute(cacheKey);
    if (cached) {
      showRoute(cached);
      setRouteError(null);
      setRouteRetryable(false);
      setRouteLoading(false);
      return () => {
        routeSeq.current += 1;
      };
    }

    const controller = new AbortController();
    routeAbort.current = controller;
    setRouteLoading(true);
    setRouteError(null);
    setRouteRetryable(false);
    void predictRoute({ start, end, horizon_hours: horizon }, { signal: controller.signal })
      .then((data) => {
        putCachedRoute(cacheKey, data);
        if (seq !== routeSeq.current) return;
        showRoute(data);
      })
      .catch((error: unknown) => {
        if (seq !== routeSeq.current || controller.signal.aborted) return;
        if (error instanceof ApiError && error.superseded) return;
        // A failed horizon switch keeps the same trip's last route on screen.
        if (routeTripKey.current !== tripKey) setRoute(null);
        const transient = isTransientRouteError(error);
        setRouteRetryable(transient);
        setRouteError(
          transient ? ROUTE_RETRY_MESSAGE : error instanceof Error ? error.message : 'Rota hesaplanamadı',
        );
      })
      .finally(() => {
        if (seq === routeSeq.current) setRouteLoading(false);
      });
    return () => {
      routeSeq.current += 1;
      controller.abort();
      if (routeAbort.current === controller) routeAbort.current = null;
    };
  }, [originPoint, destPick, horizon, routeAttempt]);

  useEffect(() => {
    setFocusedStop(null);
    if (!route?.polyline_coords.length) {
      fittedTripKey.current = null;
      return;
    }
    // Horizon switches re-score the same trip; keep the user's map view.
    if (fittedTripKey.current === routeTripKey.current) return;
    fittedTripKey.current = routeTripKey.current;
    const everyRoute = route.alternatives?.flatMap((option) => option.polyline) ?? [];
    mapRef.current?.fitToCoordinates(everyRoute.length ? everyRoute : route.polyline_coords, {
      edgePadding: { top: 240, right: 48, bottom: 320, left: 48 },
      animated: true,
    });
  }, [route]);

  useEffect(() => {
    if (!focusedStop) return;
    const delta = 0.012;
    // Shift the centre south so the stop sits above the bottom route card.
    mapRef.current?.animateToRegion(
      {
        latitude: focusedStop.lat - delta * 0.18,
        longitude: focusedStop.lon,
        latitudeDelta: delta,
        longitudeDelta: delta,
      },
      700,
    );
    const timer = setTimeout(() => focusedMarkerRef.current?.showCallout(), 800);
    return () => clearTimeout(timer);
  }, [focusedStop]);

  const forecast = prediction.data?.data;
  const nextHour = findHorizon(forecast, 1);
  const reference = forecast?.reference_speed ?? 0;
  const nowCongestion = reference > 0 ? congestionPercent(currentSpeed, reference) : undefined;
  const selectedColor = congestionColor(activeRoute?.overall_congestion ?? nextHour?.congestion_index ?? nowCongestion ?? 0);
  const onNavAlong = useCallback((along: number) => {
    const snapped = Math.round(along / 8) * 8;
    setNavAlong((prev) => (Math.abs(prev - snapped) < 1 ? prev : snapped));
  }, []);
  const navPaint = useMemo(
    () => (navigating && activeRoute ? splitNavSegments(activeRoute.segments, navAlong) : null),
    [navigating, activeRoute, navAlong],
  );
  const nowColor = nowCongestion === undefined ? palette.emerald : congestionColor(nowCongestion);
  const nextChange = nextHour ? percentChange(currentSpeed, nextHour.predicted_speed) : null;
  const heavy = firstHeavyHorizon(forecast);
  const showWakeCard = !cityAwake && !routeMode;
  const offline = prediction.data?.source === 'fallback' || parking.data?.source === 'fallback';
  const offlineReason = [
    prediction.data?.error && `Tahmin: ${prediction.data.error}`,
    parking.data?.error && `Otopark: ${parking.data.error}`,
  ]
    .filter(Boolean)
    .join('\n');
  const facilities = (parking.data?.data.facilities ?? []).filter(
    (f) => Number.isFinite(f.latitude) && Number.isFinite(f.longitude) && f.latitude !== 0 && f.longitude !== 0,
  );
  const averageSpeed =
    activeRoute && activeRoute.predicted_duration_minutes > 0
      ? activeRoute.total_distance_km / (activeRoute.predicted_duration_minutes / 60)
      : 0;

  function onChangeOrigin(text: string) {
    setOriginText(text);
    setActiveField('origin');
    setOriginPick((current) => (current && text === current.label ? current : null));
  }

  function onChangeDestination(text: string) {
    setDestText(text);
    setActiveField('destination');
    setDestPick((current) => (current && text === current.label ? current : null));
  }

  function onPick(place: PlaceHit) {
    const point = { latitude: place.lat, longitude: place.lon, label: place.name };
    if (activeField === 'origin') {
      setOriginText(place.name);
      setOriginPick(point);
    } else {
      setDestText(place.name);
      setDestPick(point);
    }
    setSuggestions([]);
    setSearchError(null);
    setActiveField(null);
    Keyboard.dismiss();
  }

  function dropDestination(latitude: number, longitude: number) {
    const label = 'Haritada seçilen nokta';
    setDestText(label);
    setDestPick({ latitude, longitude, label });
    setSuggestions([]);
    setSearchError(null);
    setActiveField(null);
    Keyboard.dismiss();
  }

  function clearRoute() {
    routeSeq.current += 1;
    routeAbort.current?.abort();
    routeAbort.current = null;
    setDestPick(null);
    setDestText('');
    setRoute(null);
    setRouteError(null);
    setRouteRetryable(false);
    setRouteLoading(false);
    setSuggestions([]);
    setActiveField(null);
    setStopsVisible(false);
    setFocusedStop(null);
    setHorizon(0);
    setSelectedRouteId(null);
    routeTripKey.current = null;
  }

  function retryRoute() {
    setRouteAttempt((n) => n + 1);
  }

  function focusStop(stop: RouteStop) {
    setStopsVisible(false);
    setFocusedStop(stop);
  }

  return (
    <View style={styles.root}>
      <MapView
        ref={mapRef}
        style={StyleSheet.absoluteFill}
        provider={Platform.OS === 'android' ? PROVIDER_GOOGLE : undefined}
        customMapStyle={darkMapStyle}
        userInterfaceStyle="dark"
        initialRegion={ISTANBUL_REGION}
        onMapReady={() => {
          if (routeMode) return;
          const user = gpsRef.current;
          if (user && isInIstanbul(user) && !originPick && !originText.trim()) {
            mapRef.current?.animateToRegion(
              { latitude: user.latitude, longitude: user.longitude, latitudeDelta: 0.06, longitudeDelta: 0.06 },
              0,
            );
          } else {
            focusCorridor();
          }
        }}
        onPress={(event) => {
          if (ignoreNextMapPress.current) {
            ignoreNextMapPress.current = false;
            return;
          }
          if (navigating) return;
          dropDestination(event.nativeEvent.coordinate.latitude, event.nativeEvent.coordinate.longitude);
        }}
        onLongPress={(event) => {
          if (navigating) return;
          dropDestination(event.nativeEvent.coordinate.latitude, event.nativeEvent.coordinate.longitude);
        }}
        scrollEnabled={!navigating}
        zoomEnabled={!navigating}
        rotateEnabled={!navigating}
        pitchEnabled={!navigating}
        showsUserLocation={locationGranted && !(navigating && navDemo)}
        showsMyLocationButton={false}
        showsCompass={false}
        toolbarEnabled={false}
        showsPointsOfInterests={false}
      >
        {routeMode
          ? null
          : CORRIDORS.map((c) => {
              const selected = c.id === corridor.id;
              return selected ? (
                <Fragment key={c.id}>
                  <Polyline
                    coordinates={c.path}
                    strokeColor={withAlpha(selectedColor, 0.3)}
                    strokeWidth={16}
                    lineCap="round"
                    lineJoin="round"
                    zIndex={1}
                  />
                  <Polyline
                    coordinates={c.path}
                    strokeColor={selectedColor}
                    strokeWidth={6}
                    lineCap="round"
                    lineJoin="round"
                    zIndex={2}
                  />
                </Fragment>
              ) : (
                <Polyline
                  key={c.id}
                  coordinates={c.path}
                  strokeColor={withAlpha(colors.primary, 0.55)}
                  strokeWidth={4}
                  lineCap="round"
                  lineJoin="round"
                  tappable
                  onPress={() => {
                    ignoreNextMapPress.current = true;
                    selectCorridor(c.id);
                  }}
                />
              );
            })}
        {inactiveOptions.map((option) =>
          option.polyline.length < 2 ? null : (
            <Polyline
              key={`alt-${option.id}`}
              coordinates={option.polyline}
              strokeColor={INACTIVE_ROUTE_COLOR}
              strokeWidth={4}
              lineCap="round"
              lineJoin="round"
              zIndex={3}
              tappable
              onPress={() => {
                swallowMapPress();
                selectRoute(option.id);
              }}
            />
          ),
        )}
        {inactiveOptions.map((option) => {
          const anchor = pillAnchors[option.id];
          if (!anchor) return null;
          return (
            <Marker
              key={`alt-pill-${option.id}`}
              coordinate={anchor}
              anchor={{ x: 0.5, y: 0.5 }}
              tracksViewChanges={pillTracksViews}
              zIndex={7}
              onPress={() => {
                swallowMapPress();
                selectRoute(option.id);
              }}
            >
              <View collapsable={false} style={styles.altPill}>
                <Text style={styles.altPillText}>{Math.round(option.duration_minutes)} dk</Text>
              </View>
            </Marker>
          );
        })}
        {navPaint ? (
          <>
            {navPaint.traveled.length >= 2 ? (
              <Polyline
                coordinates={navPaint.traveled}
                strokeColor={TRAVELED_ROUTE_COLOR}
                strokeWidth={NAV_CORE_WIDTH}
                lineCap="round"
                lineJoin="round"
                zIndex={8}
              />
            ) : null}
            {navPaint.ahead.map((piece, index) => (
              <Fragment key={`nav-ahead-${index}`}>
                <Polyline
                  coordinates={piece.coordinates}
                  strokeColor={NAV_CASE_COLOR}
                  strokeWidth={NAV_CASE_WIDTH}
                  lineCap="round"
                  lineJoin="round"
                  zIndex={9}
                />
                <Polyline
                  coordinates={piece.coordinates}
                  strokeColor={piece.color}
                  strokeWidth={NAV_CORE_WIDTH}
                  lineCap="round"
                  lineJoin="round"
                  zIndex={10}
                />
              </Fragment>
            ))}
          </>
        ) : (
          activeRoute?.segments.map((segment, index) => {
              const coordinates = segment.coordinates
                .filter((pair) => pair.length >= 2)
                .map(([lon, lat]) => ({ latitude: lat, longitude: lon }));
              if (coordinates.length < 2) return null;
              const color = segmentColor(segment.congestion_level);
              return (
                <Fragment key={`seg-${selectedOption?.id ?? 'route'}-${index}`}>
                  <Polyline
                    coordinates={coordinates}
                    strokeColor={withAlpha(color, 0.28)}
                    strokeWidth={14}
                    lineCap="round"
                    lineJoin="round"
                    zIndex={9}
                  />
                  <Polyline
                    coordinates={coordinates}
                    strokeColor={color}
                    strokeWidth={6}
                    lineCap="round"
                    lineJoin="round"
                    zIndex={10}
                  />
                </Fragment>
              );
            })
        )}
        {originPoint && routeMode && !navigating ? (
          <Marker
            coordinate={originPoint}
            title="Başlangıç"
            description={originPoint.label}
            pinColor={palette.cyan}
          />
        ) : null}
        {destPick ? (
          <Marker coordinate={destPick} title="Varış" description={destPick.label} pinColor={palette.coral} />
        ) : null}
        {(navigating ? [] : (activeRoute?.stops?.slice(1, -1) ?? [])).map((stop) => (
          <Marker
            key={`stop-${selectedOption?.id ?? 'route'}-${stop.stop_index}`}
            coordinate={{ latitude: stop.lat, longitude: stop.lon }}
            title={stop.name}
            description={`+${stop.estimated_arrival_min.toFixed(1)} dk · ${Math.round(stop.predicted_speed_kmh)} km/sa`}
            anchor={{ x: 0.5, y: 0.5 }}
            zIndex={5}
          >
            <View style={[styles.stopDot, { borderColor: segmentColor(stopSegmentLevel(stop)) }]} />
          </Marker>
        ))}
        {focusedStop ? (
          <Marker
            ref={focusedMarkerRef}
            key={`focus-${focusedStop.stop_index}`}
            coordinate={{ latitude: focusedStop.lat, longitude: focusedStop.lon }}
            title={`${focusedStop.stop_index}. ${focusedStop.name}`}
            description={`+${focusedStop.estimated_arrival_min.toFixed(1)} dk · ${Math.round(
              focusedStop.predicted_speed_kmh,
            )} km/sa · %${Math.round(focusedStop.congestion_pct)} · ${focusedStop.geohash}`}
            pinColor={palette.amber}
            zIndex={10}
          />
        ) : null}
        {showParking && !navigating
          ? facilities.map((f) => (
              <Marker
                key={`park-${f.park_id}`}
                coordinate={{ latitude: f.latitude, longitude: f.longitude }}
                title={f.name}
                description={`${f.empty_capacity} / ${f.capacity} boş yer · %${Math.round(f.occupancy_rate)} dolu`}
                anchor={{ x: 0.5, y: 0.5 }}
                tracksViewChanges={parkingTracksViews}
                zIndex={6}
              >
                <View collapsable={false}>
                  <ParkingMarker occupancy={f.occupancy_rate} />
                </View>
              </Marker>
            ))
          : null}
      </MapView>

      {navRoute ? (
        <NavigationOverlay
          route={navRoute}
          routeLabel={selectedOption?.label}
          mapRef={mapRef}
          onExit={exitNavigation}
          onDemoChange={setNavDemo}
          onAlongChange={onNavAlong}
        />
      ) : null}

      <SafeAreaView edges={['top']} style={[styles.topOverlay, navigating && styles.hidden]} pointerEvents="box-none">
        <View style={styles.topRow} pointerEvents="box-none">
          <View style={styles.brandPill}>
            <Text style={styles.brandText} numberOfLines={1}>
              Istanbul <Text style={{ color: colors.primary }}>Traffic AI</Text>
            </Text>
          </View>
          <View style={styles.headerActions}>
            <Pressable
              onPress={() => navigation.navigate('Profile')}
              style={styles.garageButton}
              hitSlop={6}
              accessibilityRole="button"
              accessibilityLabel="Profil ve garaj"
            >
              <Car size={18} color={activeVehicle ? palette.emerald : colors.textSecondary} />
            </Pressable>
            <View style={styles.weatherSlot}>
              <WeatherBadge weather={weather} onPress={() => void refreshWeather()} />
            </View>
          </View>
        </View>
        <View style={styles.searchSlot}>
          <RouteSearchBar
            originText={originText}
            destinationText={destText}
            originHint={originPick ? undefined : gpsHint}
            onPressOriginHint={() => void locateUser()}
            onChangeOrigin={onChangeOrigin}
            onChangeDestination={onChangeDestination}
            onFocusField={setActiveField}
            activeField={activeField}
            suggestions={suggestions}
            searching={searching}
            searchError={searchError}
            onPick={onPick}
          />
        </View>
        <View style={styles.floatingRow} pointerEvents="box-none">
          <Pressable
            onPress={() => setShowParking((v) => !v)}
            style={[styles.parkingFab, showParking && styles.parkingFabActive]}
            hitSlop={6}
            accessibilityRole="switch"
            accessibilityState={{ checked: showParking }}
            accessibilityLabel="İSPARK otoparklarını göster"
          >
            {showParking && parking.loading && facilities.length === 0 ? (
              <ActivityIndicator size="small" color={colors.background} />
            ) : (
              <Text style={[styles.parkingFabText, showParking && styles.parkingFabTextActive]}>P</Text>
            )}
          </Pressable>
        </View>
        <OfflineBanner visible={offline && !routeMode} reason={offlineReason} />
      </SafeAreaView>

      {navigating ? null : showWakeCard ? (
        <CityWakeCard settled={wakeSettled} total={2} onDone={() => setCityAwake(true)} />
      ) : (
        <Animated.View
          entering={FadeInUp.duration(500)}
          style={[
            styles.bottomCard,
            glow(selectedColor, 0.35),
          ]}
        >
          {routeMode ? (
            <RouteSummary
              title={destPick.label}
              horizon={horizon}
              loading={routeLoading}
              error={routeError}
              missingOrigin={!originPoint}
              route={activeRoute}
              options={alternatives}
              selectedId={selectedOption?.id ?? null}
              onSelectRoute={selectRoute}
              averageSpeed={averageSpeed}
              color={selectedColor}
              retryable={routeRetryable}
              onRetry={retryRoute}
              onClear={clearRoute}
              onInspect={() => setStopsVisible(true)}
              onNavigate={startNavigation}
              vehicle={activeVehicle}
              fuelEstimate={fuelEstimate}
              fuelLoading={fuelLoading}
              fuelError={fuelError}
              onOpenProfile={() => navigation.navigate('Profile')}
            />
          ) : (
            <>
              <CorridorSelector compact selectedId={corridor.id} onSelect={selectCorridor} />

              <View style={styles.corridorRow}>
                <View style={styles.corridorTitle}>
                  <Text style={styles.corridorName} numberOfLines={1}>
                    {corridor.name}
                  </Text>
                  <Text style={styles.corridorDirection} numberOfLines={1}>
                    {corridor.direction}
                  </Text>
                </View>
                {nextHour ? (
                  <View style={[styles.statusChip, { backgroundColor: withAlpha(selectedColor, 0.14) }]}>
                    <View style={[styles.statusDot, { backgroundColor: selectedColor }]} />
                    <Text style={[styles.statusText, { color: selectedColor }]} numberOfLines={1}>
                      %{Math.round(nextHour.congestion_index)} · {nextHour.status}
                    </Text>
                  </View>
                ) : null}
              </View>

              <View style={styles.compareRow}>
                <View style={styles.speedBlock}>
                  <Text style={styles.speedLabel}>Şu an</Text>
                  <Text style={[styles.speed, { color: nowColor }]}>
                    {Math.round(currentSpeed)}
                    <Text style={styles.unit}> km/sa</Text>
                  </Text>
                </View>
                <View style={styles.speedDivider} />
                <View style={[styles.speedBlock, styles.speedBlockRight]}>
                  <Text style={styles.speedLabel}>1 saat sonrası</Text>
                  {prediction.loading && !nextHour ? (
                    <ActivityIndicator size="small" color={colors.primary} style={styles.loader} />
                  ) : (
                    <View style={styles.speedLine}>
                      <Text style={[styles.speed, { color: selectedColor }]}>
                        {nextHour ? Math.round(nextHour.predicted_speed) : '—'}
                        <Text style={styles.unit}> km/sa</Text>
                      </Text>
                      {nextChange !== null ? (
                        <View
                          style={[
                            styles.deltaBadge,
                            { backgroundColor: withAlpha(nextChange < 0 ? palette.coral : palette.emerald, 0.14) },
                          ]}
                        >
                          <Text style={[styles.deltaText, { color: nextChange < 0 ? palette.coral : palette.emerald }]}>
                            {formatChange(nextChange)}
                          </Text>
                        </View>
                      ) : null}
                    </View>
                  )}
                </View>
              </View>

              {forecast ? (
                heavy ? (
                  <View style={[styles.alertPill, styles.alertPillHeavy, glow(palette.coral, 0.4)]}>
                    <TriangleAlert size={14} color={palette.coral} />
                    <Text style={styles.alertText} numberOfLines={1}>
                      <Text style={[styles.alertStrong, { color: palette.coral }]}>Yoğun trafik bekleniyor</Text>
                      {` • Tahmini yoğunlaşma: ${horizonHours(heavy.horizon)} saat içinde`}
                    </Text>
                  </View>
                ) : (
                  <View style={[styles.alertPill, styles.alertPillSmooth]}>
                    <CircleCheck size={14} color={palette.emerald} />
                    <Text style={styles.alertText} numberOfLines={1}>
                      <Text style={[styles.alertStrong, { color: palette.emerald }]}>Trafik akıcı seyrediyor</Text>
                      {' • 6 saat içinde yoğunlaşma beklenmiyor'}
                    </Text>
                  </View>
                )
              ) : null}

              <View style={styles.actions}>
                <Pressable
                  style={[styles.button, styles.buttonPrimary]}
                  onPress={() => navigation.navigate('Prediction')}
                  accessibilityRole="button"
                >
                  <Activity size={16} color={colors.background} />
                  <Text style={styles.buttonPrimaryText}>Tahmin Detayı</Text>
                </Pressable>
                <Pressable
                  style={[styles.button, styles.buttonGhost]}
                  onPress={() => navigation.navigate('Explanation')}
                  accessibilityRole="button"
                >
                  <BrainCircuit size={16} color={colors.primary} />
                  <Text style={styles.buttonGhostText}>Neden?</Text>
                </Pressable>
              </View>
            </>
          )}
        </Animated.View>
      )}

      <RouteStopsModal
        visible={stopsVisible}
        route={activeRoute}
        originLabel={originPick?.label ?? 'Mevcut konum'}
        destinationLabel={destPick?.label ?? 'Varış'}
        routeLabel={selectedOption ? `Rota ${selectedIndex + 1} · ${selectedOption.label}` : undefined}
        routeBadge={selectedOption?.badge}
        horizon={horizon}
        loading={routeLoading}
        error={routeError}
        onRetry={routeRetryable ? retryRoute : undefined}
        onChangeHorizon={setHorizon}
        onClose={() => setStopsVisible(false)}
        onFocusStop={focusStop}
      />
    </View>
  );
}

function stopSegmentLevel(stop: RouteStop): string {
  if (stop.congestion_level === 'heavy') return 'red';
  if (stop.congestion_level === 'moderate') return 'orange';
  return 'green';
}

function RouteSummary({
  title,
  horizon,
  loading,
  error,
  missingOrigin,
  route,
  options,
  selectedId,
  onSelectRoute,
  averageSpeed,
  color,
  retryable,
  onRetry,
  onClear,
  onInspect,
  onNavigate,
  vehicle,
  fuelEstimate,
  fuelLoading,
  fuelError,
  onOpenProfile,
}: {
  title: string;
  horizon: RouteHorizon;
  loading: boolean;
  error: string | null;
  retryable: boolean;
  onRetry: () => void;
  missingOrigin: boolean;
  route: RoutePredictResponse | null;
  options: RouteOption[];
  selectedId: string | null;
  onSelectRoute: (id: string) => void;
  averageSpeed: number;
  color: string;
  onClear: () => void;
  onInspect: () => void;
  onNavigate: () => void;
  vehicle: VehicleProfile | null;
  fuelEstimate: FuelEstimateResponse | null;
  fuelLoading: boolean;
  fuelError: string | null;
  onOpenProfile: () => void;
}) {
  const selected = options.find((option) => option.id === selectedId);
  return (
    <>
      <View style={styles.routeHeader}>
        <Text style={styles.routeOverline}>{horizon > 0 ? `Özel rota · +${horizon} sa` : 'Özel rota'}</Text>
        {loading ? <ActivityIndicator size="small" color={colors.primary} /> : null}
        <View style={styles.legend}>
          <LegendDot color={ROUTE_GREEN} label="Akıcı" />
          <LegendDot color={ROUTE_AMBER} label="Orta" />
          <LegendDot color={ROUTE_RED} label="Yoğun" />
        </View>
      </View>
      <Text style={styles.routeTitle} numberOfLines={1}>
        {title}
        {selected ? <Text style={styles.routeVia}>{`  ·  ${selected.label}`}</Text> : null}
      </Text>
      {options.length > 1 ? (
        <ScrollView
          horizontal
          showsHorizontalScrollIndicator={false}
          style={styles.routePillScroll}
          contentContainerStyle={styles.routePills}
          keyboardShouldPersistTaps="handled"
        >
          {options.map((option, index) => {
            const active = option.id === selectedId;
            return (
              <Pressable
                key={option.id}
                onPress={() => onSelectRoute(option.id)}
                style={[styles.routePill, active && styles.routePillActive]}
                accessibilityRole="button"
                accessibilityState={{ selected: active }}
                accessibilityLabel={`Rota ${index + 1}, ${option.label}, ${Math.round(option.duration_minutes)} dakika`}
              >
                <Text style={[styles.routePillText, active && styles.routePillTextActive]} numberOfLines={1}>
                  {`Rota ${index + 1} • ${Math.round(option.duration_minutes)} dk`}
                  {option.is_recommended ? (
                    <Text style={[styles.routePillAi, active && styles.routePillTextActive]}> (AI En Hızlı)</Text>
                  ) : null}
                </Text>
              </Pressable>
            );
          })}
        </ScrollView>
      ) : null}
      <Pressable
        style={styles.vehicleChip}
        onPress={onOpenProfile}
        accessibilityRole="button"
        accessibilityLabel={vehicle ? 'Seçili aracı değiştir' : 'Yakıt ve CO2 için araç ekle'}
      >
        <Car size={14} color={vehicle ? palette.emerald : colors.textSecondary} />
        <Text style={styles.vehicleChipText} numberOfLines={1}>
          {vehicle
            ? `Seçili Araç: ${displayVehicleName(vehicle)} • ${fuelLabel(vehicle.fuel)}`
            : 'Yakıt ve CO₂ için araç ekleyin'}
        </Text>
        <Text style={styles.vehicleChipAction}>{vehicle ? 'Değiştir' : 'Araç ekle'}</Text>
      </Pressable>
      {missingOrigin ? <Text style={styles.routeMessage}>Başlangıç için GPS izni verin veya nereden bir yer seçin.</Text> : null}
      {loading && !route ? <Text style={styles.routeMessage}>Rota ve hız tahmini hesaplanıyor…</Text> : null}
      {error && retryable ? (
        <Pressable
          style={styles.retryBanner}
          onPress={onRetry}
          disabled={loading}
          accessibilityRole="button"
          accessibilityLabel="Bağlantı gecikti, rotayı tekrar dene"
        >
          <RefreshCw size={14} color={palette.amber} />
          <Text style={styles.retryText} numberOfLines={1}>
            {error}
          </Text>
        </Pressable>
      ) : error ? (
        <Text style={[styles.routeMessage, { color: colors.danger }]} numberOfLines={2}>
          {error}
        </Text>
      ) : null}
      {route ? (
        <View style={styles.statRow}>
          <Stat label="Mesafe" value={`${route.total_distance_km.toFixed(1)} km`} />
          <Stat label="Süre" value={`${Math.round(route.predicted_duration_minutes)} dk`} />
          <Stat label="Ort. hız" value={`${Math.round(averageSpeed)} km/sa`} />
          <Stat label="Yoğunluk" value={`%${Math.round(route.overall_congestion)}`} valueColor={color} />
        </View>
      ) : null}
      {vehicle && route ? (
        fuelEstimate ? (
          <View style={styles.statRow}>
            <FuelCard
              label="Tahmini Yakıt"
              value={
                isElectric(vehicle.fuel)
                  ? `${fuelEstimate.energy_kwh.toFixed(2)} kWh`
                  : `${fuelEstimate.fuel_litres.toFixed(2)} L`
              }
              hint={`${fuelEstimate.distance_km.toFixed(1)} km üzerinden`}
            />
            <FuelCard
              label="Karbon Emisyonu"
              value={`${fuelEstimate.co2_kg.toFixed(2)} kg CO₂`}
              hint={`${Math.round(fuelEstimate.co2_g_per_km)} g/km · egzoz`}
              accent={palette.emerald}
            />
            <FuelCard
              label="Ortalama Tüketim"
              value={`${fuelEstimate.consumption_per_100km.toFixed(1)} ${consumptionUnit(vehicle.fuel)}`}
              hint="Dur-kalk dahil"
            />
          </View>
        ) : fuelLoading ? (
          <Text style={styles.routeMessage}>Yakıt ve CO₂ hesaplanıyor…</Text>
        ) : fuelError ? (
          <Text style={[styles.routeMessage, { color: colors.danger }]} numberOfLines={2}>
            {`Yakıt tahmini alınamadı: ${fuelError}`}
          </Text>
        ) : null
      ) : null}
      <View style={styles.routeActions}>
        {route && route.polyline_coords.length >= 2 ? (
          <Pressable
            style={[styles.navigateButton, glow(NAV_CYAN, 0.75)]}
            onPress={onNavigate}
            accessibilityRole="button"
            accessibilityLabel="Sesli adım adım navigasyonu başlat"
          >
            <Navigation size={16} color={NAV_NAVY} fill={NAV_NAVY} />
            <Text style={styles.navigateButtonText} numberOfLines={2}>
              Navigasyonu Başlat
            </Text>
          </Pressable>
        ) : null}
        {route?.stops?.length ? (
          <Pressable style={styles.inspectButton} onPress={onInspect} accessibilityRole="button">
            <ListOrdered size={16} color={colors.background} />
            <Text style={styles.inspectButtonText} numberOfLines={2}>
              Durakları & Model Hesabını İncele
            </Text>
          </Pressable>
        ) : null}
        <Pressable
          style={[styles.clearButton, !route?.stops?.length && styles.clearButtonWide]}
          onPress={onClear}
          accessibilityRole="button"
          accessibilityLabel="Rotayı temizle ve koridor moduna dön"
        >
          <Text style={styles.clearButtonText}>Temizle</Text>
        </Pressable>
      </View>
    </>
  );
}

function Stat({ label, value, valueColor }: { label: string; value: string; valueColor?: string }) {
  return (
    <View style={styles.stat}>
      <Text style={styles.statLabel} numberOfLines={1}>
        {label}
      </Text>
      <Text style={[styles.statValue, valueColor ? { color: valueColor } : null]} numberOfLines={1}>
        {value}
      </Text>
    </View>
  );
}

function FuelCard({ label, value, hint, accent }: { label: string; value: string; hint: string; accent?: string }) {
  return (
    <View style={[styles.fuelCard, accent ? { borderColor: withAlpha(accent, 0.45) } : null]}>
      <Text style={styles.statLabel} numberOfLines={1}>
        {label}
      </Text>
      <Text style={[styles.fuelValue, accent ? { color: accent } : null]} numberOfLines={1}>
        {value}
      </Text>
      <Text style={styles.fuelHint} numberOfLines={1}>
        {hint}
      </Text>
    </View>
  );
}

function LegendDot({ color, label }: { color: string; label: string }) {
  return (
    <View style={styles.legendItem}>
      <View style={[styles.statusDot, { backgroundColor: color }]} />
      <Text style={styles.legendLabel}>{label}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.background },
  topOverlay: { position: 'absolute', top: 0, left: 0, right: 0, paddingHorizontal: spacing.lg },
  hidden: { display: 'none' },
  topRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm,
    marginTop: spacing.sm,
  },
  brandPill: {
    flexShrink: 1,
    minWidth: 0,
    paddingVertical: 6,
    paddingHorizontal: spacing.md,
    borderRadius: radius.pill,
    backgroundColor: withAlpha('#0B111E', 0.85),
    borderWidth: 1,
    borderColor: colors.border,
  },
  brandText: { color: colors.text, fontSize: 15, fontWeight: '800' },
  headerActions: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'flex-end',
    gap: spacing.sm,
    minWidth: 0,
  },
  weatherSlot: { flexShrink: 1, minWidth: 0 },
  garageButton: {
    width: 36,
    height: 36,
    borderRadius: 18,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: withAlpha('#0B111E', 0.85),
    borderWidth: 1,
    borderColor: colors.border,
  },
  vehicleChip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    marginTop: spacing.sm,
    paddingVertical: 5,
    paddingHorizontal: spacing.md,
    borderRadius: radius.pill,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: withAlpha('#0B111E', 0.6),
  },
  vehicleChipText: { flex: 1, minWidth: 0, color: colors.textSecondary, fontSize: 12, fontWeight: '700' },
  vehicleChipAction: { color: colors.primary, fontSize: 12, fontWeight: '800' },
  fuelCard: {
    flex: 1,
    minWidth: 0,
    paddingVertical: 6,
    paddingHorizontal: spacing.sm,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: withAlpha('#0B111E', 0.7),
  },
  fuelValue: { color: colors.text, fontSize: 14, fontWeight: '800', marginTop: 1 },
  fuelHint: { color: colors.textSecondary, fontSize: 10, marginTop: 1 },
  searchSlot: { marginTop: spacing.md },
  floatingRow: { flexDirection: 'row', justifyContent: 'flex-end', marginTop: spacing.sm },
  parkingFab: {
    width: 44,
    height: 44,
    borderRadius: 22,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: withAlpha('#151E32', 0.94),
    borderWidth: 1.5,
    borderColor: colors.border,
    elevation: 6,
    shadowColor: '#000',
    shadowOpacity: 0.35,
    shadowRadius: 6,
    shadowOffset: { width: 0, height: 2 },
  },
  parkingFabActive: { backgroundColor: colors.primary, borderColor: colors.primary },
  parkingFabText: { color: colors.textSecondary, fontSize: 18, fontWeight: '900' },
  parkingFabTextActive: { color: colors.background },
  // The tab scene already ends at the top of the (non-absolute) tab bar.
  bottomCard: {
    ...cardStyle,
    position: 'absolute',
    left: 0,
    right: 0,
    bottom: 0,
    paddingTop: spacing.sm + 2,
    paddingBottom: spacing.sm,
    paddingHorizontal: spacing.md,
    backgroundColor: withAlpha('#151E32', 0.97),
    borderBottomWidth: 0,
    borderTopLeftRadius: 20,
    borderTopRightRadius: 20,
    borderBottomLeftRadius: 0,
    borderBottomRightRadius: 0,
  },
  routeHeader: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm },
  routeOverline: { ...typography.overline, fontSize: 10 },
  routeTitle: { color: colors.text, fontSize: 14, fontWeight: '700', marginTop: 2 },
  routeVia: { color: colors.textSecondary, fontSize: 12, fontWeight: '600' },
  routePillScroll: { marginTop: spacing.sm, flexGrow: 0 },
  routePills: { gap: spacing.xs },
  routePill: {
    paddingVertical: 5,
    paddingHorizontal: spacing.md,
    borderRadius: radius.pill,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: withAlpha('#0B111E', 0.6),
  },
  routePillActive: { backgroundColor: ROUTE_GREEN, borderColor: ROUTE_GREEN },
  routePillText: { color: colors.textSecondary, fontSize: 12, fontWeight: '800' },
  routePillTextActive: { color: colors.background },
  routePillAi: { color: ROUTE_GREEN, fontSize: 11, fontWeight: '700' },
  altPill: {
    paddingVertical: 3,
    paddingHorizontal: 8,
    borderRadius: radius.pill,
    backgroundColor: withAlpha('#1E293B', 0.95),
    borderWidth: 1,
    borderColor: 'rgba(148, 163, 184, 0.6)',
  },
  altPillText: { color: colors.text, fontSize: 12, fontWeight: '800' },
  statRow: { flexDirection: 'row', marginTop: spacing.sm, gap: spacing.xs },
  statLabel: { ...typography.overline, fontSize: 9, letterSpacing: 0.6 },
  routeActions: { flexDirection: 'row', gap: spacing.sm, marginTop: spacing.sm },
  corridorRow: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm, marginTop: spacing.sm },
  corridorTitle: { flex: 1, minWidth: 0 },
  corridorName: { color: colors.text, fontSize: 15, fontWeight: '800' },
  corridorDirection: { color: colors.textSecondary, fontSize: 11, fontWeight: '600', marginTop: 1 },
  compareRow: { flexDirection: 'row', alignItems: 'center', marginTop: spacing.sm },
  speedBlock: { flex: 1 },
  speedBlockRight: { paddingLeft: spacing.md },
  speedDivider: { width: 1, alignSelf: 'stretch', marginVertical: 2, backgroundColor: colors.border },
  speedLabel: { color: colors.textSecondary, fontSize: 11, fontWeight: '600' },
  speedLine: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm },
  speed: { color: colors.text, fontSize: 28, fontWeight: '800', lineHeight: 34 },
  unit: { fontSize: 12, color: colors.textSecondary, fontWeight: '600' },
  loader: { marginTop: spacing.xs, alignSelf: 'flex-start' },
  deltaBadge: { paddingVertical: 2, paddingHorizontal: 6, borderRadius: radius.pill },
  deltaText: { fontSize: 11, fontWeight: '800' },
  alertPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    marginTop: spacing.sm,
    paddingVertical: 6,
    paddingHorizontal: spacing.md,
    borderRadius: radius.pill,
    borderWidth: 1,
  },
  alertPillHeavy: { borderColor: withAlpha(palette.coral, 0.55), backgroundColor: withAlpha(palette.coral, 0.12) },
  alertPillSmooth: { borderColor: withAlpha(palette.emerald, 0.4), backgroundColor: withAlpha(palette.emerald, 0.08) },
  alertText: { flex: 1, color: colors.textSecondary, fontSize: 11, fontWeight: '600' },
  alertStrong: { fontWeight: '800' },
  statusChip: {
    flexDirection: 'row',
    alignItems: 'center',
    flexShrink: 1,
    paddingVertical: 2,
    paddingHorizontal: spacing.sm,
    borderRadius: radius.pill,
  },
  statusDot: { width: 7, height: 7, borderRadius: 4, marginRight: 5 },
  statusText: { flexShrink: 1, fontSize: 11, fontWeight: '700' },
  actions: { flexDirection: 'row', gap: spacing.sm, marginTop: spacing.sm },
  button: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    minHeight: 38,
    borderRadius: radius.md,
  },
  buttonPrimary: { backgroundColor: colors.primary },
  buttonPrimaryText: { color: colors.background, fontWeight: '800', fontSize: 13 },
  buttonGhost: { borderWidth: 1, borderColor: colors.primary, backgroundColor: withAlpha(colors.primary, 0.08) },
  buttonGhostText: { color: colors.primary, fontWeight: '800', fontSize: 13, textAlign: 'center' },
  stat: { flex: 1, minWidth: 0 },
  statValue: { color: colors.text, fontSize: 15, fontWeight: '800', marginTop: 1 },
  legend: { flex: 1, flexDirection: 'row', justifyContent: 'flex-end', gap: spacing.sm },
  legendItem: { flexDirection: 'row', alignItems: 'center' },
  legendLabel: { fontSize: 10, fontWeight: '600', color: colors.textSecondary },
  routeMessage: { ...typography.caption, marginTop: spacing.xs, color: colors.textSecondary },
  retryBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    marginTop: spacing.xs,
    paddingVertical: 6,
    paddingHorizontal: spacing.md,
    borderRadius: radius.pill,
    borderWidth: 1,
    borderColor: withAlpha(palette.amber, 0.5),
    backgroundColor: withAlpha(palette.amber, 0.1),
  },
  retryText: { flexShrink: 1, color: palette.amber, fontSize: 12, fontWeight: '800' },
  inspectButton: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    minHeight: 40,
    paddingVertical: 6,
    paddingHorizontal: spacing.sm,
    borderRadius: radius.md,
    backgroundColor: colors.primary,
  },
  inspectButtonText: { flexShrink: 1, color: colors.background, fontWeight: '800', fontSize: 12, textAlign: 'center' },
  navigateButton: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    minHeight: 40,
    paddingVertical: 6,
    paddingHorizontal: spacing.sm,
    borderRadius: radius.md,
    backgroundColor: NAV_CYAN,
    borderWidth: 1.5,
    borderColor: withAlpha('#FFFFFF', 0.7),
  },
  navigateButtonText: { flexShrink: 1, color: NAV_NAVY, fontWeight: '900', fontSize: 13, textAlign: 'center' },
  stopDot: {
    width: 14,
    height: 14,
    borderRadius: 7,
    borderWidth: 3,
    backgroundColor: palette.night,
  },
  clearButton: {
    minHeight: 40,
    paddingHorizontal: spacing.lg,
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.primary,
    backgroundColor: withAlpha(colors.primary, 0.08),
  },
  clearButtonWide: { flex: 1 },
  clearButtonText: { color: colors.primary, fontWeight: '800', fontSize: 13 },
});
