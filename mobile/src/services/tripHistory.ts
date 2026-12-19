/**
 * Searched-route history, kept on the device. A record is written when a route
 * has been calculated for the user; it does not track where the car actually went.
 */
import AsyncStorage from '@react-native-async-storage/async-storage';

const STORAGE_KEY = 'tripHistory.v1';
export const MAX_TRIPS = 50;

export interface TripRecord {
  id: string;
  originLabel: string;
  destinationLabel: string;
  originLat: number;
  originLon: number;
  destLat: number;
  destLon: number;
  distanceKm: number;
  durationMinutes: number;
  /** Vehicle used for the estimate; null when no vehicle was selected. */
  vehicleId: string | null;
  vehicleName: string | null;
  fuelLitres: number | null;
  energyKwh: number | null;
  co2Kg: number | null;
  searchedAt: number;
}

export async function loadTrips(): Promise<TripRecord[]> {
  try {
    const raw = await AsyncStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as TripRecord[]).slice(0, MAX_TRIPS) : [];
  } catch {
    return [];
  }
}

export async function saveTrips(trips: TripRecord[]): Promise<void> {
  await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(trips.slice(0, MAX_TRIPS)));
}

const COORD_EPSILON = 1e-4;

/** Puts a search at the front. The same route for the same vehicle replaces its older entry. */
export function mergeTrip(current: TripRecord[], trip: TripRecord): TripRecord[] {
  const sameRoute = (t: TripRecord) =>
    t.vehicleId === trip.vehicleId &&
    Math.abs(t.originLat - trip.originLat) < COORD_EPSILON &&
    Math.abs(t.originLon - trip.originLon) < COORD_EPSILON &&
    Math.abs(t.destLat - trip.destLat) < COORD_EPSILON &&
    Math.abs(t.destLon - trip.destLon) < COORD_EPSILON;
  return [trip, ...current.filter((t) => !sameRoute(t))].slice(0, MAX_TRIPS);
}

export function withoutTrip(current: TripRecord[], id: string): TripRecord[] {
  return current.filter((t) => t.id !== id);
}

export function newTripId(): string {
  return `trip-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
}
