/**
 * On-device vehicle profiles ("Garajım"). Nothing leaves the phone: profiles are
 * stored in AsyncStorage and only the selected vehicle's fuel type and rated
 * consumption are sent to `/fuel/estimate` when a route is shown.
 */
import AsyncStorage from '@react-native-async-storage/async-storage';

import type { CatalogVehicleEntry, FuelKind } from '../types/api';

export type CategoryId = 'ekonomik' | 'aile' | 'sportif' | 'suv' | 'elektrik';

export interface VehicleCategory {
  id: CategoryId;
  label: string;
  /** Electric categories are only offered with the elektrik fuel type. */
  electric: boolean;
}

export const VEHICLE_CATEGORIES: VehicleCategory[] = [
  { id: 'ekonomik', label: 'Ekonomik Şehirli', electric: false },
  { id: 'aile', label: 'Aile & Konfor', electric: false },
  { id: 'sportif', label: 'Sportif', electric: false },
  { id: 'suv', label: 'SUV & Arazi', electric: false },
  { id: 'elektrik', label: 'Tam Elektrikli', electric: true },
];

export const FUEL_OPTIONS: Array<{ id: FuelKind; label: string }> = [
  { id: 'benzin', label: 'Benzin' },
  { id: 'dizel', label: 'Dizel' },
  { id: 'hibrit', label: 'Hibrit' },
  { id: 'lpg', label: 'LPG' },
  { id: 'elektrik', label: 'Elektrik' },
];

export type ConsumptionClass = 'low' | 'mid' | 'high';

/**
 * Starting points per consumption class. Fuel values follow the design mockup.
 * Electric values (kWh/100 km) are rough defaults, not measured data.
 */
export const CONSUMPTION_PRESETS: Record<FuelKind, Record<ConsumptionClass, number>> = {
  benzin: { low: 5.2, mid: 6.8, high: 9.1 },
  dizel: { low: 4.6, mid: 6.0, high: 8.2 },
  hibrit: { low: 4.2, mid: 5.4, high: 7.2 },
  lpg: { low: 6.0, mid: 7.8, high: 10.4 },
  elektrik: { low: 14, mid: 17, high: 21 },
};

/** Slider bounds per fuel type (L/100 km, or kWh/100 km for elektrik). */
export const CONSUMPTION_RANGE: Record<FuelKind, { min: number; max: number }> = {
  benzin: { min: 3, max: 15 },
  dizel: { min: 3, max: 15 },
  hibrit: { min: 3, max: 15 },
  lpg: { min: 3, max: 15 },
  elektrik: { min: 8, max: 30 },
};

/**
 * Tailpipe CO2 per litre. Mirrors `backend/app/services/fuel.py` (`CO2_KG_PER_LITRE`);
 * keep both in sync. Used only for the instant identity-card preview.
 */
export const CO2_KG_PER_LITRE: Partial<Record<FuelKind, number>> = {
  benzin: 2.31,
  hibrit: 2.31,
  dizel: 2.68,
  lpg: 1.51,
};

/** Official catalog trim this profile was filled from. Cleared when consumption is edited by hand. */
export interface CatalogLink {
  catalogId: string;
  brand: string;
  model: string;
  trim: string;
  /** Midpoint of the official tailpipe CO2 range, g/km; null when the catalog row has none. */
  officialCo2: number | null;
}

export interface VehicleProfile {
  id: string;
  name: string;
  category: CategoryId;
  fuel: FuelKind;
  consumption: number;
  createdAt: number;
  /** Absent on profiles saved before the catalog existed. */
  catalog?: CatalogLink | null;
}

export interface ProfileStore {
  profiles: VehicleProfile[];
  activeId: string | null;
}

const STORAGE_KEY = 'vehicleProfiles.v1';
export const MAX_PROFILES = 5;

export const EMPTY_STORE: ProfileStore = { profiles: [], activeId: null };

export function consumptionClassOf(fuel: FuelKind, consumption: number): ConsumptionClass {
  const preset = CONSUMPTION_PRESETS[fuel];
  const distances = (['low', 'mid', 'high'] as const).map((key) => ({
    key,
    gap: Math.abs(preset[key] - consumption),
  }));
  distances.sort((a, b) => a.gap - b.gap);
  return distances[0].key;
}

export function isElectric(fuel: FuelKind): boolean {
  return fuel === 'elektrik';
}

/** Rated tailpipe CO2 in g/km, e.g. 6.4 L/100 km petrol → 148 g/km. */
export function ratedCo2GramsPerKm(fuel: FuelKind, consumption: number): number | null {
  const factor = CO2_KG_PER_LITRE[fuel];
  if (factor === undefined) return null;
  return Math.round(consumption * factor * 10);
}

export function consumptionUnit(fuel: FuelKind): string {
  return isElectric(fuel) ? 'kWh/100km' : 'L/100km';
}

export function displayVehicleName(profile: VehicleProfile): string {
  return profile.name.trim() || CATEGORY_LABEL[profile.category];
}

const CATEGORY_LABEL: Record<CategoryId, string> = Object.fromEntries(
  VEHICLE_CATEGORIES.map((c) => [c.id, c.label]),
) as Record<CategoryId, string>;

export function fuelLabel(fuel: FuelKind): string {
  return FUEL_OPTIONS.find((option) => option.id === fuel)?.label ?? fuel;
}

export async function loadProfileStore(): Promise<ProfileStore> {
  try {
    const raw = await AsyncStorage.getItem(STORAGE_KEY);
    if (!raw) return EMPTY_STORE;
    const parsed = JSON.parse(raw) as Partial<ProfileStore>;
    const profiles = Array.isArray(parsed.profiles) ? parsed.profiles.filter(isValidProfile) : [];
    const activeId = profiles.some((p) => p.id === parsed.activeId) ? (parsed.activeId ?? null) : (profiles[0]?.id ?? null);
    return { profiles, activeId };
  } catch {
    return EMPTY_STORE;
  }
}

export async function saveProfileStore(store: ProfileStore): Promise<void> {
  await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(store));
}

function isValidProfile(value: unknown): value is VehicleProfile {
  if (!value || typeof value !== 'object') return false;
  const p = value as Partial<VehicleProfile>;
  return (
    typeof p.id === 'string' &&
    typeof p.name === 'string' &&
    typeof p.category === 'string' &&
    typeof p.fuel === 'string' &&
    typeof p.consumption === 'number' &&
    Number.isFinite(p.consumption) &&
    p.consumption > 0
  );
}

export function newProfileId(): string {
  return `veh-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
}

export function catalogIdOf(entry: CatalogVehicleEntry): string {
  return `${entry.brand}|${entry.model}|${entry.trim}`;
}

/** Midpoint of a catalog range, rounded to 0.1 L/100 km. */
export function catalogConsumption(entry: CatalogVehicleEntry): number {
  return round1((entry.combined_l_per_100km_min + entry.combined_l_per_100km_max) / 2);
}

export function linkFromCatalog(entry: CatalogVehicleEntry): CatalogLink {
  const { co2_g_per_km_min: lo, co2_g_per_km_max: hi } = entry;
  const officialCo2 = lo === null || hi === null ? null : Math.round((lo + hi) / 2);
  return { catalogId: catalogIdOf(entry), brand: entry.brand, model: entry.model, trim: entry.trim, officialCo2 };
}

function round1(value: number): number {
  return Math.round(value * 10) / 10;
}
