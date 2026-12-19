/** TypeScript mirrors of the FastAPI Phase-3 Pydantic schemas (`backend/app/schemas`). */

export type Language = 'tr' | 'en';
export type Direction = 'increase' | 'decrease';
export type Trend = 'improving' | 'stable' | 'worsening';
export type RadarCategory = 'Genel' | 'Yoğun Saat' | 'Yağışlı Hava' | 'Hafta Sonu' | 'Sakin Saat';
export type RadarMetricName = 'skill' | 'mae' | 'r2';
export type RadarModel = 'RF' | 'XGBoost' | 'LSTM';

export interface WeatherOverride {
  temperature_2m: number;
  precipitation?: number;
  rain?: number | null;
  weather_code?: number | null;
}

export interface PredictionRequest {
  location_id: string;
  current_speed: number;
  timestamp?: string;
  weather?: WeatherOverride;
  vehicle_count?: number;
  language?: Language;
}

export interface HorizonPrediction {
  horizon: string;
  predicted_speed: number;
  congestion_index: number;
  status: string;
}

export interface PredictionResponse {
  location_id: string;
  timestamp: string;
  current_speed: number;
  reference_speed: number;
  predictions: HorizonPrediction[];
  trend: Trend;
  model_name: string;
  history_coverage: number;
}

export interface XAIFactor {
  factor: string;
  impact: number;
  direction: Direction;
}

export interface XAIExplainResponse {
  location_id: string;
  base_value: number;
  predicted_speed: number;
  top_factors: XAIFactor[];
  summary_text: string;
  model_name: string;
}

export type RadarMetric = { category: RadarCategory } & Record<RadarModel, number | null>;

export interface BenchmarkSummaryResponse {
  mae_scores: Record<string, number>;
  best_model: string;
  radar_metrics: RadarMetric[];
  radar_metric: RadarMetricName;
  split: string;
  variant: string;
  weather_gain_pct: Record<string, number | null>;
  updated_at: string | null;
}

export interface ParkingFacility {
  park_id: number;
  name: string;
  district: string | null;
  latitude: number;
  longitude: number;
  capacity: number;
  empty_capacity: number;
  occupancy_rate: number;
  updated_at: string;
}

export interface ParkingLiveResponse {
  facilities: ParkingFacility[];
  count: number;
  source: 'live' | 'mock' | 'database';
  updated_at: string | null;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_name: string | null;
  model_error: string | null;
  history_locations: number;
  parking_worker_running: boolean;
}

export interface RoutePoint {
  lat: number;
  lon: number;
}

export interface RoutePredictRequest {
  start: RoutePoint;
  end: RoutePoint;
  departure_time?: string;
  horizon_hours?: RouteHorizon;
}

export type RouteHorizon = 0 | 1 | 3 | 6;

export type CongestionLevel = 'green' | 'orange' | 'red';

export interface RouteSegment {
  coordinates: [number, number][];
  speed_kmh: number;
  congestion_level: CongestionLevel;
}

export interface RouteLatLng {
  latitude: number;
  longitude: number;
}

export type StopCongestionLevel = 'smooth' | 'moderate' | 'heavy';

/** Named waypoint with the model metrics of the leg that ends at it (stop 0 = origin). */
export interface RouteStop {
  stop_index: number;
  name: string;
  lat: number;
  lon: number;
  distance_from_start_km: number;
  segment_distance_km: number;
  predicted_speed_kmh: number;
  free_flow_speed_kmh: number;
  congestion_pct: number;
  congestion_level: StopCongestionLevel;
  estimated_arrival_min: number;
  delay_min: number;
  geohash: string;
  prediction_source: string;
}

export type ManeuverType = 'turn' | 'depart' | 'arrive' | 'roundabout' | 'merge' | 'fork' | 'continue';

export type ManeuverModifier =
  | 'left'
  | 'right'
  | 'slight left'
  | 'slight right'
  | 'sharp left'
  | 'sharp right'
  | 'straight'
  | 'uturn';

/** One OSRM turn-by-turn manoeuvre; distance/duration cover the stretch after it. */
export interface NavigationStep {
  index: number;
  /** e.g. "Sağa dönün • Bağdat Caddesi". */
  instruction_tr: string;
  maneuver_type: ManeuverType;
  modifier?: ManeuverModifier | null;
  street_name: string;
  distance_m: number;
  duration_s: number;
  /** [lat, lon]. */
  location: [number, number];
}

export interface RoutePredictResponse {
  total_distance_km: number;
  predicted_duration_minutes: number;
  segments: RouteSegment[];
  overall_congestion: number;
  polyline_coords: RouteLatLng[];
  /** Absent on responses from an older backend. */
  stops?: RouteStop[];
  free_flow_duration_minutes?: number;
  total_delay_minutes?: number;
  routing_mode?: 'osrm' | 'direct';
  model_name?: string;
  horizon_hours?: number;
  departure_time?: string | null;
  /** Every scored OSRM route, fastest first; top-level fields mirror the first one. */
  alternatives?: RouteOption[];
  /** Turn-by-turn manoeuvres of the recommended route. Absent on older backends. */
  steps?: NavigationStep[];
}

/** One OSRM alternative with its own XGBoost v003 travel time. */
export interface RouteOption {
  id: string;
  label: string;
  badge: string;
  is_recommended: boolean;
  distance_km: number;
  duration_minutes: number;
  free_flow_minutes: number;
  delay_minutes: number;
  average_speed_kmh: number;
  /** 0–1, distance-weighted. */
  congestion_ratio: number;
  segments: RouteSegment[];
  stops: RouteStop[];
  polyline: RouteLatLng[];
  steps?: NavigationStep[];
}

export interface PlaceHit {
  name: string;
  label: string;
  lat: number;
  lon: number;
}

export interface PlaceSearchResponse {
  results: PlaceHit[];
}

export type FuelKind = 'benzin' | 'dizel' | 'hibrit' | 'lpg' | 'elektrik';

export interface FuelVehicleRequest {
  fuel_type: FuelKind;
  /** L/100 km, or kWh/100 km for elektrik. */
  consumption_per_100km: number;
}

export interface FuelEstimateRequest {
  vehicle: FuelVehicleRequest;
  segments: Array<{ coordinates: [number, number][]; speed_kmh: number }>;
}

/** `POST /fuel/estimate` — totals for the driven route. */
export interface FuelEstimateResponse {
  distance_km: number;
  fuel_litres: number;
  energy_kwh: number;
  /** Realised L/100 km (kWh/100 km for elektrik) on this trip. */
  consumption_per_100km: number;
  co2_kg: number;
  co2_g_per_km: number;
  /** Null for electric vehicles. */
  co2_factor_kg_per_litre: number | null;
  curve_note: string;
  emission_note: string;
}

/** One official brand/model/trim row from `GET /vehicles/catalog`. */
export interface CatalogVehicleEntry {
  brand: string;
  model: string;
  trim: string;
  fuel_type: FuelKind;
  engine_cc: number | null;
  combined_l_per_100km_min: number;
  combined_l_per_100km_max: number;
  co2_g_per_km_min: number | null;
  co2_g_per_km_max: number | null;
  source: string;
  source_url: string;
}

export interface VehicleCatalogResponse {
  vehicles: CatalogVehicleEntry[];
}
