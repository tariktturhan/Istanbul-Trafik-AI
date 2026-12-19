/**
 * Geometry and wording for turn-by-turn navigation along a scored route:
 * progress along the polyline, manoeuvre placement, AI-predicted remaining
 * time from the route stops, and spoken Turkish phrasing.
 */
import type { NavigationStep, RoutePredictResponse, RouteSegment, RouteStop } from '../types/api';
import { haversineMeters, type GeoPoint } from './geo';

const EARTH_RADIUS_M = 6_371_000;

/** Within this many meters of a manoeuvre the banner moves on to the next step. */
export const STEP_ADVANCE_METERS = 35;
/** Spoken "… metre sonra" announcement threshold. */
export const APPROACH_ANNOUNCE_METERS = 150;
/** Farther than this from the line, GPS fixes do not move route progress. */
export const OFF_ROUTE_METERS = 100;

export interface Track {
  points: GeoPoint[];
  /** Meters from the first point to each point. */
  cumulative: number[];
  total: number;
}

export interface TrackProjection {
  along: number;
  /** Perpendicular distance from the point to the line, meters. */
  offset: number;
  segment: number;
}

export function buildTrack(points: readonly GeoPoint[]): Track {
  const cumulative = [0];
  for (let index = 1; index < points.length; index += 1) {
    cumulative.push(cumulative[index - 1] + haversineMeters(points[index - 1], points[index]));
  }
  return { points: [...points], cumulative, total: cumulative[cumulative.length - 1] ?? 0 };
}

function toRadians(degrees: number): number {
  return (degrees * Math.PI) / 180;
}

/** Nearest point on segments `[from, to]` of the track (local equirectangular projection). */
export function projectOntoTrack(track: Track, point: GeoPoint, from = 0, to = track.points.length - 1): TrackProjection {
  const { points, cumulative } = track;
  if (points.length < 2) return { along: 0, offset: points.length ? haversineMeters(point, points[0]) : Infinity, segment: 0 };
  const start = Math.max(0, Math.min(from, points.length - 2));
  const end = Math.max(start + 1, Math.min(to, points.length - 1));
  const cosLat = Math.cos(toRadians(point.latitude));
  let best: TrackProjection = { along: 0, offset: Infinity, segment: start };
  for (let index = start; index < end; index += 1) {
    const a = points[index];
    const b = points[index + 1];
    const ax = toRadians(a.longitude) * cosLat * EARTH_RADIUS_M;
    const ay = toRadians(a.latitude) * EARTH_RADIUS_M;
    const dx = toRadians(b.longitude) * cosLat * EARTH_RADIUS_M - ax;
    const dy = toRadians(b.latitude) * EARTH_RADIUS_M - ay;
    const px = toRadians(point.longitude) * cosLat * EARTH_RADIUS_M - ax;
    const py = toRadians(point.latitude) * EARTH_RADIUS_M - ay;
    const lengthSquared = dx * dx + dy * dy;
    const t = lengthSquared === 0 ? 0 : Math.max(0, Math.min(1, (px * dx + py * dy) / lengthSquared));
    const offset = Math.hypot(px - t * dx, py - t * dy);
    if (offset < best.offset) {
      best = { along: cumulative[index] + t * (cumulative[index + 1] - cumulative[index]), offset, segment: index };
    }
  }
  return best;
}

/** Point `along` meters into the track, with the index of the segment it lies on. */
export function pointAlong(track: Track, along: number): GeoPoint & { segment: number } {
  const { points, cumulative, total } = track;
  if (points.length === 0) return { latitude: 0, longitude: 0, segment: 0 };
  if (points.length === 1 || along <= 0) return { ...points[0], segment: 0 };
  if (along >= total) return { ...points[points.length - 1], segment: points.length - 2 };
  let low = 0;
  let high = cumulative.length - 1;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (cumulative[middle] <= along) low = middle;
    else high = middle;
  }
  const span = cumulative[high] - cumulative[low];
  const ratio = span <= 0 ? 0 : (along - cumulative[low]) / span;
  const a = points[low];
  const b = points[high];
  return {
    latitude: a.latitude + (b.latitude - a.latitude) * ratio,
    longitude: a.longitude + (b.longitude - a.longitude) * ratio,
    segment: low,
  };
}

/** Initial compass bearing from `a` to `b`, degrees clockwise from north. */
export function bearingDegrees(a: GeoPoint, b: GeoPoint): number {
  const phi1 = toRadians(a.latitude);
  const phi2 = toRadians(b.latitude);
  const dLon = toRadians(b.longitude - a.longitude);
  const y = Math.sin(dLon) * Math.cos(phi2);
  const x = Math.cos(phi1) * Math.sin(phi2) - Math.sin(phi1) * Math.cos(phi2) * Math.cos(dLon);
  return ((Math.atan2(y, x) * 180) / Math.PI + 360) % 360;
}

/** Driving direction at `along`, looking a little ahead so single kinks do not swing the camera. */
export function headingAlong(track: Track, along: number, lookAhead = 30): number {
  const total = track.total;
  const from = pointAlong(track, Math.min(along, Math.max(total - lookAhead, 0)));
  const to = pointAlong(track, Math.min(along + lookAhead, total));
  if (haversineMeters(from, to) < 1) return 0;
  return bearingDegrees(from, to);
}

/** Shortest turn from `current` toward `target`, eased by `factor` (0–1). */
export function easeHeading(current: number, target: number, factor: number): number {
  const delta = ((target - current + 540) % 360) - 180;
  return (current + delta * factor + 360) % 360;
}

/** Steps for a route, synthesising depart/arrive when the backend sent none. */
export function routeSteps(route: RoutePredictResponse): NavigationStep[] {
  if (route.steps && route.steps.length > 0) return route.steps;
  const line = route.polyline_coords;
  if (line.length < 2) return [];
  const first = line[0];
  const last = line[line.length - 1];
  return [
    {
      index: 0,
      instruction_tr: 'Rotayı takip edin',
      maneuver_type: 'depart',
      street_name: '',
      distance_m: route.total_distance_km * 1000,
      duration_s: route.predicted_duration_minutes * 60,
      location: [first.latitude, first.longitude],
    },
    {
      index: 1,
      instruction_tr: 'Hedefe ulaştınız',
      maneuver_type: 'arrive',
      street_name: '',
      distance_m: 0,
      duration_s: 0,
      location: [last.latitude, last.longitude],
    },
  ];
}

export function stepPoint(step: NavigationStep): GeoPoint {
  return { latitude: step.location[0], longitude: step.location[1] };
}

/**
 * Distance along the track of every manoeuvre. Each search starts at the
 * previous step's segment so a route that doubles back keeps its order.
 */
export function stepDistances(track: Track, steps: readonly NavigationStep[]): number[] {
  let cursor = 0;
  return steps.map((step, index) => {
    if (step.maneuver_type === 'depart' && index === 0) return 0;
    if (step.maneuver_type === 'arrive' && index === steps.length - 1) return track.total;
    const projection = projectOntoTrack(track, stepPoint(step), cursor);
    cursor = projection.segment;
    return projection.along;
  });
}

/** AI speed (km/h) at a distance along the track, from the congestion-coloured segments. */
export function speedProfile(track: Track, segments: readonly RouteSegment[]): (along: number) => number {
  const ends: number[] = [];
  const speeds: number[] = [];
  let distance = 0;
  for (const segment of segments) {
    const coordinates = segment.coordinates.filter((pair) => pair.length >= 2);
    for (let index = 1; index < coordinates.length; index += 1) {
      const [lon0, lat0] = coordinates[index - 1];
      const [lon1, lat1] = coordinates[index];
      distance += haversineMeters({ latitude: lat0, longitude: lon0 }, { latitude: lat1, longitude: lon1 });
    }
    ends.push(distance);
    speeds.push(segment.speed_kmh);
  }
  const scale = distance > 0 ? track.total / distance : 1;
  return (along: number) => {
    if (speeds.length === 0) return 40;
    for (let index = 0; index < ends.length; index += 1) {
      if (along <= ends[index] * scale) return speeds[index];
    }
    return speeds[speeds.length - 1];
  };
}

/**
 * Model minutes still to drive: the stops' cumulative `estimated_arrival_min`
 * interpolated at the current progress (falls back to a distance share).
 */
export function remainingAiMinutes(route: RoutePredictResponse, track: Track, along: number): number {
  const total = route.predicted_duration_minutes;
  const fraction = track.total > 0 ? Math.min(1, Math.max(0, along / track.total)) : 1;
  const stops: RouteStop[] = route.stops ?? [];
  if (stops.length < 2) return Math.max(0, total * (1 - fraction));
  const travelledKm = fraction * stops[stops.length - 1].distance_from_start_km;
  const end = stops[stops.length - 1].estimated_arrival_min;
  for (let index = 1; index < stops.length; index += 1) {
    const previous = stops[index - 1];
    const next = stops[index];
    if (travelledKm <= next.distance_from_start_km) {
      const span = next.distance_from_start_km - previous.distance_from_start_km;
      const ratio = span <= 0 ? 1 : (travelledKm - previous.distance_from_start_km) / span;
      const elapsed = previous.estimated_arrival_min + ratio * (next.estimated_arrival_min - previous.estimated_arrival_min);
      return Math.max(0, end - elapsed);
    }
  }
  return 0;
}

/** Banner distance: "250 m", "1,4 km". */
export function formatManeuverDistance(meters: number): string {
  if (meters < 1000) {
    const rounded = meters < 100 ? Math.max(0, Math.round(meters / 5) * 5) : Math.round(meters / 10) * 10;
    return `${rounded} m`;
  }
  return `${(meters / 1000).toFixed(meters < 10_000 ? 1 : 0).replace('.', ',')} km`;
}

export function formatClock(date: Date): string {
  return `${String(date.getHours()).padStart(2, '0')}:${String(date.getMinutes()).padStart(2, '0')}`;
}

/** Directional glyph for the banner. */
export function maneuverGlyph(step: NavigationStep | undefined): string {
  if (!step) return '↑';
  if (step.maneuver_type === 'arrive') return '🏁';
  if (step.maneuver_type === 'roundabout') return '↻';
  switch (step.modifier) {
    case 'left':
    case 'sharp left':
      return '←';
    case 'right':
    case 'sharp right':
      return '→';
    case 'slight left':
      return '↰';
    case 'slight right':
      return '↱';
    case 'uturn':
      return '↶';
    default:
      return '↑';
  }
}

function spokenDistance(meters: number): string {
  if (meters < 1000) return `${Math.max(10, Math.round(meters / 10) * 10)} metre`;
  return `${(meters / 1000).toFixed(1).replace('.', ',').replace(',0', '')} kilometre`;
}

function spokenInstruction(step: NavigationStep): string {
  const text = step.instruction_tr.replace(/\s*•\s*/g, ', ');
  return text.charAt(0).toLowerCase() + text.slice(1);
}

/** "150 metre sonra sağa dönün, Bağdat Caddesi" (or just the instruction when it is right here). */
export function announcement(step: NavigationStep, meters: number, prefix = ''): string {
  if (step.maneuver_type === 'arrive') {
    return meters < 40 ? 'Hedefe ulaştınız' : `${prefix}${spokenDistance(meters)} sonra hedefe ulaşacaksınız`;
  }
  if (meters < 40) return `${prefix}${spokenInstruction(step)}`.replace(/^./, (c) => c.toUpperCase());
  return `${prefix}${spokenDistance(meters)} sonra ${spokenInstruction(step)}`;
}

/** Spoken when navigation starts: the departure instruction, then the first manoeuvre. */
export function startAnnouncement(steps: readonly NavigationStep[], distances: readonly number[]): string {
  const parts = ['Navigasyon başlatıldı'];
  const first = steps[0];
  if (first && first.maneuver_type === 'depart') parts.push(first.instruction_tr.replace(/\s*•\s*/g, ', '));
  const nextIndex = first?.maneuver_type === 'depart' ? 1 : 0;
  const next = steps[nextIndex];
  if (next) parts.push(announcement(next, Math.max(0, (distances[nextIndex] ?? 0) - (distances[0] ?? 0))));
  return parts.join('. ');
}

/** Short label for the "Sonra:" preview pill. */
export function previewLabel(step: NavigationStep): string {
  if (step.maneuver_type === 'arrive') return 'Varış Noktası';
  return step.street_name || step.instruction_tr.split('•')[0].trim();
}
