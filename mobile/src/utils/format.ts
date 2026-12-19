import type { HorizonPrediction, PredictionResponse, Trend } from '../types/api';

/** Same formula as the backend: (1 − speed / reference) × 100, clamped to 0–100. */
export function congestionPercent(speed: number, reference: number): number {
  if (reference <= 0) return 0;
  return Math.round(Math.min(1, Math.max(0, 1 - speed / reference)) * 1000) / 10;
}

/** "3h" → 3 */
export function horizonHours(horizon: string): number {
  return Number.parseInt(horizon, 10) || 0;
}

/** "3h" → "+3 Saat" */
export function horizonLabel(horizon: string): string {
  return `+${horizonHours(horizon)} Saat`;
}

export function findHorizon(prediction: PredictionResponse | undefined, hours: number): HorizonPrediction | undefined {
  return prediction?.predictions.find((p) => horizonHours(p.horizon) === hours);
}

/** Congestion % from which the UI warns about heavy traffic (backend "Yoğun Trafik" band). */
export const HEAVY_CONGESTION_PCT = 50;

/** Earliest forecast horizon at or above {@link HEAVY_CONGESTION_PCT}. */
export function firstHeavyHorizon(prediction: PredictionResponse | undefined): HorizonPrediction | undefined {
  return [...(prediction?.predictions ?? [])]
    .sort((a, b) => horizonHours(a.horizon) - horizonHours(b.horizon))
    .find((p) => p.congestion_index >= HEAVY_CONGESTION_PCT);
}

/** Rounded % change, e.g. 34 → 24 = −29. */
export function percentChange(from: number, to: number): number {
  if (from <= 0) return 0;
  return Math.round(((to - from) / from) * 100);
}

/** "▼ %29" / "▲ %12" / "= %0" */
export function formatChange(change: number): string {
  if (change === 0) return '= %0';
  return `${change < 0 ? '▼' : '▲'} %${Math.abs(change)}`;
}

/** Wall-clock time `hours` from `base`, e.g. "21:15". */
export function clockAfter(hours: number, base: Date = new Date()): string {
  const date = new Date(base.getTime() + hours * 3_600_000);
  return `${String(date.getHours()).padStart(2, '0')}:${String(date.getMinutes()).padStart(2, '0')}`;
}

export const TREND_LABELS: Record<Trend, string> = {
  improving: 'Açılıyor',
  stable: 'Sabit',
  worsening: 'Kötüleşiyor',
};

export function formatSpeed(speed: number): string {
  return `${Math.round(speed)} km/sa`;
}

export function formatSigned(value: number, digits = 1): string {
  const magnitude = Math.abs(value).toFixed(digits);
  if (Number(magnitude) === 0) return `±${magnitude}`;
  return value > 0 ? `+${magnitude}` : `−${magnitude}`;
}

export function formatTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '—';
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${pad(date.getDate())}.${pad(date.getMonth() + 1)} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}
