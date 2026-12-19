/** Dark / neon Istanbul palette shared by every screen and chart. */
export const palette = {
  night: '#0B111E',
  navy: '#151E32',
  navyElevated: '#1C2742',
  cyan: '#00D2FF',
  coral: '#FF3B30',
  emerald: '#00E676',
  slate: '#8E9AA8',
  amber: '#FFB020',
  orange: '#FF7A45',
  violet: '#B388FF',
  white: '#FFFFFF',
} as const;

export const colors = {
  background: palette.night,
  surface: palette.navy,
  surfaceElevated: palette.navyElevated,
  primary: palette.cyan,
  danger: palette.coral,
  success: palette.emerald,
  warning: palette.amber,
  accent: palette.violet,
  text: palette.white,
  textSecondary: palette.slate,
  textMuted: 'rgba(142, 154, 168, 0.6)',
  border: 'rgba(0, 210, 255, 0.16)',
  borderStrong: 'rgba(0, 210, 255, 0.45)',
  track: 'rgba(142, 154, 168, 0.18)',
  overlay: 'rgba(11, 17, 30, 0.88)',
} as const;

/** Stable colour per model across the bar chart, radar chart and legends. */
export const modelColors: Record<string, string> = {
  Persistence: palette.slate,
  RF: '#3B82F6',
  XGBoost: palette.cyan,
  LSTM: palette.violet,
};

/** `#RRGGBB` → `rgba(r, g, b, alpha)`. */
export function withAlpha(hex: string, alpha: number): string {
  const value = hex.replace('#', '');
  const r = parseInt(value.slice(0, 2), 16);
  const g = parseInt(value.slice(2, 4), 16);
  const b = parseInt(value.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/** Colour for a 0–100 congestion percentage (same thresholds as the backend status labels). */
export function congestionColor(percent: number): string {
  if (percent < 25) return palette.emerald;
  if (percent < 50) return palette.amber;
  if (percent < 75) return palette.orange;
  return palette.coral;
}

export function impactColor(direction: 'increase' | 'decrease'): string {
  return direction === 'increase' ? palette.emerald : palette.coral;
}
