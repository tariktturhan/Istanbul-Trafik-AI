import { StyleSheet, Text, View } from 'react-native';
import Animated, { ZoomIn } from 'react-native-reanimated';
import Svg, { Circle, G, Line, Polygon, Text as SvgText } from 'react-native-svg';

import { colors, spacing, withAlpha } from '../theme';
import type { RadarMetric, RadarModel } from '../types/api';

export interface RadarSeries {
  key: RadarModel;
  color: string;
  label?: string;
}

export interface RadarChartProps {
  data: RadarMetric[];
  series: RadarSeries[];
  size?: number;
  /** Axis maximum; defaults to a rounded-up maximum of the data. */
  maxValue?: number;
  levels?: number;
  valueSuffix?: string;
}

const LABEL_MARGIN = 46;

function niceMax(values: number[]): number {
  const max = Math.max(...values, 1);
  const magnitude = 10 ** Math.floor(Math.log10(max));
  return Math.ceil((max * 1.1) / magnitude) * magnitude;
}

/** N-axis (typically 5) SVG radar; missing (`null`) values are drawn at the centre and flagged in the label. */
export function RadarChart({ data, series, size = 300, maxValue, levels = 4, valueSuffix = '' }: RadarChartProps) {
  const axes = data.length;
  if (axes < 3) return null;

  const center = size / 2;
  const radius = center - LABEL_MARGIN;
  const values = data.flatMap((d) => series.map((s) => d[s.key] ?? 0));
  const max = maxValue ?? niceMax(values);

  const angle = (i: number) => -Math.PI / 2 + (i * 2 * Math.PI) / axes;
  const point = (value: number, i: number, r = radius) => {
    const scaled = (Math.max(0, Math.min(value, max)) / max) * r;
    return { x: center + scaled * Math.cos(angle(i)), y: center + scaled * Math.sin(angle(i)) };
  };
  const ring = (fraction: number) =>
    data.map((_, i) => point(max * fraction, i)).map((p) => `${p.x},${p.y}`).join(' ');

  return (
    <View style={styles.container}>
      <Animated.View entering={ZoomIn.duration(500)}>
        <Svg width={size} height={size}>
          <G>
            {Array.from({ length: levels }, (_, l) => (
              <Polygon
                key={`ring-${l}`}
                points={ring((l + 1) / levels)}
                fill={l % 2 === 0 ? withAlpha(colors.primary, 0.03) : 'none'}
                stroke={withAlpha(colors.textSecondary, 0.25)}
                strokeWidth={1}
              />
            ))}
            {data.map((_, i) => {
              const edge = point(max, i);
              return (
                <Line
                  key={`axis-${i}`}
                  x1={center}
                  y1={center}
                  x2={edge.x}
                  y2={edge.y}
                  stroke={withAlpha(colors.textSecondary, 0.25)}
                />
              );
            })}
          </G>

          {series.map((s) => {
            const pts = data.map((d, i) => point(d[s.key] ?? 0, i));
            return (
              <G key={s.key}>
                <Polygon
                  points={pts.map((p) => `${p.x},${p.y}`).join(' ')}
                  fill="none"
                  stroke={withAlpha(s.color, 0.25)}
                  strokeWidth={7}
                  strokeLinejoin="round"
                />
                <Polygon
                  points={pts.map((p) => `${p.x},${p.y}`).join(' ')}
                  fill={withAlpha(s.color, 0.16)}
                  stroke={s.color}
                  strokeWidth={2}
                  strokeLinejoin="round"
                />
                {pts.map((p, i) => (
                  <Circle key={`${s.key}-${i}`} cx={p.x} cy={p.y} r={3.5} fill={s.color} />
                ))}
              </G>
            );
          })}

          {data.map((d, i) => {
            const label = point(max, i, radius + 22);
            const cos = Math.cos(angle(i));
            const anchor = cos > 0.3 ? 'start' : cos < -0.3 ? 'end' : 'middle';
            const missing = series.some((s) => d[s.key] === null);
            return (
              <SvgText
                key={`label-${i}`}
                x={label.x}
                y={label.y + 4}
                fill={missing ? colors.textMuted : colors.text}
                fontSize={12}
                fontWeight="700"
                textAnchor={anchor}
              >
                {missing ? `${d.category} *` : d.category}
              </SvgText>
            );
          })}

          <SvgText x={center + 4} y={center - radius - 4} fill={colors.textMuted} fontSize={9}>
            {`${max}${valueSuffix}`}
          </SvgText>
        </Svg>
      </Animated.View>

      <View style={styles.legend}>
        {series.map((s) => (
          <View key={s.key} style={styles.legendItem}>
            <View style={[styles.legendDot, { backgroundColor: s.color, shadowColor: s.color }]} />
            <Text style={styles.legendText}>{s.label ?? s.key}</Text>
          </View>
        ))}
      </View>
      {data.some((d) => series.some((s) => d[s.key] === null)) ? (
        <Text style={styles.note}>* Bu koşulda test verisi bulunmuyor.</Text>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  container: { alignItems: 'center' },
  legend: { flexDirection: 'row', justifyContent: 'center', gap: spacing.lg, marginTop: spacing.sm },
  legendItem: { flexDirection: 'row', alignItems: 'center' },
  legendDot: {
    width: 10,
    height: 10,
    borderRadius: 5,
    marginRight: 6,
    shadowOpacity: 0.8,
    shadowRadius: 6,
    shadowOffset: { width: 0, height: 0 },
  },
  legendText: { color: colors.text, fontSize: 13, fontWeight: '600' },
  note: { marginTop: spacing.sm, color: colors.textMuted, fontSize: 11 },
});
