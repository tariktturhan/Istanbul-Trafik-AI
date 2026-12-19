import { useEffect } from 'react';
import { StyleSheet, Text, View } from 'react-native';
import Animated, { Easing, useAnimatedStyle, useSharedValue, withDelay, withTiming } from 'react-native-reanimated';

import { colors, impactColor, radius, spacing, withAlpha } from '../theme';
import type { XAIFactor } from '../types/api';
import { formatSigned as formatImpact } from '../utils/format';

export interface XAIBarChartProps {
  factors: XAIFactor[];
  unit?: string;
}

/** Diverging horizontal bars: speed-reducing factors grow left (coral), speed-increasing grow right (emerald). */
export function XAIBarChart({ factors, unit = 'km/sa' }: XAIBarChartProps) {
  if (factors.length === 0) {
    return <Text style={styles.empty}>Belirgin bir etken bulunamadı.</Text>;
  }
  const maxAbs = Math.max(...factors.map((f) => Math.abs(f.impact)), 0.1);

  return (
    <View>
      {factors.map((factor, index) => (
        <ImpactRow
          key={factor.factor}
          factor={factor}
          ratio={Math.abs(factor.impact) / maxAbs}
          index={index}
          unit={unit}
        />
      ))}
      <View style={styles.axisLegend}>
        <Text style={[styles.axisText, { color: colors.danger }]}>◀ Hızı düşürür</Text>
        <Text style={[styles.axisText, { color: colors.success }]}>Hızı artırır ▶</Text>
      </View>
    </View>
  );
}

interface ImpactRowProps {
  factor: XAIFactor;
  ratio: number;
  index: number;
  unit: string;
}

function ImpactRow({ factor, ratio, index, unit }: ImpactRowProps) {
  const progress = useSharedValue(0);
  const color = impactColor(factor.direction);
  const decreases = factor.direction === 'decrease';

  useEffect(() => {
    progress.value = 0;
    progress.value = withDelay(index * 90, withTiming(1, { duration: 700, easing: Easing.out(Easing.cubic) }));
  }, [ratio, index, progress]);

  const barStyle = useAnimatedStyle(() => ({
    width: `${Math.max(progress.value * ratio * 100, 2)}%` as `${number}%`,
  }));

  const bar = (
    <Animated.View
      style={[
        styles.bar,
        decreases ? styles.barLeft : styles.barRight,
        { backgroundColor: color, shadowColor: color },
        barStyle,
      ]}
    />
  );

  return (
    <View style={styles.row} accessible accessibilityLabel={`${factor.factor} ${formatImpact(factor.impact)} ${unit}`}>
      <View style={styles.header}>
        <Text style={styles.label} numberOfLines={1}>
          {factor.factor}
        </Text>
        <Text style={[styles.value, { color }]}>
          {formatImpact(factor.impact)} <Text style={styles.unit}>{unit}</Text>
        </Text>
      </View>
      <View style={styles.track}>
        <View style={[styles.half, styles.halfLeft]}>{decreases ? bar : null}</View>
        <View style={styles.axis} />
        <View style={[styles.half, styles.halfRight]}>{decreases ? null : bar}</View>
      </View>
    </View>
  );
}

const BAR_HEIGHT = 14;

const styles = StyleSheet.create({
  row: { marginBottom: spacing.lg },
  header: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 6 },
  label: { flex: 1, color: colors.text, fontSize: 14, fontWeight: '600', marginRight: spacing.sm },
  value: { fontSize: 15, fontWeight: '800' },
  unit: { fontSize: 11, fontWeight: '500', color: colors.textSecondary },
  track: {
    flexDirection: 'row',
    alignItems: 'center',
    height: BAR_HEIGHT + 6,
    borderRadius: radius.pill,
    backgroundColor: withAlpha(colors.textSecondary, 0.08),
  },
  half: { flex: 1, height: BAR_HEIGHT, flexDirection: 'row' },
  halfLeft: { justifyContent: 'flex-end' },
  halfRight: { justifyContent: 'flex-start' },
  axis: { width: 2, height: BAR_HEIGHT + 10, backgroundColor: colors.textSecondary, opacity: 0.5 },
  bar: {
    height: BAR_HEIGHT,
    shadowOpacity: 0.7,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 0 },
  },
  barLeft: { borderTopLeftRadius: radius.pill, borderBottomLeftRadius: radius.pill },
  barRight: { borderTopRightRadius: radius.pill, borderBottomRightRadius: radius.pill },
  axisLegend: { flexDirection: 'row', justifyContent: 'space-between', marginTop: spacing.xs },
  axisText: { fontSize: 11, fontWeight: '600' },
  empty: { color: colors.textSecondary, textAlign: 'center', paddingVertical: spacing.lg },
});
