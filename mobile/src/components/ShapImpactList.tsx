import {
  Activity,
  CalendarDays,
  Car,
  Clock,
  CloudRain,
  Gauge,
  Thermometer,
  type LucideIcon,
} from 'lucide-react-native';
import { useEffect } from 'react';
import { StyleSheet, Text, View } from 'react-native';
import Animated, { Easing, useAnimatedStyle, useSharedValue, withDelay, withTiming } from 'react-native-reanimated';

import { colors, impactColor, radius, spacing, withAlpha } from '../theme';
import type { XAIFactor } from '../types/api';
import { formatSigned } from '../utils/format';

export interface ShapImpactListProps {
  factors: XAIFactor[];
  unit?: string;
}

const WEEKDAYS = /pazartesi|salı|çarşamba|perşembe|cuma|cumartesi|pazar/;

export function factorIcon(name: string): LucideIcon {
  const n = name.toLocaleLowerCase('tr-TR');
  if (n.includes('yağış') || n.includes('yağmur')) return CloudRain;
  if (n.includes('sıcaklık')) return Thermometer;
  if (n.includes('hız')) return Gauge;
  if (n.includes('saat')) return Clock;
  if (n.includes('gün') || n.includes('hafta') || n.includes('tatil') || WEEKDAYS.test(n)) return CalendarDays;
  if (n.includes('araç')) return Car;
  return Activity;
}

/** "En Etkili Faktörler": icon, label, magnitude bar and signed SHAP value per row. */
export function ShapImpactList({ factors, unit = 'km/sa' }: ShapImpactListProps) {
  if (factors.length === 0) {
    return <Text style={styles.empty}>Belirgin bir etken bulunamadı.</Text>;
  }
  const maxAbs = Math.max(...factors.map((f) => Math.abs(f.impact)), 0.1);

  return (
    <View>
      {factors.map((factor, index) => (
        <ImpactRow key={factor.factor} factor={factor} ratio={Math.abs(factor.impact) / maxAbs} index={index} unit={unit} />
      ))}
      <View style={styles.legend}>
        <Text style={[styles.legendText, { color: colors.danger }]}>● Hızı düşürür</Text>
        <Text style={[styles.legendText, { color: colors.success }]}>● Hızı artırır</Text>
      </View>
    </View>
  );
}

function ImpactRow({ factor, ratio, index, unit }: { factor: XAIFactor; ratio: number; index: number; unit: string }) {
  const progress = useSharedValue(0);
  const color = impactColor(factor.direction);
  const Icon = factorIcon(factor.factor);

  useEffect(() => {
    progress.value = 0;
    progress.value = withDelay(index * 90, withTiming(1, { duration: 700, easing: Easing.out(Easing.cubic) }));
  }, [ratio, index, progress]);

  const barStyle = useAnimatedStyle(() => ({
    width: `${Math.max(progress.value * ratio * 100, 4)}%` as `${number}%`,
  }));

  return (
    <View style={styles.row} accessible accessibilityLabel={`${factor.factor} ${formatSigned(factor.impact)} ${unit}`}>
      <View style={[styles.icon, { backgroundColor: withAlpha(color, 0.12), borderColor: withAlpha(color, 0.35) }]}>
        <Icon size={15} color={color} />
      </View>
      <Text style={styles.label} numberOfLines={1}>
        {factor.factor}
      </Text>
      <View style={styles.track}>
        <Animated.View style={[styles.bar, { backgroundColor: color, shadowColor: color }, barStyle]} />
      </View>
      <Text style={[styles.value, { color }]}>{formatSigned(factor.impact)}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  row: { flexDirection: 'row', alignItems: 'center', paddingVertical: 8 },
  icon: {
    width: 30,
    height: 30,
    borderRadius: radius.sm,
    borderWidth: 1,
    alignItems: 'center',
    justifyContent: 'center',
    marginRight: spacing.sm,
  },
  label: { flex: 1, color: colors.text, fontSize: 13, fontWeight: '600', marginRight: spacing.sm },
  track: {
    width: '34%',
    height: 8,
    borderRadius: radius.pill,
    backgroundColor: withAlpha(colors.textSecondary, 0.12),
    overflow: 'hidden',
  },
  bar: {
    height: '100%',
    borderRadius: radius.pill,
    shadowOpacity: 0.8,
    shadowRadius: 6,
    shadowOffset: { width: 0, height: 0 },
  },
  value: { width: 48, textAlign: 'right', fontSize: 14, fontWeight: '800' },
  legend: { flexDirection: 'row', justifyContent: 'flex-end', gap: spacing.lg, marginTop: spacing.sm },
  legendText: { fontSize: 11, fontWeight: '600' },
  empty: { color: colors.textSecondary, textAlign: 'center', paddingVertical: spacing.lg },
});
