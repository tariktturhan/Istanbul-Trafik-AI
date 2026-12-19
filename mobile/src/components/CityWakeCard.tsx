import { Radio } from 'lucide-react-native';
import { useEffect, useRef, useState } from 'react';
import { StyleSheet, Text, View } from 'react-native';
import Animated, { FadeInUp, FadeOutDown } from 'react-native-reanimated';

import { colors, glow, radius, spacing, withAlpha } from '../theme';

export interface CityWakeCardProps {
  /** Number of initial data sources that have settled. */
  settled: number;
  total: number;
  onDone: () => void;
}

const TICK_MS = 80;

/** Floating "Şehir uyanıyor..." progress card shown over the map until the first data arrives. */
export function CityWakeCard({ settled, total, onDone }: CityWakeCardProps) {
  const [percent, setPercent] = useState(8);
  const onDoneRef = useRef(onDone);
  onDoneRef.current = onDone;
  const ready = settled >= total;
  const target = ready ? 100 : settled > 0 ? 92 : 78;

  useEffect(() => {
    const timer = setInterval(() => {
      setPercent((p) => {
        if (p >= target) return p;
        const step = Math.max(ready ? 6 : 0.4, (target - p) * (ready ? 0.3 : 0.06));
        return Math.min(target, p + step);
      });
    }, TICK_MS);
    return () => clearInterval(timer);
  }, [target, ready]);

  useEffect(() => {
    if (!ready || percent < 100) return;
    const timer = setTimeout(() => onDoneRef.current(), 450);
    return () => clearTimeout(timer);
  }, [ready, percent]);

  return (
    <Animated.View
      entering={FadeInUp.duration(400)}
      exiting={FadeOutDown.duration(300)}
      style={[styles.card, glow(colors.primary, 0.35)]}
    >
      <View style={styles.header}>
        <View style={styles.icon}>
          <Radio size={16} color={colors.primary} />
        </View>
        <View style={styles.texts}>
          <Text style={styles.title}>Şehir uyanıyor...</Text>
          <Text style={styles.subtitle} numberOfLines={1}>
            Gerçek zamanlı trafik verisi yükleniyor
          </Text>
        </View>
      </View>
      <View style={styles.progressRow}>
        <View style={styles.track}>
          <View style={[styles.fill, { width: `${percent}%` }]} />
        </View>
        <Text style={styles.percent}>%{Math.round(percent)}</Text>
      </View>
    </Animated.View>
  );
}

const styles = StyleSheet.create({
  card: {
    position: 'absolute',
    left: spacing.lg,
    right: spacing.lg,
    bottom: spacing.lg,
    padding: spacing.lg,
    borderRadius: radius.lg,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    backgroundColor: withAlpha('#0B111E', 0.9),
  },
  header: { flexDirection: 'row', alignItems: 'center' },
  icon: {
    width: 32,
    height: 32,
    borderRadius: 16,
    alignItems: 'center',
    justifyContent: 'center',
    marginRight: spacing.md,
    backgroundColor: withAlpha(colors.primary, 0.12),
    borderWidth: 1,
    borderColor: withAlpha(colors.primary, 0.35),
  },
  texts: { flex: 1 },
  title: { color: colors.text, fontSize: 16, fontWeight: '800' },
  subtitle: { color: colors.textSecondary, fontSize: 12, marginTop: 2 },
  progressRow: { flexDirection: 'row', alignItems: 'center', marginTop: spacing.md },
  track: { flex: 1, height: 5, borderRadius: radius.pill, backgroundColor: '#1E293B', overflow: 'hidden' },
  fill: {
    height: '100%',
    borderRadius: radius.pill,
    backgroundColor: colors.primary,
    shadowColor: colors.primary,
    shadowOpacity: 0.9,
    shadowRadius: 6,
    shadowOffset: { width: 0, height: 0 },
  },
  percent: { width: 46, marginLeft: spacing.sm, color: colors.primary, fontSize: 13, fontWeight: '800', textAlign: 'right' },
});
