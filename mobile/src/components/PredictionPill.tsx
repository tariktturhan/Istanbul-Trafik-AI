import { StyleSheet, Text, View } from 'react-native';
import Animated, { FadeInUp } from 'react-native-reanimated';

import { colors, congestionColor, radius, spacing, withAlpha } from '../theme';

export interface PredictionPillProps {
  /** e.g. "Şimdi", "+1 Saat". */
  label: string;
  speed: number;
  congestion?: number;
  status?: string;
  highlighted?: boolean;
  index?: number;
  unit?: string;
}

/** Compact forecast card: horizon, speed and congestion-coloured status. */
export function PredictionPill({
  label,
  speed,
  congestion,
  status,
  highlighted = false,
  index = 0,
  unit = 'km/sa',
}: PredictionPillProps) {
  const accent = congestion === undefined ? colors.primary : congestionColor(congestion);

  return (
    <Animated.View
      entering={FadeInUp.delay(index * 80).duration(400)}
      style={[
        styles.card,
        { borderColor: withAlpha(accent, highlighted ? 0.9 : 0.35) },
        highlighted && { backgroundColor: withAlpha(accent, 0.1), shadowColor: accent },
        highlighted && styles.highlighted,
      ]}
      accessible
      accessibilityLabel={`${label}: ${Math.round(speed)} ${unit}${status ? `, ${status}` : ''}`}
    >
      <Text style={styles.label}>{label}</Text>
      <View style={styles.speedRow}>
        <Text style={[styles.speed, { color: highlighted ? accent : colors.text }]}>{Math.round(speed)}</Text>
        <Text style={styles.unit}>{unit}</Text>
      </View>
      {status ? (
        <View style={styles.statusRow}>
          <View style={[styles.dot, { backgroundColor: accent }]} />
          <Text style={[styles.status, { color: accent }]} numberOfLines={1}>
            {status}
          </Text>
        </View>
      ) : null}
    </Animated.View>
  );
}

const styles = StyleSheet.create({
  card: {
    flex: 1,
    minWidth: 76,
    paddingVertical: spacing.md,
    paddingHorizontal: spacing.sm,
    borderRadius: radius.md,
    borderWidth: 1,
    backgroundColor: colors.surface,
    alignItems: 'center',
  },
  highlighted: {
    shadowOpacity: 0.6,
    shadowRadius: 10,
    shadowOffset: { width: 0, height: 0 },
    elevation: 6,
  },
  label: { color: colors.textSecondary, fontSize: 12, fontWeight: '700', letterSpacing: 0.5 },
  speedRow: { flexDirection: 'row', alignItems: 'baseline', marginTop: 4 },
  speed: { fontSize: 26, fontWeight: '800' },
  unit: { marginLeft: 3, color: colors.textSecondary, fontSize: 11, fontWeight: '600' },
  statusRow: { flexDirection: 'row', alignItems: 'center', marginTop: 6 },
  dot: { width: 6, height: 6, borderRadius: 3, marginRight: 4 },
  status: { fontSize: 10, fontWeight: '700' },
});
