import {
  Cloud,
  CloudDrizzle,
  CloudFog,
  CloudLightning,
  CloudRain,
  CloudSnow,
  Sun,
  type LucideIcon,
} from 'lucide-react-native';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import type { CurrentWeather, WeatherKind } from '../services/weather';
import { colors, glow, radius, spacing, withAlpha } from '../theme';

const ICONS: Record<WeatherKind, LucideIcon> = {
  clear: Sun,
  cloudy: Cloud,
  fog: CloudFog,
  drizzle: CloudDrizzle,
  rain: CloudRain,
  snow: CloudSnow,
  storm: CloudLightning,
};

export interface WeatherBadgeProps {
  weather: CurrentWeather;
  onPress?: () => void;
}

export function WeatherBadge({ weather, onPress }: WeatherBadgeProps) {
  const Icon = ICONS[weather.kind];
  const tint = weather.isRaining ? colors.primary : weather.kind === 'clear' ? colors.warning : colors.text;
  const live = weather.source === 'live';

  return (
    <Pressable
      onPress={onPress}
      style={[styles.badge, glow(colors.primary, 0.25)]}
      accessibilityRole="button"
      accessibilityLabel={`Hava durumu: ${weather.label}, ${Math.round(weather.temperature)} derece`}
    >
      <Icon size={18} color={tint} />
      <Text style={styles.temp}>{Math.round(weather.temperature)}°C</Text>
      <Text style={styles.label} numberOfLines={1}>
        {weather.label}
      </Text>
      <View style={[styles.dot, { backgroundColor: live ? colors.success : colors.textMuted }]} />
    </Pressable>
  );
}

const styles = StyleSheet.create({
  badge: {
    flexDirection: 'row',
    alignItems: 'center',
    flexShrink: 1,
    maxWidth: '100%',
    paddingVertical: 6,
    paddingHorizontal: spacing.sm,
    borderRadius: radius.pill,
    backgroundColor: withAlpha('#151E32', 0.92),
    borderWidth: 1,
    borderColor: colors.border,
  },
  temp: { marginLeft: 6, color: colors.text, fontSize: 14, fontWeight: '700' },
  label: { marginLeft: 6, flexShrink: 1, color: colors.textSecondary, fontSize: 12, fontWeight: '600' },
  dot: { width: 6, height: 6, borderRadius: 3, marginLeft: 8 },
});
