import { useEffect } from 'react';
import { StyleSheet, Text, View } from 'react-native';
import Animated, { Easing, useAnimatedProps, useSharedValue, withTiming } from 'react-native-reanimated';
import Svg, { Circle, Defs, LinearGradient, Stop } from 'react-native-svg';

import { colors, congestionColor, withAlpha } from '../theme';

const AnimatedCircle = Animated.createAnimatedComponent(Circle);
/** Gauge spans 270°, opening at the bottom. */
const SWEEP = 0.75;
const START_ROTATION = 135;

export interface CongestionGaugeProps {
  /** Congestion percentage 0–100. */
  value: number;
  status?: string;
  label?: string;
  size?: number;
  strokeWidth?: number;
}

export function CongestionGauge({
  value,
  status,
  label = 'Sıkışıklık Endeksi',
  size = 220,
  strokeWidth = 18,
}: CongestionGaugeProps) {
  const clamped = Math.max(0, Math.min(100, Number.isFinite(value) ? value : 0));
  const center = size / 2;
  const radius = center - strokeWidth - 6;
  const circumference = 2 * Math.PI * radius;
  const arc = circumference * SWEEP;
  const color = congestionColor(clamped);

  const progress = useSharedValue(0);
  useEffect(() => {
    progress.value = withTiming(clamped / 100, { duration: 900, easing: Easing.out(Easing.cubic) });
  }, [clamped, progress]);

  const animatedProps = useAnimatedProps(() => ({
    strokeDashoffset: arc * (1 - progress.value),
  }));

  const arcProps = {
    cx: center,
    cy: center,
    r: radius,
    fill: 'none',
    strokeLinecap: 'round' as const,
    strokeDasharray: `${arc} ${circumference}`,
    rotation: START_ROTATION,
    origin: `${center}, ${center}`,
  };

  return (
    <View
      style={{ width: size, height: size }}
      accessibilityRole="progressbar"
      accessibilityLabel={`${label} yüzde ${Math.round(clamped)}`}
      accessibilityValue={{ min: 0, max: 100, now: Math.round(clamped) }}
    >
      <Svg width={size} height={size}>
        <Defs>
          <LinearGradient id="congestionGaugeGradient" x1="0" y1="1" x2="1" y2="0">
            <Stop offset="0" stopColor={colors.success} />
            <Stop offset="0.55" stopColor={colors.warning} />
            <Stop offset="1" stopColor={colors.danger} />
          </LinearGradient>
        </Defs>
        <Circle {...arcProps} stroke={colors.track} strokeWidth={strokeWidth} />
        <AnimatedCircle
          {...arcProps}
          stroke={withAlpha(color, 0.22)}
          strokeWidth={strokeWidth + 10}
          animatedProps={animatedProps}
        />
        <AnimatedCircle
          {...arcProps}
          stroke="url(#congestionGaugeGradient)"
          strokeWidth={strokeWidth}
          animatedProps={animatedProps}
        />
      </Svg>
      <View style={[StyleSheet.absoluteFill, styles.center]} pointerEvents="none">
        <Text style={[styles.value, { color, textShadowColor: withAlpha(color, 0.6) }]}>
          %{Math.round(clamped)}
        </Text>
        <Text style={styles.label}>{label}</Text>
        {status ? <Text style={[styles.status, { color }]}>{status}</Text> : null}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  center: { alignItems: 'center', justifyContent: 'center' },
  value: {
    fontSize: 46,
    fontWeight: '800',
    textShadowRadius: 14,
    textShadowOffset: { width: 0, height: 0 },
  },
  label: { marginTop: 2, fontSize: 13, color: colors.textSecondary, fontWeight: '600' },
  status: { marginTop: 6, fontSize: 15, fontWeight: '700' },
});
