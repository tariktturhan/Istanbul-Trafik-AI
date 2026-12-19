import { useEffect, useState } from 'react';
import { StyleSheet, Text, View, type LayoutChangeEvent } from 'react-native';
import Animated, { Easing, useAnimatedProps, useSharedValue, withDelay, withTiming } from 'react-native-reanimated';
import Svg, { Defs, LinearGradient, Rect, Stop, Text as SvgText } from 'react-native-svg';

import { colors, modelColors, spacing, withAlpha } from '../theme';

export interface MAEBarChartProps {
  scores: Record<string, number>;
  bestModel?: string;
  order?: string[];
  height?: number;
}

const DEFAULT_ORDER = ['Persistence', 'RF', 'XGBoost', 'LSTM'];

export const MODEL_LABELS: Record<string, string> = {
  Persistence: 'Basit Model',
  RF: 'Random Forest',
  XGBoost: 'XGBoost',
  LSTM: 'LSTM',
};

const LABEL_SPACE = 38;
const AnimatedRect = Animated.createAnimatedComponent(Rect);

/** Vertical rounded MAE bars (lower is better); the validation winner glows. */
export function MAEBarChart({ scores, bestModel, order = DEFAULT_ORDER, height = 190 }: MAEBarChartProps) {
  const [width, setWidth] = useState(0);
  const names = [...order.filter((n) => n in scores), ...Object.keys(scores).filter((n) => !order.includes(n))];
  const max = Math.max(...names.map((n) => scores[n] ?? 0), 0.1);
  const slot = names.length > 0 ? width / names.length : 0;
  const barW = Math.min(slot * 0.56, 46);
  const plotH = height - LABEL_SPACE;

  return (
    <View>
      <View style={{ height }} onLayout={(e: LayoutChangeEvent) => setWidth(e.nativeEvent.layout.width)}>
        {width > 0 ? (
          <Svg width={width} height={height}>
            <Defs>
              {names.map((name) => {
                const color = modelColors[name] ?? colors.primary;
                return (
                  <LinearGradient key={name} id={`mae-${name}`} x1="0" y1="0" x2="0" y2="1">
                    <Stop offset="0" stopColor={color} stopOpacity={name === bestModel ? 1 : 0.9} />
                    <Stop offset="1" stopColor={color} stopOpacity={name === bestModel ? 0.45 : 0.25} />
                  </LinearGradient>
                );
              })}
            </Defs>
            {names.map((name, index) => {
              const value = scores[name] ?? 0;
              const barH = Math.max((value / max) * plotH, 4);
              const x = index * slot + (slot - barW) / 2;
              const best = name === bestModel;
              const color = modelColors[name] ?? colors.primary;
              return (
                <Bar
                  key={name}
                  name={name}
                  x={x}
                  width={barW}
                  barHeight={barH}
                  bottom={height}
                  index={index}
                  best={best}
                  color={color}
                  label={value.toFixed(1)}
                />
              );
            })}
          </Svg>
        ) : null}
      </View>
      <View style={styles.names}>
        {names.map((name) => {
          const best = name === bestModel;
          const color = modelColors[name] ?? colors.primary;
          return (
            <Text key={name} style={[styles.name, best && { color, fontWeight: '800' }]} numberOfLines={2}>
              {MODEL_LABELS[name] ?? name}
            </Text>
          );
        })}
      </View>
      <Text style={styles.caption}>MAE (km/sa) · düşük değer daha iyi</Text>
    </View>
  );
}

interface BarProps {
  name: string;
  x: number;
  width: number;
  barHeight: number;
  bottom: number;
  index: number;
  best: boolean;
  color: string;
  label: string;
}

function Bar({ name, x, width, barHeight, bottom, index, best, color, label }: BarProps) {
  const progress = useSharedValue(0);

  useEffect(() => {
    progress.value = 0;
    progress.value = withDelay(index * 110, withTiming(1, { duration: 800, easing: Easing.out(Easing.cubic) }));
  }, [barHeight, index, progress]);

  const animatedProps = useAnimatedProps(() => {
    const h = barHeight * progress.value;
    return { y: bottom - h, height: h };
  });
  const glowProps = useAnimatedProps(() => {
    const h = barHeight * progress.value + 8;
    return { y: bottom - h, height: h };
  });

  const top = bottom - barHeight;
  return (
    <>
      {best ? (
        <AnimatedRect
          x={x - 4}
          width={width + 8}
          rx={12}
          fill={withAlpha(color, 0.22)}
          animatedProps={glowProps}
        />
      ) : null}
      <AnimatedRect
        x={x}
        width={width}
        rx={8}
        fill={`url(#mae-${name})`}
        stroke={best ? color : 'none'}
        strokeWidth={best ? 1.5 : 0}
        animatedProps={animatedProps}
      />
      <SvgText
        x={x + width / 2}
        y={top - 20}
        fill={best ? color : colors.text}
        fontSize={best ? 17 : 15}
        fontWeight="800"
        textAnchor="middle"
      >
        {label}
      </SvgText>
      <SvgText x={x + width / 2} y={top - 7} fill={colors.textSecondary} fontSize={9} fontWeight="600" textAnchor="middle">
        km/sa
      </SvgText>
    </>
  );
}

const styles = StyleSheet.create({
  names: { flexDirection: 'row', marginTop: 6 },
  name: { flex: 1, color: colors.textSecondary, fontSize: 11, fontWeight: '600', textAlign: 'center' },
  caption: { marginTop: spacing.md, color: colors.textMuted, fontSize: 11, textAlign: 'center' },
});
