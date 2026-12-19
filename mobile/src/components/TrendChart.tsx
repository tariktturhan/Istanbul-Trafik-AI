import { Fragment, useState, type ReactElement } from 'react';
import { StyleSheet, View, type LayoutChangeEvent } from 'react-native';
import Svg, { Circle, Defs, Line, LinearGradient, Path, Stop, Text as SvgText } from 'react-native-svg';

import { colors, congestionColor, withAlpha } from '../theme';

export interface TrendPoint {
  /** Hours from now (0 = current). */
  hour: number;
  speed: number;
  congestion?: number;
}

export interface TrendChartProps {
  points: TrendPoint[];
  height?: number;
  color?: string;
  /** Hour whose node is drawn enlarged. */
  selectedHour?: number;
}

const PAD = { top: 26, right: 18, bottom: 26, left: 34 };

/** Smooth area chart of speed over the next hours; dots and the line gradient are coloured by congestion. */
export function TrendChart({ points, height = 190, color = colors.primary, selectedHour }: TrendChartProps) {
  const [width, setWidth] = useState(0);
  const onLayout = (e: LayoutChangeEvent) => setWidth(e.nativeEvent.layout.width);

  const sorted = [...points].sort((a, b) => a.hour - b.hour);
  const ready = width > 0 && sorted.length >= 2;

  let content: ReactElement | null = null;
  if (ready) {
    const maxHour = Math.max(...sorted.map((p) => p.hour), 1);
    const speeds = sorted.map((p) => p.speed);
    const min = Math.max(0, Math.floor((Math.min(...speeds) - 5) / 10) * 10);
    const max = Math.ceil((Math.max(...speeds) + 5) / 10) * 10;
    const plotW = width - PAD.left - PAD.right;
    const plotH = height - PAD.top - PAD.bottom;
    const x = (hour: number) => PAD.left + (hour / maxHour) * plotW;
    const y = (speed: number) => PAD.top + (1 - (speed - min) / Math.max(max - min, 1)) * plotH;

    const coords = sorted.map((p) => ({ ...p, cx: x(p.hour), cy: y(p.speed) }));
    let line = `M ${coords[0].cx} ${coords[0].cy}`;
    for (let i = 1; i < coords.length; i += 1) {
      const prev = coords[i - 1];
      const curr = coords[i];
      const mid = (prev.cx + curr.cx) / 2;
      line += ` C ${mid} ${prev.cy}, ${mid} ${curr.cy}, ${curr.cx} ${curr.cy}`;
    }
    const bottom = PAD.top + plotH;
    const area = `${line} L ${coords[coords.length - 1].cx} ${bottom} L ${coords[0].cx} ${bottom} Z`;
    const yTicks = [min, (min + max) / 2, max];
    const hours = Array.from({ length: maxHour + 1 }, (_, h) => h);
    const span = Math.max(coords[coords.length - 1].cx - coords[0].cx, 1);
    const dotColor = (p: TrendPoint) => (p.congestion === undefined ? color : congestionColor(p.congestion));

    content = (
      <Svg width={width} height={height}>
        <Defs>
          <LinearGradient id="trendArea" x1="0" y1="0" x2="0" y2="1">
            <Stop offset="0" stopColor={color} stopOpacity={0.35} />
            <Stop offset="1" stopColor={color} stopOpacity={0} />
          </LinearGradient>
          <LinearGradient id="trendStroke" x1="0" y1="0" x2="1" y2="0">
            {coords.map((p) => (
              <Stop key={`stop-${p.hour}`} offset={(p.cx - coords[0].cx) / span} stopColor={dotColor(p)} />
            ))}
          </LinearGradient>
        </Defs>

        {yTicks.map((tick) => (
          <SvgText key={`y-${tick}`} x={PAD.left - 8} y={y(tick) + 4} fill={colors.textMuted} fontSize={10} textAnchor="end">
            {Math.round(tick)}
          </SvgText>
        ))}
        {hours.map((h) => (
          <Line
            key={`grid-${h}`}
            x1={x(h)}
            x2={x(h)}
            y1={PAD.top}
            y2={bottom}
            stroke={withAlpha(colors.textSecondary, h === 0 ? 0.35 : 0.12)}
            strokeDasharray={h === 0 ? undefined : '3 4'}
          />
        ))}
        {hours.map((h) => (
          <SvgText
            key={`x-${h}`}
            x={x(h)}
            y={height - 6}
            fill={sorted.some((p) => p.hour === h) ? colors.textSecondary : colors.textMuted}
            fontSize={10}
            fontWeight="600"
            textAnchor="middle"
          >
            {h === 0 ? 'Şimdi' : `+${h}s`}
          </SvgText>
        ))}

        <Path d={area} fill="url(#trendArea)" />
        <Path d={line} fill="none" stroke="url(#trendStroke)" strokeOpacity={0.3} strokeWidth={9} strokeLinecap="round" />
        <Path d={line} fill="none" stroke="url(#trendStroke)" strokeWidth={3} strokeLinecap="round" />

        {coords.map((p) => {
          const dot = dotColor(p);
          const selected = p.hour === selectedHour;
          return (
            <Fragment key={`dot-${p.hour}`}>
              <Circle cx={p.cx} cy={p.cy} r={selected ? 13 : 10} fill={withAlpha(dot, selected ? 0.3 : 0.18)} />
              <Circle cx={p.cx} cy={p.cy} r={selected ? 6.5 : 5} fill={colors.background} stroke={dot} strokeWidth={3} />
            </Fragment>
          );
        })}
        {coords.map((p) => (
          <SvgText
            key={`label-${p.hour}`}
            x={p.cx}
            y={p.cy - 12}
            fill={colors.text}
            fontSize={11}
            fontWeight="700"
            textAnchor="middle"
          >
            {Math.round(p.speed)}
          </SvgText>
        ))}
      </Svg>
    );
  }

  return (
    <View style={[styles.container, { height }]} onLayout={onLayout}>
      {content}
    </View>
  );
}

const styles = StyleSheet.create({
  container: { width: '100%' },
});
