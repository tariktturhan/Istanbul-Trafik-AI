import { StyleSheet, View } from 'react-native';
import Animated, { FadeInDown } from 'react-native-reanimated';
import Svg, { Circle, G, Line, Polygon, Polyline, Rect, Text as SvgText } from 'react-native-svg';

import { colors, palette, withAlpha } from '../theme';

export interface IsometricLayersProps {
  modelName: string;
  height?: number;
}

const VIEW_W = 340;
const VIEW_H = 232;
const CX = 205;
const LAYER_W = 196;
const LAYER_H = 78;

interface Layer {
  label: string;
  color: string;
  cy: number;
}

const LAYERS: Layer[] = [
  { label: 'Trafik', color: palette.orange, cy: 48 },
  { label: 'Hava Durumu', color: palette.cyan, cy: 98 },
  { label: 'Takvim', color: palette.emerald, cy: 148 },
];

type Pt = { x: number; y: number };

function corners(cy: number): { t: Pt; r: Pt; b: Pt; l: Pt } {
  return {
    t: { x: CX, y: cy - LAYER_H / 2 },
    r: { x: CX + LAYER_W / 2, y: cy },
    b: { x: CX, y: cy + LAYER_H / 2 },
    l: { x: CX - LAYER_W / 2, y: cy },
  };
}

const lerp = (a: Pt, b: Pt, t: number): Pt => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
const pts = (...list: Pt[]) => list.map((p) => `${p.x},${p.y}`).join(' ');

/** Three stacked isometric grid planes (traffic, weather, calendar) feeding the model chip below. */
export function IsometricLayers({ modelName, height = 220 }: IsometricLayersProps) {
  const last = corners(LAYERS[LAYERS.length - 1].cy);
  const chipW = Math.min(Math.max(modelName.length * 7.4 + 28, 110), 190);

  return (
    <Animated.View entering={FadeInDown.duration(500)} style={[styles.wrap, { height }]}>
      <Svg width="100%" height="100%" viewBox={`0 0 ${VIEW_W} ${VIEW_H}`} preserveAspectRatio="xMidYMid meet">
        <Line
          x1={CX}
          y1={LAYERS[0].cy}
          x2={CX}
          y2={196}
          stroke={withAlpha(colors.primary, 0.5)}
          strokeWidth={1.5}
          strokeDasharray="3 4"
        />

        {[...LAYERS].reverse().map((layer, reversedIndex) => {
          const index = LAYERS.length - 1 - reversedIndex;
          const { t, r, b, l } = corners(layer.cy);
          const grid = [0.25, 0.5, 0.75];
          return (
            <G key={layer.label}>
              <Polygon points={pts(t, r, b, l)} fill={withAlpha(layer.color, 0.1)} />
              {grid.map((g) => {
                const a1 = lerp(l, b, g);
                const a2 = lerp(t, r, g);
                const b1 = lerp(l, t, g);
                const b2 = lerp(b, r, g);
                return (
                  <G key={`grid-${g}`} stroke={withAlpha(layer.color, 0.35)} strokeWidth={0.8}>
                    <Line x1={a1.x} y1={a1.y} x2={a2.x} y2={a2.y} />
                    <Line x1={b1.x} y1={b1.y} x2={b2.x} y2={b2.y} />
                  </G>
                );
              })}
              <Polygon points={pts(t, r, b, l)} fill="none" stroke={withAlpha(layer.color, 0.3)} strokeWidth={6} />
              <Polygon points={pts(t, r, b, l)} fill="none" stroke={layer.color} strokeWidth={1.6} />
              <LayerDecoration index={index} corners={{ t, r, b, l }} />

              <Line x1={104} y1={layer.cy} x2={l.x} y2={l.y} stroke={withAlpha(layer.color, 0.7)} strokeWidth={1.2} />
              <Rect
                x={8}
                y={layer.cy - 13}
                width={96}
                height={26}
                rx={13}
                fill={withAlpha('#0B111E', 0.92)}
                stroke={withAlpha(layer.color, 0.8)}
                strokeWidth={1.2}
              />
              <Circle cx={22} cy={layer.cy} r={4} fill={layer.color} />
              <SvgText x={32} y={layer.cy + 4} fill={colors.text} fontSize={11} fontWeight="700">
                {layer.label}
              </SvgText>
            </G>
          );
        })}

        <Circle cx={last.b.x} cy={last.b.y} r={3} fill={colors.primary} />
        <Rect
          x={CX - chipW / 2}
          y={198}
          width={chipW}
          height={28}
          rx={14}
          fill={withAlpha(colors.primary, 0.18)}
          stroke={colors.primary}
          strokeWidth={1.4}
        />
        <SvgText x={CX} y={216} fill={colors.primary} fontSize={12} fontWeight="800" textAnchor="middle">
          {modelName}
        </SvgText>
      </Svg>
    </Animated.View>
  );
}

function LayerDecoration({ index, corners: c }: { index: number; corners: ReturnType<typeof corners> }) {
  if (index === 0) {
    const road = [lerp(c.l, c.b, 0.15), lerp(lerp(c.l, c.b, 0.5), lerp(c.t, c.r, 0.5), 0.45), lerp(c.t, c.r, 0.85)];
    return (
      <G>
        <Polyline points={pts(...road)} fill="none" stroke={withAlpha(palette.coral, 0.35)} strokeWidth={6} strokeLinecap="round" />
        <Polyline points={pts(...road)} fill="none" stroke={palette.coral} strokeWidth={2.2} strokeLinecap="round" />
        <Circle cx={road[1].x} cy={road[1].y} r={3.5} fill={palette.coral} />
      </G>
    );
  }
  if (index === 1) {
    const drops = [0.3, 0.5, 0.7].map((g, i) => lerp(lerp(c.l, c.t, 0.5), lerp(c.b, c.r, 0.5), g + (i % 2 ? 0.04 : -0.04)));
    return (
      <G>
        {drops.map((d, i) => (
          <G key={`drop-${i}`}>
            <Circle cx={d.x} cy={d.y - 2} r={7} fill={withAlpha(palette.cyan, 0.2)} />
            <Circle cx={d.x} cy={d.y - 2} r={2.6} fill={palette.cyan} />
          </G>
        ))}
      </G>
    );
  }
  const cell = (u: number, v: number) => {
    const p0 = lerp(lerp(c.l, c.t, v), lerp(c.b, c.r, v), u);
    const p1 = lerp(lerp(c.l, c.t, v), lerp(c.b, c.r, v), u + 0.25);
    const p2 = lerp(lerp(c.l, c.t, v + 0.25), lerp(c.b, c.r, v + 0.25), u + 0.25);
    const p3 = lerp(lerp(c.l, c.t, v + 0.25), lerp(c.b, c.r, v + 0.25), u);
    return pts(p0, p1, p2, p3);
  };
  return (
    <G>
      <Polygon points={cell(0.5, 0.25)} fill={withAlpha(palette.emerald, 0.45)} />
      <Polygon points={cell(0.25, 0.5)} fill={withAlpha(palette.emerald, 0.25)} />
    </G>
  );
}

const styles = StyleSheet.create({
  wrap: { width: '100%' },
});
