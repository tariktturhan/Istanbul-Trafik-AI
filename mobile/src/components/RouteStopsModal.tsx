import { ArrowLeft, ArrowRight, ChevronDown, ChevronUp, Cpu, Crosshair, Grid3x3, RefreshCw, X } from 'lucide-react-native';
import { useState } from 'react';
import { ActivityIndicator, Modal, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { colors, palette, radius, spacing, typography, withAlpha } from '../theme';
import type { RouteHorizon, RoutePredictResponse, RouteStop, StopCongestionLevel } from '../types/api';

const HORIZONS: { value: RouteHorizon; label: string }[] = [
  { value: 0, label: 'Şimdi' },
  { value: 1, label: '+1 Saat' },
  { value: 3, label: '+3 Saat' },
  { value: 6, label: '+6 Saat' },
];

const SHEET_BACKGROUND = '#0B1220';
const CARD_BACKGROUND = '#131C31';

const LEVEL_COLORS: Record<StopCongestionLevel, string> = {
  smooth: palette.cyan,
  moderate: palette.orange,
  heavy: palette.coral,
};

const LEVEL_LABELS: Record<StopCongestionLevel, string> = {
  smooth: 'Akıcı',
  moderate: 'Orta',
  heavy: 'Yoğun',
};

interface Props {
  visible: boolean;
  route: RoutePredictResponse | null;
  originLabel: string;
  destinationLabel: string;
  /** Selected alternative, e.g. 'Rota 2 · Sahil Yolu Üzerinden'. */
  routeLabel?: string;
  routeBadge?: string;
  horizon: RouteHorizon;
  loading: boolean;
  error: string | null;
  /** Present when `error` is a connection hiccup worth retrying. */
  onRetry?: () => void;
  onChangeHorizon: (horizon: RouteHorizon) => void;
  onClose: () => void;
  onFocusStop: (stop: RouteStop) => void;
}

function minutes(value: number): string {
  return value < 10 ? value.toFixed(1) : String(Math.round(value));
}

function sourceExplanation(source: string): string {
  if (source.includes('Canlı Hücre')) {
    return 'Bu bacağın geçtiği geohash hücresi XGBoost v003 envanterinde. Hız, hücrenin geçmiş saatlik serisinden modelin +1 saat tahmini.';
  }
  if (source.includes('Komşu Hücre')) {
    return 'Rota bu hücrenin içinden geçmiyor; en yakın eğitimli hücreye (≤ 2,2 km) eşlendi ve onun XGBoost v003 +1 saat tahmini kullanıldı.';
  }
  if (source.includes('Tarihsel')) {
    return 'Model bu hücre için tahmin üretmedi; aynı gün ve saat için tarihsel ortalama hız kullanıldı.';
  }
  return 'Hücre için model ya da geçmiş veri yok; kalkış saatine göre şehir geneli varsayılan hız kullanıldı.';
}

export function RouteStopsModal({
  visible,
  route,
  originLabel,
  destinationLabel,
  routeLabel,
  routeBadge,
  horizon,
  loading,
  error,
  onRetry,
  onChangeHorizon,
  onClose,
  onFocusStop,
}: Props) {
  const insets = useSafeAreaInsets();
  const [selected, setSelected] = useState<number | null>(null);
  const stops = route?.stops ?? [];

  const freeFlow = route ? route.free_flow_duration_minutes ?? route.predicted_duration_minutes : 0;
  const delay = route ? route.total_delay_minutes ?? Math.max(route.predicted_duration_minutes - freeFlow, 0) : 0;
  const scoredAt = route?.departure_time ? new Date(route.departure_time) : null;
  const scoredLabel =
    scoredAt && !Number.isNaN(scoredAt.getTime())
      ? scoredAt.toLocaleTimeString('tr-TR', { hour: '2-digit', minute: '2-digit' })
      : null;

  return (
    <Modal visible={visible} animationType="slide" onRequestClose={onClose} statusBarTranslucent>
      <View style={[styles.root, { paddingBottom: insets.bottom }]}>
        <View style={[styles.header, { paddingTop: Math.max(insets.top, 16) + 8 }]}>
          <View style={styles.headerNav}>
            <Pressable
              onPress={onClose}
              style={styles.backPill}
              hitSlop={8}
              accessibilityRole="button"
              accessibilityLabel="Haritaya dön"
            >
              <ArrowLeft size={18} color={colors.primary} />
              <Text style={styles.backPillText}>Haritaya Dön</Text>
            </Pressable>
            <Pressable
              onPress={onClose}
              style={styles.closeButton}
              hitSlop={8}
              accessibilityRole="button"
              accessibilityLabel="Kapat"
            >
              <X size={20} color={colors.text} />
            </Pressable>
          </View>
          <Text style={styles.headerTitle}>Duraklar & Model Hesabı</Text>

          <View style={styles.horizonBar} accessibilityRole="tablist">
            {HORIZONS.map((option) => {
              const active = option.value === horizon;
              return (
                <Pressable
                  key={option.value}
                  onPress={() => onChangeHorizon(option.value)}
                  style={[styles.horizonOption, active && styles.horizonOptionActive]}
                  accessibilityRole="tab"
                  accessibilityState={{ selected: active }}
                >
                  <Text style={[styles.horizonText, active && styles.horizonTextActive]}>{option.label}</Text>
                </Pressable>
              );
            })}
          </View>
          {!loading && error && onRetry ? (
            <Pressable
              style={styles.horizonStatus}
              onPress={onRetry}
              hitSlop={6}
              accessibilityRole="button"
              accessibilityLabel="Bağlantı gecikti, tekrar dene"
            >
              <RefreshCw size={14} color={palette.amber} />
              <Text style={[styles.horizonStatusText, styles.retryText]} numberOfLines={1}>
                {error}
              </Text>
            </Pressable>
          ) : (
            <View style={styles.horizonStatus}>
              {loading ? <ActivityIndicator size="small" color={colors.primary} /> : null}
              <Text style={styles.horizonStatusText} numberOfLines={1}>
                {loading
                  ? 'Seçilen saat için yeniden hesaplanıyor…'
                  : error
                    ? error
                    : scoredLabel
                      ? `Hızlar ${scoredLabel} kalkışı için hesaplandı`
                      : ' '}
              </Text>
            </View>
          )}
        </View>

        {!route ? (
          <View style={styles.placeholder}>
            {loading ? <ActivityIndicator color={colors.primary} /> : null}
            <Text style={styles.empty}>{error ?? 'Rota hesaplanıyor…'}</Text>
          </View>
        ) : (
        <ScrollView contentContainerStyle={styles.content} style={loading ? styles.stale : undefined}>
          <View style={styles.summaryCard}>
            <View style={styles.odRow}>
              <Text style={styles.odText} numberOfLines={2}>
                {originLabel}
              </Text>
              <ArrowRight size={18} color={colors.primary} />
              <Text style={[styles.odText, styles.odTextEnd]} numberOfLines={2}>
                {destinationLabel}
              </Text>
            </View>
            {routeLabel ? (
              <View style={styles.viaRow}>
                <Text style={styles.viaText} numberOfLines={1}>
                  {routeLabel}
                </Text>
                {routeBadge ? (
                  <View style={[styles.viaBadge, routeBadge.startsWith('+') && styles.viaBadgeSlower]}>
                    <Text style={[styles.viaBadgeText, routeBadge.startsWith('+') && styles.viaBadgeTextSlower]}>
                      {routeBadge}
                    </Text>
                  </View>
                ) : null}
              </View>
            ) : null}

            <View style={styles.summaryGrid}>
              <SummaryStat label="Toplam mesafe" value={`${route.total_distance_km.toFixed(1)} km`} />
              <SummaryStat label="Model süresi" value={`${minutes(route.predicted_duration_minutes)} dk`} />
              <SummaryStat label="Serbest akış" value={`${minutes(freeFlow)} dk`} />
              <SummaryStat
                label="Trafik gecikmesi"
                value={`+${minutes(delay)} dk gecikme`}
                valueColor={delay > 0.5 ? palette.orange : palette.cyan}
              />
            </View>

            <View style={styles.badgeRow}>
              <View style={styles.modelBadge}>
                <Cpu size={14} color={colors.primary} />
                <Text style={styles.modelBadgeText}>XGBoost v003 • Geohash Grid</Text>
              </View>
              {route.routing_mode === 'direct' ? (
                <View style={[styles.modelBadge, styles.warningBadge]}>
                  <Text style={[styles.modelBadgeText, { color: palette.amber }]}>OSRM yok · düz hat</Text>
                </View>
              ) : null}
            </View>
          </View>

          <Text style={styles.sectionTitle}>Durak Listesi</Text>
          {stops.length === 0 ? (
            <Text style={styles.empty}>Bu rota yanıtında durak bilgisi yok. Sunucuyu güncelleyip rotayı yeniden hesaplayın.</Text>
          ) : null}

          {stops.map((stop, index) => {
            const next = stops[index + 1];
            const isOpen = selected === stop.stop_index;
            const color = LEVEL_COLORS[stop.congestion_level];
            const isEndpoint = index === 0 || index === stops.length - 1;
            return (
              <View key={stop.stop_index} style={styles.timelineRow}>
                <View style={styles.rail}>
                  <View
                    style={[
                      styles.railDot,
                      isEndpoint && styles.railDotEndpoint,
                      { borderColor: color, backgroundColor: isEndpoint ? color : SHEET_BACKGROUND },
                    ]}
                  />
                  {next ? <View style={[styles.railLine, { backgroundColor: LEVEL_COLORS[next.congestion_level] }]} /> : null}
                </View>

                <Pressable
                  onPress={() => setSelected(isOpen ? null : stop.stop_index)}
                  style={[styles.stopCard, isOpen && { borderColor: withAlpha(color, 0.7) }]}
                  accessibilityRole="button"
                  accessibilityState={{ expanded: isOpen }}
                >
                  <View style={styles.stopHeader}>
                    <Text style={styles.stopName} numberOfLines={2}>
                      {stop.name}
                    </Text>
                    {isOpen ? (
                      <ChevronUp size={18} color={colors.textSecondary} />
                    ) : (
                      <ChevronDown size={18} color={colors.textSecondary} />
                    )}
                  </View>

                  <View style={styles.metricsRow}>
                    <Text style={styles.arrival}>+{minutes(stop.estimated_arrival_min)} dk</Text>
                    <Text style={styles.metric}>{Math.round(stop.predicted_speed_kmh)} km/sa</Text>
                    <View style={[styles.levelBadge, { backgroundColor: withAlpha(color, 0.16) }]}>
                      <Text style={[styles.levelText, { color }]}>
                        %{Math.round(stop.congestion_pct)} {LEVEL_LABELS[stop.congestion_level]}
                      </Text>
                    </View>
                  </View>

                  <View style={styles.sourcePill}>
                    <Grid3x3 size={12} color={colors.textSecondary} />
                    <Text style={styles.sourceText} numberOfLines={1}>
                      {stop.geohash} · {stop.prediction_source}
                    </Text>
                  </View>

                  {isOpen ? <StopDetail stop={stop} first={index === 0} color={color} onFocus={() => onFocusStop(stop)} /> : null}
                </Pressable>
              </View>
            );
          })}
        </ScrollView>
        )}
      </View>
    </Modal>
  );
}

function StopDetail({
  stop,
  first,
  color,
  onFocus,
}: {
  stop: RouteStop;
  first: boolean;
  color: string;
  onFocus: () => void;
}) {
  const scale = Math.max(stop.free_flow_speed_kmh, stop.predicted_speed_kmh, 1);
  return (
    <View style={styles.detail}>
      <Text style={styles.detailCaption}>
        {first
          ? 'Kalkış noktası: hızlar ilk geohash hücresinin model tahmini.'
          : `Önceki duraktan bu durağa kadar olan ${stop.segment_distance_km.toFixed(2)} km'lik bacak.`}
      </Text>

      <SpeedBar label="Model tahmini (+1 sa)" value={stop.predicted_speed_kmh} scale={scale} color={color} />
      <SpeedBar label="Serbest akış hızı" value={stop.free_flow_speed_kmh} scale={scale} color={palette.slate} />

      <View style={styles.detailGrid}>
        <DetailItem label="Bacak mesafesi" value={`${stop.segment_distance_km.toFixed(2)} km`} />
        <DetailItem
          label="Gecikme katkısı"
          value={`+${stop.delay_min.toFixed(1)} dk`}
          valueColor={stop.delay_min > 0.5 ? palette.orange : undefined}
        />
        <DetailItem label="Başlangıçtan" value={`${stop.distance_from_start_km.toFixed(2)} km`} />
        <DetailItem label="Varış (kümülatif)" value={`+${stop.estimated_arrival_min.toFixed(1)} dk`} />
      </View>

      <View style={styles.cellBox}>
        <Text style={typography.overline}>Geohash hücresi</Text>
        <Text style={styles.cellId}>{stop.geohash}</Text>
        <Text style={styles.cellSource}>{stop.prediction_source}</Text>
        <Text style={styles.cellExplain}>{sourceExplanation(stop.prediction_source)}</Text>
      </View>

      <Pressable style={styles.focusButton} onPress={onFocus} accessibilityRole="button">
        <Crosshair size={18} color={SHEET_BACKGROUND} />
        <Text style={styles.focusButtonText}>Haritada Bu Durağa Odaklan</Text>
      </Pressable>
    </View>
  );
}

function SummaryStat({ label, value, valueColor }: { label: string; value: string; valueColor?: string }) {
  return (
    <View style={styles.summaryStat}>
      <Text style={typography.overline}>{label}</Text>
      <Text style={[styles.summaryValue, valueColor ? { color: valueColor } : null]}>{value}</Text>
    </View>
  );
}

function SpeedBar({ label, value, scale, color }: { label: string; value: number; scale: number; color: string }) {
  const width = `${Math.min(100, Math.max(4, (value / scale) * 100))}%` as const;
  return (
    <View style={styles.barBlock}>
      <View style={styles.barLabelRow}>
        <Text style={styles.barLabel}>{label}</Text>
        <Text style={[styles.barValue, { color }]}>{Math.round(value)} km/sa</Text>
      </View>
      <View style={styles.barTrack}>
        <View style={[styles.barFill, { width, backgroundColor: color }]} />
      </View>
    </View>
  );
}

function DetailItem({ label, value, valueColor }: { label: string; value: string; valueColor?: string }) {
  return (
    <View style={styles.detailItem}>
      <Text style={typography.overline}>{label}</Text>
      <Text style={[styles.detailValue, valueColor ? { color: valueColor } : null]}>{value}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: SHEET_BACKGROUND },
  header: {
    zIndex: 10,
    paddingHorizontal: spacing.lg,
    paddingBottom: spacing.sm,
    backgroundColor: SHEET_BACKGROUND,
    borderBottomWidth: 1,
    borderBottomColor: colors.border,
  },
  headerNav: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
  backPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    minHeight: 40,
    paddingHorizontal: spacing.md,
    borderRadius: radius.pill,
    backgroundColor: withAlpha(palette.cyan, 0.12),
    borderWidth: 1,
    borderColor: colors.borderStrong,
  },
  backPillText: { color: colors.primary, fontSize: 14, fontWeight: '800' },
  headerTitle: { ...typography.title, fontSize: 19, marginTop: spacing.md },
  closeButton: {
    width: 44,
    height: 44,
    borderRadius: 22,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: CARD_BACKGROUND,
    borderWidth: 1,
    borderColor: colors.border,
  },
  horizonBar: {
    flexDirection: 'row',
    marginTop: spacing.md,
    padding: 3,
    borderRadius: radius.md,
    backgroundColor: CARD_BACKGROUND,
    borderWidth: 1,
    borderColor: colors.border,
  },
  horizonOption: {
    flex: 1,
    minHeight: 36,
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: radius.sm,
  },
  horizonOptionActive: { backgroundColor: colors.primary },
  horizonText: { color: colors.textSecondary, fontSize: 13, fontWeight: '700' },
  horizonTextActive: { color: SHEET_BACKGROUND, fontWeight: '800' },
  horizonStatus: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm, marginTop: spacing.sm, minHeight: 20 },
  horizonStatusText: { ...typography.caption, flexShrink: 1 },
  placeholder: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: spacing.md, padding: spacing.xl },
  stale: { opacity: 0.55 },
  content: { padding: spacing.lg, paddingBottom: spacing.xxl },
  summaryCard: {
    backgroundColor: CARD_BACKGROUND,
    borderRadius: radius.lg,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.lg,
  },
  odRow: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm },
  odText: { flex: 1, color: colors.text, fontSize: 15, fontWeight: '700' },
  retryText: { color: palette.amber, fontWeight: '800' },
  viaRow: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm, marginTop: spacing.sm },
  viaText: { flexShrink: 1, color: colors.textSecondary, fontSize: 13, fontWeight: '700' },
  viaBadge: {
    paddingVertical: 2,
    paddingHorizontal: spacing.sm,
    borderRadius: radius.pill,
    backgroundColor: withAlpha(palette.emerald, 0.14),
  },
  viaBadgeText: { color: palette.emerald, fontSize: 11, fontWeight: '800' },
  viaBadgeSlower: { backgroundColor: withAlpha(palette.orange, 0.14) },
  viaBadgeTextSlower: { color: palette.orange },
  odTextEnd: { textAlign: 'right' },
  summaryGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.md, marginTop: spacing.lg },
  summaryStat: { width: '46%' },
  summaryValue: { color: colors.text, fontSize: 18, fontWeight: '800', marginTop: 2 },
  badgeRow: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm, marginTop: spacing.lg },
  modelBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingVertical: 5,
    paddingHorizontal: spacing.md,
    borderRadius: radius.pill,
    backgroundColor: withAlpha(palette.cyan, 0.1),
    borderWidth: 1,
    borderColor: colors.borderStrong,
  },
  warningBadge: { backgroundColor: withAlpha(palette.amber, 0.1), borderColor: withAlpha(palette.amber, 0.45) },
  modelBadgeText: { color: colors.primary, fontSize: 12, fontWeight: '700' },
  sectionTitle: { ...typography.overline, marginTop: spacing.xl, marginBottom: spacing.md },
  empty: { ...typography.caption },
  timelineRow: { flexDirection: 'row' },
  rail: { width: 28, alignItems: 'center' },
  railDot: { width: 14, height: 14, borderRadius: 7, borderWidth: 3, marginTop: spacing.lg },
  railDotEndpoint: { width: 18, height: 18, borderRadius: 9, marginTop: spacing.lg - 2 },
  railLine: { flex: 1, width: 4, borderRadius: 2, marginVertical: 2, opacity: 0.85 },
  stopCard: {
    flex: 1,
    marginLeft: spacing.sm,
    marginBottom: spacing.md,
    backgroundColor: CARD_BACKGROUND,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.md,
  },
  stopHeader: { flexDirection: 'row', alignItems: 'flex-start', gap: spacing.sm },
  stopName: { flex: 1, color: colors.text, fontSize: 15, fontWeight: '700' },
  metricsRow: { flexDirection: 'row', alignItems: 'center', flexWrap: 'wrap', gap: spacing.md, marginTop: spacing.sm },
  arrival: { color: colors.primary, fontSize: 15, fontWeight: '800' },
  metric: { color: colors.text, fontSize: 13, fontWeight: '600' },
  levelBadge: { paddingVertical: 3, paddingHorizontal: spacing.sm, borderRadius: radius.pill },
  levelText: { fontSize: 12, fontWeight: '800' },
  sourcePill: {
    flexDirection: 'row',
    alignItems: 'center',
    alignSelf: 'flex-start',
    maxWidth: '100%',
    gap: 6,
    marginTop: spacing.sm,
    paddingVertical: 3,
    paddingHorizontal: spacing.sm,
    borderRadius: radius.pill,
    backgroundColor: withAlpha(palette.slate, 0.14),
  },
  sourceText: { flexShrink: 1, color: colors.textSecondary, fontSize: 11, fontWeight: '600' },
  detail: { marginTop: spacing.md, paddingTop: spacing.md, borderTopWidth: 1, borderTopColor: colors.border },
  detailCaption: { ...typography.caption, marginBottom: spacing.sm },
  barBlock: { marginTop: spacing.sm },
  barLabelRow: { flexDirection: 'row', justifyContent: 'space-between', marginBottom: 4 },
  barLabel: { ...typography.caption, color: colors.text },
  barValue: { fontSize: 12, fontWeight: '800' },
  barTrack: { height: 8, borderRadius: 4, backgroundColor: colors.track, overflow: 'hidden' },
  barFill: { height: 8, borderRadius: 4 },
  detailGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.md, marginTop: spacing.md },
  detailItem: { width: '46%' },
  detailValue: { color: colors.text, fontSize: 15, fontWeight: '800', marginTop: 2 },
  cellBox: {
    marginTop: spacing.md,
    padding: spacing.md,
    borderRadius: radius.sm,
    backgroundColor: SHEET_BACKGROUND,
    borderWidth: 1,
    borderColor: colors.border,
  },
  cellId: { color: colors.primary, fontSize: 18, fontWeight: '800', fontFamily: 'monospace', marginTop: 2 },
  cellSource: { color: colors.text, fontSize: 13, fontWeight: '700', marginTop: spacing.xs },
  cellExplain: { ...typography.caption, marginTop: spacing.xs, lineHeight: 17 },
  focusButton: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: spacing.sm,
    marginTop: spacing.md,
    paddingVertical: spacing.md,
    borderRadius: radius.md,
    backgroundColor: colors.primary,
  },
  focusButtonText: { color: SHEET_BACKGROUND, fontWeight: '800', fontSize: 14 },
});
