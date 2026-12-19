import { CloudRain, Trophy } from 'lucide-react-native';
import { useState } from 'react';
import { ActivityIndicator, Pressable, RefreshControl, ScrollView, StyleSheet, Text, View } from 'react-native';
import Animated, { FadeIn } from 'react-native-reanimated';
import { SafeAreaView } from 'react-native-safe-area-context';

import { GlassCard } from '../components/GlassCard';
import { MAEBarChart, MODEL_LABELS } from '../components/MAEBarChart';
import { OfflineBanner } from '../components/OfflineBanner';
import { RadarChart, type RadarSeries } from '../components/RadarChart';
import { ScreenHeader } from '../components/ScreenHeader';
import { SegmentedTabs } from '../components/SegmentedTabs';
import { useBenchmark } from '../hooks/useTrafficData';
import type { TabScreenProps } from '../navigation/types';
import { colors, glow, modelColors, radius, spacing, withAlpha } from '../theme';
import type { BenchmarkSummaryResponse, RadarMetricName } from '../types/api';
import { formatSigned, formatTime } from '../utils/format';

const RADAR_SERIES: RadarSeries[] = [
  { key: 'RF', color: modelColors.RF, label: 'RF' },
  { key: 'XGBoost', color: modelColors.XGBoost, label: 'XGBoost' },
  { key: 'LSTM', color: modelColors.LSTM, label: 'LSTM' },
];

const METRIC_OPTIONS: ReadonlyArray<{ value: RadarMetricName; label: string; hint: string }> = [
  { value: 'skill', label: 'Başarı %', hint: 'Persistence modeline göre MAE iyileşmesi (yüksek = iyi)' },
  { value: 'mae', label: 'MAE', hint: 'Ortalama mutlak hata, km/sa (düşük = iyi)' },
];

const SPLIT_LABELS: Record<string, string> = { test: 'Test seti', validation: 'Doğrulama seti' };

type BenchmarkTab = 'overview' | 'conditions' | 'details';

const TABS: ReadonlyArray<{ key: BenchmarkTab; label: string }> = [
  { key: 'overview', label: 'Genel' },
  { key: 'conditions', label: 'Koşullara Göre' },
  { key: 'details', label: 'Detaylar' },
];

export function BenchmarkScreen({ navigation }: TabScreenProps<'Benchmark'>) {
  const [tab, setTab] = useState<BenchmarkTab>('overview');
  const [metric, setMetric] = useState<RadarMetricName>('skill');
  const { data, loading, error, reload } = useBenchmark(metric);
  const summary = data?.data;
  const option = METRIC_OPTIONS.find((o) => o.value === metric) ?? METRIC_OPTIONS[0];

  return (
    <SafeAreaView edges={['top']} style={styles.root}>
      <View style={styles.header}>
        <ScreenHeader
          title="Model Karşılaştırması"
          onBack={() => (navigation.canGoBack() ? navigation.goBack() : navigation.navigate('Home'))}
          backLabel="Haritaya dön"
        />
        <SegmentedTabs tabs={TABS} value={tab} onChange={setTab} style={styles.tabs} />
      </View>

      <ScrollView
        contentContainerStyle={styles.content}
        refreshControl={
          <RefreshControl
            refreshing={loading && data !== undefined}
            onRefresh={() => void reload()}
            tintColor={colors.primary}
            colors={[colors.primary]}
            progressBackgroundColor={colors.surface}
          />
        }
      >
        <OfflineBanner visible={data?.source === 'fallback'} reason={data?.error} />
        {error ? <OfflineBanner visible message={error} /> : null}

        {!summary ? (
          <View style={styles.loading}>
            {loading ? (
              <ActivityIndicator color={colors.primary} size="large" />
            ) : (
              <Pressable style={styles.retry} onPress={() => void reload()} accessibilityRole="button">
                <Text style={styles.retryText}>Tekrar dene</Text>
              </Pressable>
            )}
          </View>
        ) : tab === 'overview' ? (
          <Animated.View key="overview" entering={FadeIn.duration(350)}>
            <GlassCard title="Ortalama Hata (MAE)">
              <MAEBarChart scores={summary.mae_scores} bestModel={summary.best_model} />
            </GlassCard>

            <WinnerCard summary={summary} />

            <GlassCard title="Performans Karşılaştırması" style={styles.section}>
              <RadarBlock summary={summary} loading={loading} />
            </GlassCard>
          </Animated.View>
        ) : tab === 'conditions' ? (
          <Animated.View key="conditions" entering={FadeIn.duration(350)}>
            <GlassCard title="Koşullara Göre Performans">
              <View style={styles.segment}>
                {METRIC_OPTIONS.map((o) => {
                  const active = o.value === metric;
                  return (
                    <Pressable
                      key={o.value}
                      onPress={() => setMetric(o.value)}
                      style={[styles.segmentItem, active && styles.segmentActive]}
                      accessibilityRole="button"
                      accessibilityState={{ selected: active }}
                    >
                      <Text style={[styles.segmentText, active && styles.segmentTextActive]}>{o.label}</Text>
                    </Pressable>
                  );
                })}
              </View>
              <RadarBlock summary={summary} loading={loading} />
              <Text style={styles.metricHint}>{option.hint}</Text>
            </GlassCard>

            <GlassCard title="Koşul Bazında Değerler" style={styles.section}>
              <ConditionTable summary={summary} />
            </GlassCard>
          </Animated.View>
        ) : (
          <Animated.View key="details" entering={FadeIn.duration(350)}>
            <GlassCard title="Değerlendirme">
              <DetailRow label="Veri bölümü" value={SPLIT_LABELS[summary.split] ?? summary.split} />
              <DetailRow
                label="Özellik seti"
                value={summary.variant === 'no_weather' ? 'Hava durumu hariç' : 'Hava durumu dahil'}
              />
              <DetailRow label="Güncelleme" value={formatTime(summary.updated_at)} />
              <DetailRow label="En iyi model" value={summary.best_model} valueColor={modelColors[summary.best_model]} />
            </GlassCard>

            <GlassCard title="MAE (km/sa)" style={styles.section}>
              {Object.entries(summary.mae_scores)
                .sort((a, b) => a[1] - b[1])
                .map(([model, mae]) => (
                  <View key={model} style={styles.gainRow}>
                    <View style={[styles.gainDot, { backgroundColor: modelColors[model] ?? colors.primary }]} />
                    <Text style={styles.gainModel}>{MODEL_LABELS[model] ?? model}</Text>
                    <Text style={[styles.gainValue, model === summary.best_model && { color: modelColors[model] }]}>
                      {mae.toFixed(2)}
                    </Text>
                  </View>
                ))}
            </GlassCard>

            <WeatherGainCard summary={summary} />
          </Animated.View>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

function WinnerCard({ summary }: { summary: BenchmarkSummaryResponse }) {
  const bestColor = modelColors[summary.best_model] ?? colors.primary;
  const mae = summary.mae_scores[summary.best_model];
  return (
    <View style={[styles.winner, glow(bestColor, 0.45), { borderColor: withAlpha(bestColor, 0.7) }]}>
      <View style={[styles.trophy, { backgroundColor: withAlpha('#FFB020', 0.14) }]}>
        <Trophy size={24} color="#FFB020" />
      </View>
      <View style={styles.winnerText}>
        <Text style={styles.winnerOverline}>En iyi performans</Text>
        <Text style={[styles.winnerName, { color: bestColor }]}>{summary.best_model}</Text>
        <Text style={styles.winnerHint}>Genel olarak en düşük hata ile en iyi sonucu verdi.</Text>
      </View>
      {mae !== undefined ? (
        <View style={styles.winnerScore}>
          <Text style={[styles.winnerMae, { color: bestColor }]}>{mae.toFixed(1)}</Text>
          <Text style={styles.winnerUnit}>MAE</Text>
        </View>
      ) : null}
    </View>
  );
}

function RadarBlock({ summary, loading }: { summary: BenchmarkSummaryResponse; loading: boolean }) {
  return (
    <View>
      {loading ? <ActivityIndicator color={colors.primary} style={styles.radarLoader} /> : null}
      <RadarChart
        key={summary.radar_metric}
        data={summary.radar_metrics}
        series={RADAR_SERIES}
        maxValue={summary.radar_metric === 'skill' ? 50 : undefined}
        valueSuffix={summary.radar_metric === 'skill' ? '%' : ''}
      />
    </View>
  );
}

function ConditionTable({ summary }: { summary: BenchmarkSummaryResponse }) {
  const higherIsBetter = summary.radar_metric !== 'mae';
  const suffix = summary.radar_metric === 'skill' ? '%' : '';
  return (
    <View>
      <View style={styles.tableRow}>
        <Text style={[styles.tableCategory, styles.tableHead]}>Koşul</Text>
        {RADAR_SERIES.map((s) => (
          <Text key={s.key} style={[styles.tableCell, styles.tableHead, { color: s.color }]}>
            {s.label}
          </Text>
        ))}
      </View>
      {summary.radar_metrics.map((row) => {
        const values = RADAR_SERIES.map((s) => row[s.key]).filter((v): v is number => v !== null);
        const best = values.length ? (higherIsBetter ? Math.max(...values) : Math.min(...values)) : undefined;
        return (
          <View key={row.category} style={styles.tableRow}>
            <Text style={styles.tableCategory} numberOfLines={1}>
              {row.category}
            </Text>
            {RADAR_SERIES.map((s) => {
              const value = row[s.key];
              const isBest = value !== null && value === best;
              return (
                <Text key={s.key} style={[styles.tableCell, isBest && { color: s.color, fontWeight: '800' }]}>
                  {value === null ? '—' : `${value.toFixed(1)}${suffix}`}
                </Text>
              );
            })}
          </View>
        );
      })}
    </View>
  );
}

function WeatherGainCard({ summary }: { summary: BenchmarkSummaryResponse }) {
  const gains = Object.entries(summary.weather_gain_pct).filter((entry): entry is [string, number] => entry[1] !== null);
  if (gains.length === 0) return null;
  return (
    <GlassCard title="Hava Durumu Katkısı" right={<CloudRain size={16} color={colors.primary} />} style={styles.section}>
      {gains.map(([model, gain]) => (
        <View key={model} style={styles.gainRow}>
          <View style={[styles.gainDot, { backgroundColor: modelColors[model] ?? colors.primary }]} />
          <Text style={styles.gainModel}>{MODEL_LABELS[model] ?? model}</Text>
          <Text style={[styles.gainValue, { color: gain >= 0 ? colors.success : colors.danger }]}>{formatSigned(gain)}%</Text>
        </View>
      ))}
      <Text style={styles.metricHint}>Hava durumu özellikleri eklendiğinde test MAE değerindeki iyileşme (ablation).</Text>
    </GlassCard>
  );
}

function DetailRow({ label, value, valueColor }: { label: string; value: string; valueColor?: string }) {
  return (
    <View style={styles.gainRow}>
      <Text style={styles.gainModel}>{label}</Text>
      <Text style={[styles.gainValue, valueColor ? { color: valueColor } : null]}>{value}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.background },
  header: { paddingHorizontal: spacing.lg, paddingBottom: spacing.sm },
  tabs: { marginTop: spacing.sm },
  content: { padding: spacing.lg, paddingTop: spacing.sm, paddingBottom: spacing.xxl },
  loading: { alignItems: 'center', paddingVertical: spacing.xxl * 2 },
  retry: {
    paddingVertical: spacing.sm,
    paddingHorizontal: spacing.xl,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.primary,
  },
  retryText: { color: colors.primary, fontWeight: '700' },
  winner: {
    flexDirection: 'row',
    alignItems: 'center',
    marginTop: spacing.lg,
    padding: spacing.lg,
    borderRadius: radius.lg,
    borderWidth: 1.5,
    backgroundColor: colors.surface,
  },
  trophy: { width: 48, height: 48, borderRadius: 24, alignItems: 'center', justifyContent: 'center' },
  winnerText: { flex: 1, marginLeft: spacing.md },
  winnerOverline: { color: colors.text, fontSize: 13, fontWeight: '700' },
  winnerName: { fontSize: 22, fontWeight: '900', marginTop: 1 },
  winnerHint: { color: colors.textSecondary, fontSize: 11, marginTop: 2 },
  winnerScore: { alignItems: 'flex-end', marginLeft: spacing.sm },
  winnerMae: { fontSize: 24, fontWeight: '800' },
  winnerUnit: { color: colors.textSecondary, fontSize: 11, fontWeight: '700' },
  section: { marginTop: spacing.lg },
  segment: {
    flexDirection: 'row',
    alignSelf: 'center',
    padding: 3,
    borderRadius: radius.pill,
    backgroundColor: colors.background,
    borderWidth: 1,
    borderColor: colors.border,
    marginBottom: spacing.md,
  },
  segmentItem: { paddingVertical: 6, paddingHorizontal: spacing.lg, borderRadius: radius.pill },
  segmentActive: { backgroundColor: withAlpha(colors.primary, 0.18) },
  segmentText: { color: colors.textSecondary, fontSize: 13, fontWeight: '700' },
  segmentTextActive: { color: colors.primary },
  radarLoader: { position: 'absolute', top: 8, right: 0, zIndex: 1 },
  metricHint: { marginTop: spacing.md, color: colors.textMuted, fontSize: 11, textAlign: 'center' },
  tableRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 7,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: colors.border,
  },
  tableHead: { fontSize: 11, fontWeight: '800', color: colors.textSecondary },
  tableCategory: { flex: 1.4, color: colors.text, fontSize: 13, fontWeight: '600' },
  tableCell: { flex: 1, color: colors.textSecondary, fontSize: 13, fontWeight: '600', textAlign: 'right' },
  gainRow: { flexDirection: 'row', alignItems: 'center', paddingVertical: 6 },
  gainDot: { width: 8, height: 8, borderRadius: 4, marginRight: spacing.sm },
  gainModel: { flex: 1, color: colors.text, fontSize: 14, fontWeight: '600' },
  gainValue: { color: colors.text, fontSize: 14, fontWeight: '800' },
});
