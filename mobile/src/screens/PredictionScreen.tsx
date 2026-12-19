import {
  Bell,
  BellOff,
  BrainCircuit,
  ChevronRight,
  CloudRain,
  Gauge,
  Thermometer,
  TriangleAlert,
  type LucideIcon,
} from 'lucide-react-native';
import { useMemo, useState } from 'react';
import {
  ActivityIndicator,
  Image,
  Pressable,
  RefreshControl,
  ScrollView,
  StyleSheet,
  Switch,
  Text,
  View,
} from 'react-native';
import Animated, { FadeIn } from 'react-native-reanimated';
import { SafeAreaView } from 'react-native-safe-area-context';

import { AIInsightCard } from '../components/AIInsightCard';
import { CongestionGauge } from '../components/CongestionGauge';
import { CorridorSelector } from '../components/CorridorSelector';
import { GlassCard } from '../components/GlassCard';
import { GpsSpeedControl } from '../components/GpsSpeedControl';
import { OfflineBanner } from '../components/OfflineBanner';
import { ScreenHeader } from '../components/ScreenHeader';
import { SegmentedTabs } from '../components/SegmentedTabs';
import { TrendChart, type TrendPoint } from '../components/TrendChart';
import { config } from '../config';
import { useApp } from '../context/AppContext';
import { usePrediction } from '../hooks/useTrafficData';
import type { TabScreenProps } from '../navigation/types';
import { statusLabel } from '../services/mockData';
import type { CurrentWeather } from '../services/weather';
import { colors, congestionColor, glow, palette, radius, spacing, typography, withAlpha } from '../theme';
import type { HorizonPrediction, PredictionResponse } from '../types/api';
import {
  clockAfter,
  congestionPercent,
  findHorizon,
  firstHeavyHorizon,
  formatChange,
  HEAVY_CONGESTION_PCT,
  horizonHours,
  horizonLabel,
  percentChange,
  TREND_LABELS,
} from '../utils/format';

const HERO_IMAGE = require('../../assets/images/splash_bg.png');

type DetailTab = 'now' | 'forecast' | 'details';

const TABS: ReadonlyArray<{ key: DetailTab; label: string }> = [
  { key: 'now', label: 'Şu An' },
  { key: 'forecast', label: 'Tahmin' },
  { key: 'details', label: 'Detaylar' },
];

interface HorizonSlot {
  hour: number;
  speed: number;
  congestion: number;
  status: string;
}

export function PredictionScreen({ navigation }: TabScreenProps<'Prediction'>) {
  const {
    corridor,
    selectCorridor,
    currentSpeed,
    setCurrentSpeed,
    gpsAuto,
    setGpsAuto,
    gpsStatus,
    gpsSpeedKmh,
    gpsPermission,
    gpsError,
    alertsEnabled,
    setAlertsEnabled,
    weather,
  } = useApp();
  const { data, loading, error, reload } = usePrediction();
  const [tab, setTab] = useState<DetailTab>('forecast');
  const [selectedHour, setSelectedHour] = useState(1);

  const forecast = data?.data;
  const nextHour = findHorizon(forecast, 1);
  const nowCongestion = forecast ? congestionPercent(currentSpeed, forecast.reference_speed) : 0;

  const slots = useMemo<HorizonSlot[]>(() => {
    if (!forecast) return [];
    return [
      { hour: 0, speed: currentSpeed, congestion: nowCongestion, status: statusLabel(nowCongestion) },
      ...[...forecast.predictions]
        .sort((a, b) => horizonHours(a.horizon) - horizonHours(b.horizon))
        .map((p) => ({
          hour: horizonHours(p.horizon),
          speed: p.predicted_speed,
          congestion: p.congestion_index,
          status: p.status,
        })),
    ];
  }, [forecast, currentSpeed, nowCongestion]);

  const trendPoints = useMemo<TrendPoint[]>(
    () => slots.map((s) => ({ hour: s.hour, speed: s.speed, congestion: s.congestion })),
    [slots],
  );

  const peak = forecast?.predictions.reduce<HorizonPrediction | undefined>(
    (worst, p) => (!worst || p.congestion_index > worst.congestion_index ? p : worst),
    undefined,
  );
  const showAlert = alertsEnabled && peak !== undefined && peak.congestion_index >= config.congestionAlertThreshold;
  const selected = slots.find((s) => s.hour === selectedHour) ?? slots[1] ?? slots[0];
  const clockBase = forecast ? parseDate(forecast.timestamp) : new Date();

  return (
    <SafeAreaView edges={['top']} style={styles.root}>
      <View style={styles.header}>
        <ScreenHeader
          title={corridor.name}
          subtitle={corridor.direction}
          onBack={() => (navigation.canGoBack() ? navigation.goBack() : navigation.navigate('Home'))}
          backLabel="Haritaya dön"
          right={
            <Pressable
              onPress={() => setAlertsEnabled(!alertsEnabled)}
              hitSlop={10}
              accessibilityRole="switch"
              accessibilityState={{ checked: alertsEnabled }}
              accessibilityLabel="Yoğunluk uyarıları"
            >
              {alertsEnabled ? <Bell size={20} color={colors.primary} /> : <BellOff size={20} color={colors.textSecondary} />}
            </Pressable>
          }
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
        <CorridorSelector compact selectedId={corridor.id} onSelect={selectCorridor} />
        <View style={styles.gap} />
        <OfflineBanner visible={data?.source === 'fallback'} reason={data?.error} />
        {error ? <OfflineBanner visible message={error} /> : null}

        {!forecast || !selected ? (
          <View style={styles.loading}>
            {loading ? (
              <>
                <ActivityIndicator color={colors.primary} size="large" />
                <Text style={[typography.caption, styles.loadingText]}>Tahmin hesaplanıyor…</Text>
              </>
            ) : (
              <Pressable style={styles.retry} onPress={() => void reload()} accessibilityRole="button">
                <Text style={styles.retryText}>Tekrar dene</Text>
              </Pressable>
            )}
          </View>
        ) : tab === 'forecast' ? (
          <Animated.View key="forecast" entering={FadeIn.duration(350)}>
            <HeroCard slot={selected} currentSpeed={currentSpeed} />

            {showAlert && peak ? (
              <View style={styles.alert}>
                <TriangleAlert size={18} color={colors.danger} />
                <Text style={styles.alertText}>
                  {horizonLabel(peak.horizon)} içinde %{Math.round(peak.congestion_index)} sıkışıklık bekleniyor.
                  Alternatif güzergah veya toplu taşıma önerilir.
                </Text>
              </View>
            ) : null}

            <LiveStrip speed={currentSpeed} congestion={nowCongestion} weather={weather} />

            <GlassCard
              title="Saatlik Tahmin"
              right={<Text style={styles.trendTag}>{TREND_LABELS[forecast.trend]}</Text>}
              style={styles.section}
            >
              <TrendChart points={trendPoints} selectedHour={selected.hour} height={170} />
              <View style={styles.horizonRow}>
                {slots.map((slot) => (
                  <HorizonCard
                    key={slot.hour}
                    slot={slot}
                    clock={clockAfter(slot.hour, clockBase)}
                    selected={slot.hour === selected.hour}
                    onPress={() => setSelectedHour(slot.hour)}
                  />
                ))}
              </View>
            </GlassCard>

            <AIInsightCard
              style={styles.section}
              text={forecastNarrative(forecast, currentSpeed, weather)}
              caption={forecast.model_name}
              actionLabel="Tahminin nedenlerini gör"
              onAction={() => navigation.navigate('Explanation')}
            />
          </Animated.View>
        ) : tab === 'now' ? (
          <Animated.View key="now" entering={FadeIn.duration(350)}>
            <GlassCard style={styles.gaugeCard} glowColor={congestionColor(nowCongestion)}>
              <CongestionGauge value={nowCongestion} status={statusLabel(nowCongestion)} />
              <Text style={[typography.caption, styles.gaugeCaption]}>
                Şu an {Math.round(currentSpeed)} km/sa · serbest akış hızı {Math.round(forecast.reference_speed)} km/sa
              </Text>
            </GlassCard>

            <LiveStrip speed={currentSpeed} congestion={nowCongestion} weather={weather} />

            <GlassCard title="Anlık Hız Kaynağı" style={styles.section}>
              <GpsSpeedControl
                gpsAuto={gpsAuto}
                onGpsAutoChange={setGpsAuto}
                status={gpsStatus}
                gpsSpeedKmh={gpsSpeedKmh}
                permission={gpsPermission}
                error={gpsError}
                speed={currentSpeed}
                onSpeedChange={setCurrentSpeed}
              />
            </GlassCard>
          </Animated.View>
        ) : (
          <Animated.View key="details" entering={FadeIn.duration(350)}>
            <GlassCard style={styles.gaugeCard} glowColor={congestionColor(nextHour?.congestion_index ?? 0)}>
              <CongestionGauge
                value={nextHour?.congestion_index ?? nowCongestion}
                status={nextHour?.status ?? statusLabel(nowCongestion)}
              />
              <Text style={[typography.caption, styles.gaugeCaption]}>
                +1 saat sonrası · serbest akış hızı {Math.round(forecast.reference_speed)} km/sa
              </Text>
            </GlassCard>

            <GlassCard title="Ayarlar" style={styles.section}>
              <View style={styles.switchRow}>
                {alertsEnabled ? (
                  <Bell size={18} color={colors.primary} />
                ) : (
                  <BellOff size={18} color={colors.textSecondary} />
                )}
                <View style={styles.switchText}>
                  <Text style={styles.switchLabel}>Yoğunluk uyarıları</Text>
                  <Text style={styles.switchHint}>
                    Sıkışıklık %{config.congestionAlertThreshold} üzerine çıkınca uygulama içinde uyar
                  </Text>
                </View>
                <Switch
                  value={alertsEnabled}
                  onValueChange={setAlertsEnabled}
                  trackColor={{ false: colors.track, true: withAlpha(colors.primary, 0.5) }}
                  thumbColor={alertsEnabled ? colors.primary : colors.textSecondary}
                />
              </View>
              <View style={styles.divider} />
              <Text style={styles.meta}>
                Model: <Text style={styles.metaValue}>{forecast.model_name}</Text> · Geçmiş veri kapsamı:{' '}
                <Text style={styles.metaValue}>%{Math.round(forecast.history_coverage * 100)}</Text>
              </Text>
              <Text style={[styles.meta, styles.metaLine]}>
                Trend: <Text style={styles.metaValue}>{TREND_LABELS[forecast.trend]}</Text> · Güncelleme:{' '}
                <Text style={styles.metaValue}>{clockAfter(0, clockBase)}</Text>
              </Text>
            </GlassCard>

            <Pressable style={styles.explainButton} onPress={() => navigation.navigate('Explanation')}>
              <BrainCircuit size={20} color={colors.primary} />
              <View style={styles.explainText}>
                <Text style={styles.explainTitle}>Bu tahmin neden böyle?</Text>
                <Text style={styles.explainHint}>Yapay zeka açıklamasını (SHAP) görüntüle</Text>
              </View>
              <ChevronRight size={20} color={colors.primary} />
            </Pressable>
          </Animated.View>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

function HeroCard({ slot, currentSpeed }: { slot: HorizonSlot; currentSpeed: number }) {
  const [imageFailed, setImageFailed] = useState(false);
  const color = congestionColor(slot.congestion);
  const change = slot.hour > 0 ? percentChange(currentSpeed, slot.speed) : null;
  const pill = congestionPill(slot);

  return (
    <View style={[styles.hero, glow(color, 0.35), { borderColor: withAlpha(color, 0.45) }]}>
      {imageFailed ? null : (
        <Image source={HERO_IMAGE} style={styles.heroImage} resizeMode="cover" onError={() => setImageFailed(true)} />
      )}
      <View style={styles.heroScrim} />
      <View style={styles.heroBody}>
        <Text style={styles.heroLabel}>{slot.hour === 0 ? 'Şu an' : `${slot.hour} saat sonrası`}</Text>
        <View style={styles.heroSpeedRow}>
          <Text style={[styles.heroSpeed, { color }]}>{Math.round(slot.speed)}</Text>
          <Text style={styles.heroUnit}>km/sa</Text>
        </View>
        {change !== null ? (
          <Text style={[styles.heroChange, { color: change < 0 ? palette.coral : palette.emerald }]}>
            {formatChange(change)} <Text style={styles.heroChangeHint}>şu ana göre</Text>
          </Text>
        ) : (
          <Text style={styles.heroChangeHint}>Anlık koridor hızı</Text>
        )}
      </View>
      <View style={[styles.heroPill, { backgroundColor: withAlpha(pill.color, 0.16), borderColor: withAlpha(pill.color, 0.6) }]}>
        <TriangleAlert size={14} color={pill.color} />
        <Text style={[styles.heroPillText, { color: pill.color }]} numberOfLines={1}>
          {pill.text}
        </Text>
      </View>
    </View>
  );
}

function LiveStrip({ speed, congestion, weather }: { speed: number; congestion: number; weather: CurrentWeather }) {
  return (
    <View style={styles.strip}>
      <StripCell icon={Gauge} label="Şu an" value={String(Math.round(speed))} unit="km/sa" color={congestionColor(congestion)} />
      <StripCell
        icon={CloudRain}
        label="Yağış"
        value={weather.precipitation.toFixed(1)}
        unit="mm"
        color={weather.isRaining ? colors.primary : colors.text}
      />
      <StripCell icon={Thermometer} label="Sıcaklık" value={String(Math.round(weather.temperature))} unit="°C" color={colors.text} />
    </View>
  );
}

function StripCell({
  icon: Icon,
  label,
  value,
  unit,
  color,
}: {
  icon: LucideIcon;
  label: string;
  value: string;
  unit: string;
  color: string;
}) {
  return (
    <View style={styles.stripCell}>
      <View style={styles.stripHeader}>
        <Icon size={13} color={colors.textSecondary} />
        <Text style={styles.stripLabel}>{label}</Text>
      </View>
      <Text style={[styles.stripValue, { color }]}>{value}</Text>
      <Text style={styles.stripUnit}>{unit}</Text>
    </View>
  );
}

function HorizonCard({
  slot,
  clock,
  selected,
  onPress,
}: {
  slot: HorizonSlot;
  clock: string;
  selected: boolean;
  onPress: () => void;
}) {
  const color = congestionColor(slot.congestion);
  return (
    <Pressable
      onPress={onPress}
      style={[
        styles.horizonCard,
        { borderColor: selected ? color : colors.border, backgroundColor: withAlpha(color, selected ? 0.14 : 0.05) },
        selected && glow(color, 0.45),
      ]}
      accessibilityRole="button"
      accessibilityState={{ selected }}
      accessibilityLabel={`${slot.hour === 0 ? 'Şu an' : `+${slot.hour} saat`} ${clock}, ${Math.round(slot.speed)} km/sa`}
    >
      <Text style={[styles.horizonLabel, selected && { color }]}>{slot.hour === 0 ? 'Şu an' : `+${slot.hour} saat`}</Text>
      <Text style={styles.horizonClock}>{clock}</Text>
      <Text style={[styles.horizonSpeed, { color }]}>{Math.round(slot.speed)}</Text>
      <Text style={styles.horizonUnit}>km/sa</Text>
    </Pressable>
  );
}

function congestionPill(slot: HorizonSlot): { text: string; color: string } {
  const future = slot.hour > 0;
  if (slot.congestion >= HEAVY_CONGESTION_PCT) {
    return { text: future ? 'Yoğun trafik bekleniyor' : 'Şu an yoğun trafik var', color: palette.coral };
  }
  if (slot.congestion >= 25) {
    return { text: future ? 'Orta yoğunluk bekleniyor' : 'Şu an orta yoğunluk var', color: palette.amber };
  }
  return { text: future ? 'Akıcı trafik bekleniyor' : 'Trafik şu an akıcı', color: palette.emerald };
}

function parseDate(iso: string): Date {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? new Date() : date;
}

function isRushHour(date: Date): boolean {
  const hour = date.getHours();
  const weekday = date.getDay() >= 1 && date.getDay() <= 5;
  return weekday && ((hour >= 7 && hour < 10) || (hour >= 16 && hour < 20));
}

/** Short Turkish narrative of the forecast for the "AI Açıklaması" card. */
function forecastNarrative(forecast: PredictionResponse, currentSpeed: number, weather: CurrentWeather): string {
  const parts: string[] = [];
  const heavy = firstHeavyHorizon(forecast);
  if (heavy) {
    parts.push(
      `Önümüzdeki ${horizonHours(heavy.horizon)} saat içinde trafik yoğunlaşması bekleniyor; hızın ${Math.round(
        heavy.predicted_speed,
      )} km/sa seviyesine inmesi öngörülüyor.`,
    );
  } else {
    parts.push(`Önümüzdeki 6 saat boyunca belirgin bir yoğunlaşma beklenmiyor; şu anki hız ${Math.round(currentSpeed)} km/sa.`);
  }
  if (forecast.trend === 'improving') parts.push('Sonraki saatlerde akışın açılması bekleniyor.');
  else if (forecast.trend === 'worsening') parts.push('Sonraki saatlerde trafiğin ağırlaşması bekleniyor.');
  else parts.push('Hız genel olarak sabit seyrediyor.');

  const drivers: string[] = [];
  if (isRushHour(parseDate(forecast.timestamp))) drivers.push('yoğun saat');
  if (weather.isRaining) drivers.push(`yağış (${weather.precipitation.toFixed(1)} mm)`);
  if (drivers.length > 0) parts.push(`${capitalize(drivers.join(' ve '))} tahmin üzerinde etkili olacak.`);
  return parts.join(' ');
}

function capitalize(text: string): string {
  return text.charAt(0).toLocaleUpperCase('tr-TR') + text.slice(1);
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.background },
  header: { paddingHorizontal: spacing.lg, paddingBottom: spacing.sm },
  tabs: { marginTop: spacing.sm },
  content: { padding: spacing.lg, paddingTop: spacing.sm, paddingBottom: spacing.xxl },
  gap: { height: spacing.md },
  loading: { alignItems: 'center', paddingVertical: spacing.xxl * 2 },
  loadingText: { marginTop: spacing.md },
  retry: {
    paddingVertical: spacing.sm,
    paddingHorizontal: spacing.xl,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.primary,
  },
  retryText: { color: colors.primary, fontWeight: '700' },
  hero: {
    overflow: 'hidden',
    borderRadius: radius.lg,
    borderWidth: 1,
    backgroundColor: colors.surface,
    minHeight: 190,
  },
  heroImage: { position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, width: '100%', height: '100%' },
  heroScrim: { position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, backgroundColor: withAlpha(palette.night, 0.62) },
  heroBody: { padding: spacing.lg, alignItems: 'flex-end' },
  heroLabel: { color: colors.text, fontSize: 14, fontWeight: '700' },
  heroSpeedRow: { flexDirection: 'row', alignItems: 'flex-end', marginTop: 2 },
  heroSpeed: { fontSize: 60, fontWeight: '900', lineHeight: 66 },
  heroUnit: { color: colors.text, fontSize: 16, fontWeight: '700', marginLeft: 6, marginBottom: 10 },
  heroChange: { fontSize: 15, fontWeight: '800' },
  heroChangeHint: { color: colors.textSecondary, fontSize: 11, fontWeight: '600' },
  heroPill: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    marginHorizontal: spacing.md,
    marginBottom: spacing.md,
    paddingVertical: 8,
    borderRadius: radius.pill,
    borderWidth: 1,
  },
  heroPillText: { fontSize: 13, fontWeight: '800' },
  alert: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    gap: spacing.sm,
    marginTop: spacing.md,
    padding: spacing.md,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: withAlpha(colors.danger, 0.5),
    backgroundColor: withAlpha(colors.danger, 0.1),
  },
  alertText: { flex: 1, color: colors.text, fontSize: 13, lineHeight: 18 },
  strip: { flexDirection: 'row', gap: spacing.sm, marginTop: spacing.md },
  stripCell: {
    flex: 1,
    padding: spacing.md,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: withAlpha('#151E32', 0.85),
  },
  stripHeader: { flexDirection: 'row', alignItems: 'center', gap: 4 },
  stripLabel: { color: colors.textSecondary, fontSize: 11, fontWeight: '700' },
  stripValue: { fontSize: 24, fontWeight: '800', marginTop: 4 },
  stripUnit: { color: colors.textSecondary, fontSize: 11, fontWeight: '600' },
  section: { marginTop: spacing.lg },
  trendTag: { color: colors.primary, fontSize: 12, fontWeight: '700' },
  horizonRow: { flexDirection: 'row', gap: spacing.sm, marginTop: spacing.md },
  horizonCard: {
    flex: 1,
    alignItems: 'center',
    paddingVertical: spacing.sm,
    borderRadius: radius.md,
    borderWidth: 1,
  },
  horizonLabel: { color: colors.text, fontSize: 11, fontWeight: '800' },
  horizonClock: { color: colors.textSecondary, fontSize: 10, fontWeight: '600', marginTop: 1 },
  horizonSpeed: { fontSize: 22, fontWeight: '900', marginTop: 4 },
  horizonUnit: { color: colors.textSecondary, fontSize: 10, fontWeight: '600' },
  gaugeCard: { alignItems: 'center' },
  gaugeCaption: { marginTop: -spacing.sm, textAlign: 'center' },
  divider: { height: 1, backgroundColor: colors.border, marginVertical: spacing.md },
  switchRow: { flexDirection: 'row', alignItems: 'center' },
  switchText: { flex: 1, marginHorizontal: spacing.md },
  switchLabel: { color: colors.text, fontSize: 14, fontWeight: '700' },
  switchHint: { color: colors.textMuted, fontSize: 11, marginTop: 2 },
  meta: { color: colors.textSecondary, fontSize: 12 },
  metaLine: { marginTop: spacing.xs },
  metaValue: { color: colors.text, fontWeight: '700' },
  explainButton: {
    flexDirection: 'row',
    alignItems: 'center',
    marginTop: spacing.lg,
    padding: spacing.lg,
    borderRadius: radius.lg,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    backgroundColor: withAlpha(colors.primary, 0.08),
  },
  explainText: { flex: 1, marginHorizontal: spacing.md },
  explainTitle: { color: colors.text, fontSize: 15, fontWeight: '800' },
  explainHint: { color: colors.textSecondary, fontSize: 12, marginTop: 2 },
});
