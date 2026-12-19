import { ArrowRight, Info } from 'lucide-react-native';
import { ActivityIndicator, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import Animated, { FadeInDown } from 'react-native-reanimated';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { AIInsightCard } from '../components/AIInsightCard';
import { GlassCard } from '../components/GlassCard';
import { IsometricLayers } from '../components/IsometricLayers';
import { OfflineBanner } from '../components/OfflineBanner';
import { ScreenHeader } from '../components/ScreenHeader';
import { ShapImpactList } from '../components/ShapImpactList';
import { useApp } from '../context/AppContext';
import { useExplanation } from '../hooks/useTrafficData';
import type { RootScreenProps } from '../navigation/types';
import { colors, impactColor, radius, spacing, typography, withAlpha } from '../theme';
import { formatSigned } from '../utils/format';

export function ExplanationScreen({ navigation }: RootScreenProps<'Explanation'>) {
  const insets = useSafeAreaInsets();
  const { corridor } = useApp();
  const { data, loading, error, reload } = useExplanation(5);
  const explanation = data?.data;
  const delta = explanation ? explanation.predicted_speed - explanation.base_value : 0;
  const deltaColor = impactColor(delta >= 0 ? 'increase' : 'decrease');

  return (
    <View style={[styles.root, { paddingTop: insets.top }]}>
      <View style={styles.header}>
        <ScreenHeader
          title="Bu Tahminin Nedenleri"
          subtitle={`${corridor.name} · ${corridor.direction} · +1 saat`}
          onBack={() => navigation.goBack()}
          backLabel="Kapat"
          alignLeft
        />
      </View>

      <ScrollView contentContainerStyle={[styles.content, { paddingBottom: insets.bottom + spacing.xxl }]}>
        <OfflineBanner visible={data?.source === 'fallback'} reason={data?.error} />
        {error ? <OfflineBanner visible message={error} /> : null}

        {!explanation ? (
          <View style={styles.loading}>
            {loading ? (
              <>
                <ActivityIndicator color={colors.primary} size="large" />
                <Text style={[typography.caption, styles.loadingText]}>SHAP değerleri hesaplanıyor…</Text>
              </>
            ) : (
              <Pressable style={styles.retry} onPress={() => void reload()} accessibilityRole="button">
                <Text style={styles.retryText}>Tekrar dene</Text>
              </Pressable>
            )}
          </View>
        ) : (
          <>
            <IsometricLayers modelName={explanation.model_name} />

            <Animated.View entering={FadeInDown.delay(150).duration(400)} style={styles.summaryRow}>
              <View style={styles.summaryBlock}>
                <Text style={styles.summaryLabel}>Ortalama beklenti</Text>
                <Text style={styles.summaryValue}>
                  {explanation.base_value.toFixed(1)}
                  <Text style={styles.unit}> km/sa</Text>
                </Text>
              </View>
              <View style={[styles.deltaWrap, { backgroundColor: withAlpha(deltaColor, 0.12) }]}>
                <ArrowRight size={14} color={deltaColor} />
                <Text style={[styles.delta, { color: deltaColor }]}>{formatSigned(delta)}</Text>
              </View>
              <View style={[styles.summaryBlock, styles.summaryRight]}>
                <Text style={styles.summaryLabel}>Tahmin</Text>
                <Text style={[styles.summaryValue, { color: colors.primary }]}>
                  {explanation.predicted_speed.toFixed(1)}
                  <Text style={styles.unit}> km/sa</Text>
                </Text>
              </View>
            </Animated.View>

            <GlassCard title="En Etkili Faktörler" style={styles.section}>
              <ShapImpactList factors={explanation.top_factors} />
            </GlassCard>

            <AIInsightCard style={styles.section} text={explanation.summary_text} caption={explanation.model_name} />

            <View style={styles.footnote}>
              <Info size={14} color={colors.textMuted} />
              <Text style={styles.footnoteText}>
                Değerler {explanation.model_name} modelinin SHAP katkılarıdır (km/sa). Ortalama beklentiye tüm
                katkılar eklendiğinde tahmin elde edilir.
              </Text>
            </View>
          </>
        )}
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.background },
  header: { paddingHorizontal: spacing.lg, paddingTop: spacing.sm, paddingBottom: spacing.xs },
  content: { padding: spacing.lg, paddingTop: spacing.sm },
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
  summaryRow: {
    flexDirection: 'row',
    alignItems: 'center',
    marginTop: spacing.md,
    padding: spacing.md,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: colors.surface,
  },
  summaryBlock: { flex: 1 },
  summaryRight: { alignItems: 'flex-end' },
  summaryLabel: { color: colors.textSecondary, fontSize: 11, fontWeight: '700' },
  summaryValue: { color: colors.text, fontSize: 22, fontWeight: '800', marginTop: 2 },
  unit: { fontSize: 12, color: colors.textSecondary, fontWeight: '600' },
  deltaWrap: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    paddingVertical: 4,
    paddingHorizontal: spacing.sm,
    borderRadius: radius.pill,
  },
  delta: { fontSize: 13, fontWeight: '800' },
  section: { marginTop: spacing.lg },
  footnote: { flexDirection: 'row', gap: spacing.sm, marginTop: spacing.lg },
  footnoteText: { flex: 1, color: colors.textMuted, fontSize: 11, lineHeight: 16 },
});
