import { ChevronRight } from 'lucide-react-native';
import { Pressable, StyleSheet, Text, View, type StyleProp, type ViewStyle } from 'react-native';
import Animated, { FadeInUp } from 'react-native-reanimated';

import { colors, glow, radius, spacing, withAlpha } from '../theme';

export interface AIInsightCardProps {
  text: string;
  title?: string;
  caption?: string;
  actionLabel?: string;
  onAction?: () => void;
  style?: StyleProp<ViewStyle>;
}

/** Glass card with a glowing "AI" badge that narrates a forecast or SHAP result in plain Turkish. */
export function AIInsightCard({ text, title = 'AI Açıklaması', caption, actionLabel, onAction, style }: AIInsightCardProps) {
  return (
    <Animated.View entering={FadeInUp.delay(200).duration(500)} style={[styles.card, style]}>
      <View style={styles.row}>
        <View style={[styles.badge, glow(colors.primary, 0.8)]}>
          <Text style={styles.badgeText}>AI</Text>
        </View>
        <View style={styles.body}>
          <View style={styles.titleRow}>
            <Text style={styles.title}>{title}</Text>
            {caption ? <Text style={styles.caption}>{caption}</Text> : null}
          </View>
          <Text style={styles.text}>{text}</Text>
        </View>
      </View>
      {actionLabel && onAction ? (
        <Pressable onPress={onAction} style={styles.action} accessibilityRole="button">
          <Text style={styles.actionText}>{actionLabel}</Text>
          <ChevronRight size={16} color={colors.primary} />
        </Pressable>
      ) : null}
    </Animated.View>
  );
}

const styles = StyleSheet.create({
  card: {
    padding: spacing.lg,
    borderRadius: radius.lg,
    borderWidth: 1,
    borderColor: withAlpha(colors.primary, 0.35),
    backgroundColor: withAlpha(colors.primary, 0.06),
  },
  row: { flexDirection: 'row', alignItems: 'flex-start' },
  badge: {
    width: 40,
    height: 40,
    borderRadius: 20,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1.5,
    borderColor: colors.primary,
    backgroundColor: withAlpha('#2563EB', 0.35),
    marginRight: spacing.md,
  },
  badgeText: { color: colors.text, fontSize: 14, fontWeight: '900', letterSpacing: 0.5 },
  body: { flex: 1 },
  titleRow: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginBottom: 4 },
  title: { color: colors.primary, fontSize: 13, fontWeight: '800' },
  caption: { color: colors.textMuted, fontSize: 10, fontWeight: '700' },
  text: { color: colors.text, fontSize: 13, lineHeight: 19 },
  action: {
    flexDirection: 'row',
    alignItems: 'center',
    alignSelf: 'flex-end',
    marginTop: spacing.sm,
    gap: 2,
  },
  actionText: { color: colors.primary, fontSize: 12, fontWeight: '800' },
});
