import { WifiOff } from 'lucide-react-native';
import { StyleSheet, Text, View } from 'react-native';
import Animated, { FadeInDown, FadeOutUp } from 'react-native-reanimated';

import { colors, radius, spacing, withAlpha } from '../theme';

export interface OfflineBannerProps {
  visible: boolean;
  message?: string;
  /** Concrete failure reason (e.g. "HTTP 503: prediction model unavailable"). */
  reason?: string;
}

export function OfflineBanner({
  visible,
  message = 'Canlı veri alınamadı — örnek veriler gösteriliyor.',
  reason,
}: OfflineBannerProps) {
  if (!visible) return null;
  return (
    <Animated.View entering={FadeInDown.duration(300)} exiting={FadeOutUp.duration(200)} style={styles.banner}>
      <WifiOff size={16} color={colors.warning} />
      <View style={styles.textWrap}>
        <Text style={styles.text}>{message}</Text>
        {reason ? (
          <Text style={styles.reason} numberOfLines={3}>
            {reason}
          </Text>
        ) : null}
      </View>
    </Animated.View>
  );
}

const styles = StyleSheet.create({
  banner: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: spacing.sm,
    paddingHorizontal: spacing.md,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: withAlpha(colors.warning, 0.4),
    backgroundColor: withAlpha(colors.warning, 0.1),
    marginBottom: spacing.md,
  },
  textWrap: { flex: 1, marginLeft: spacing.sm },
  text: { color: colors.warning, fontSize: 12, fontWeight: '600' },
  reason: { color: colors.textSecondary, fontSize: 11, marginTop: 2 },
});
