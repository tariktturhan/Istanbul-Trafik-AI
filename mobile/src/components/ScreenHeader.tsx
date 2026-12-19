import { ArrowLeft } from 'lucide-react-native';
import type { ReactNode } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, spacing } from '../theme';

export interface ScreenHeaderProps {
  title: string;
  subtitle?: string;
  onBack?: () => void;
  backLabel?: string;
  right?: ReactNode;
  /** Left-aligned title next to the back button instead of centred. */
  alignLeft?: boolean;
}

const SIDE = 40;

/** `←` back button, title (+ optional subtitle) and an optional right action. */
export function ScreenHeader({ title, subtitle, onBack, backLabel = 'Geri', right, alignLeft = false }: ScreenHeaderProps) {
  return (
    <View style={styles.row}>
      <View style={styles.side}>
        {onBack ? (
          <Pressable
            onPress={onBack}
            hitSlop={12}
            style={styles.back}
            accessibilityRole="button"
            accessibilityLabel={backLabel}
          >
            <ArrowLeft size={20} color={colors.text} />
          </Pressable>
        ) : null}
      </View>
      <View style={[styles.titles, alignLeft && styles.titlesLeft]}>
        <Text style={styles.title} numberOfLines={1}>
          {title}
        </Text>
        {subtitle ? (
          <Text style={styles.subtitle} numberOfLines={1}>
            {subtitle}
          </Text>
        ) : null}
      </View>
      <View style={[styles.side, styles.sideRight]}>{right}</View>
    </View>
  );
}

const styles = StyleSheet.create({
  row: { flexDirection: 'row', alignItems: 'center', minHeight: 48 },
  side: { width: SIDE, justifyContent: 'center' },
  sideRight: { alignItems: 'flex-end' },
  back: { width: 36, height: 36, alignItems: 'center', justifyContent: 'center', marginLeft: -6 },
  titles: { flex: 1, alignItems: 'center', paddingHorizontal: spacing.xs },
  titlesLeft: { alignItems: 'flex-start' },
  title: { color: colors.text, fontSize: 18, fontWeight: '800' },
  subtitle: { color: colors.textSecondary, fontSize: 12, fontWeight: '600', marginTop: 1 },
});
