import type { ReactNode } from 'react';
import { StyleSheet, Text, View, type StyleProp, type ViewStyle } from 'react-native';

import { cardStyle, glow, spacing, typography, withAlpha } from '../theme';

export interface GlassCardProps {
  children: ReactNode;
  title?: string;
  right?: ReactNode;
  glowColor?: string;
  style?: StyleProp<ViewStyle>;
}

export function GlassCard({ children, title, right, glowColor, style }: GlassCardProps) {
  return (
    <View
      style={[
        cardStyle,
        glowColor ? [glow(glowColor, 0.35), { borderColor: withAlpha(glowColor, 0.45) }] : null,
        style,
      ]}
    >
      {title || right ? (
        <View style={styles.header}>
          {title ? <Text style={typography.overline}>{title}</Text> : <View />}
          {right}
        </View>
      ) : null}
      {children}
    </View>
  );
}

const styles = StyleSheet.create({
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: spacing.md,
  },
});
