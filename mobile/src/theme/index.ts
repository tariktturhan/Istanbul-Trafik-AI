import { DarkTheme, type Theme } from '@react-navigation/native';
import type { TextStyle, ViewStyle } from 'react-native';

import { colors, withAlpha } from './colors';

export * from './colors';
export { darkMapStyle } from './mapStyle';

export const spacing = { xs: 4, sm: 8, md: 12, lg: 16, xl: 24, xxl: 32 } as const;

export const radius = { sm: 8, md: 14, lg: 20, xl: 28, pill: 999 } as const;

export const typography = {
  hero: { fontSize: 34, fontWeight: '800', color: colors.text, letterSpacing: 0.5 },
  title: { fontSize: 22, fontWeight: '700', color: colors.text },
  subtitle: { fontSize: 16, fontWeight: '600', color: colors.text },
  body: { fontSize: 14, fontWeight: '400', color: colors.text },
  caption: { fontSize: 12, fontWeight: '500', color: colors.textSecondary },
  overline: {
    fontSize: 11,
    fontWeight: '700',
    color: colors.textSecondary,
    letterSpacing: 1.2,
    textTransform: 'uppercase',
  },
} satisfies Record<string, TextStyle>;

/** Neon glow (iOS shadow + Android elevation fallback). */
export function glow(color: string = colors.primary, intensity = 0.6): ViewStyle {
  return {
    shadowColor: color,
    shadowOpacity: intensity,
    shadowRadius: 12,
    shadowOffset: { width: 0, height: 0 },
    elevation: 8,
  };
}

export const cardStyle: ViewStyle = {
  backgroundColor: colors.surface,
  borderRadius: radius.lg,
  borderWidth: 1,
  borderColor: colors.border,
  padding: spacing.lg,
};

/** Bottom tab bar; screens that hide it (turn-by-turn navigation) restore this exact style. */
export const tabBarStyle: ViewStyle = {
  backgroundColor: colors.surface,
  borderTopColor: colors.border,
  borderTopWidth: 1,
};

export const navigationTheme: Theme = {
  ...DarkTheme,
  dark: true,
  colors: {
    ...DarkTheme.colors,
    primary: colors.primary,
    background: colors.background,
    card: colors.surface,
    text: colors.text,
    border: withAlpha(colors.primary, 0.12),
    notification: colors.danger,
  },
};
