import { Pressable, StyleSheet, Text, View, type StyleProp, type ViewStyle } from 'react-native';

import { colors, glow, radius, spacing, withAlpha } from '../theme';

export interface SegmentedTab<K extends string> {
  key: K;
  label: string;
}

export interface SegmentedTabsProps<K extends string> {
  tabs: ReadonlyArray<SegmentedTab<K>>;
  value: K;
  onChange: (key: K) => void;
  style?: StyleProp<ViewStyle>;
}

/** Full-width pill segment control; the active tab is a glowing cyan pill. */
export function SegmentedTabs<K extends string>({ tabs, value, onChange, style }: SegmentedTabsProps<K>) {
  return (
    <View style={[styles.track, style]} accessibilityRole="tablist">
      {tabs.map((tab) => {
        const active = tab.key === value;
        return (
          <Pressable
            key={tab.key}
            onPress={() => onChange(tab.key)}
            style={[styles.item, active && styles.itemActive, active && glow(colors.primary, 0.45)]}
            accessibilityRole="tab"
            accessibilityState={{ selected: active }}
          >
            <Text style={[styles.text, active && styles.textActive]} numberOfLines={1}>
              {tab.label}
            </Text>
          </Pressable>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  track: {
    flexDirection: 'row',
    padding: 3,
    borderRadius: radius.pill,
    backgroundColor: withAlpha('#151E32', 0.9),
    borderWidth: 1,
    borderColor: colors.border,
  },
  item: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 7,
    paddingHorizontal: spacing.xs,
    borderRadius: radius.pill,
  },
  itemActive: { backgroundColor: withAlpha(colors.primary, 0.2), borderWidth: 1, borderColor: withAlpha(colors.primary, 0.6) },
  text: { color: colors.textSecondary, fontSize: 13, fontWeight: '700' },
  textActive: { color: colors.primary },
});
