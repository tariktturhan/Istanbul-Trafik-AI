import { Pressable, ScrollView, StyleSheet, Text } from 'react-native';

import { CORRIDORS, type Corridor } from '../data/corridors';
import { colors, glow, radius, spacing, withAlpha } from '../theme';

export interface CorridorSelectorProps {
  selectedId: string;
  onSelect: (id: string) => void;
  corridors?: Corridor[];
  /** Single-line pills without the direction caption. */
  compact?: boolean;
}

export function CorridorSelector({ selectedId, onSelect, corridors = CORRIDORS, compact = false }: CorridorSelectorProps) {
  return (
    <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.row}>
      {corridors.map((corridor) => {
        const selected = corridor.id === selectedId;
        return (
          <Pressable
            key={corridor.id}
            onPress={() => onSelect(corridor.id)}
            style={[
              styles.chip,
              compact && styles.chipCompact,
              selected && styles.chipSelected,
              selected && glow(colors.primary, 0.45),
            ]}
            accessibilityRole="button"
            accessibilityState={{ selected }}
          >
            <Text style={[styles.name, selected && styles.nameSelected]} numberOfLines={1}>
              {compact ? shortName(corridor.name) : corridor.name}
            </Text>
            {compact ? null : <Text style={styles.direction}>{corridor.direction}</Text>}
          </Pressable>
        );
      })}
    </ScrollView>
  );
}

function shortName(name: string): string {
  return name.length > 16 ? `${name.slice(0, 14).trimEnd()}…` : name;
}

const styles = StyleSheet.create({
  row: { gap: spacing.sm, paddingVertical: 2, paddingRight: spacing.lg },
  chipCompact: { paddingVertical: 4, paddingHorizontal: 10, borderRadius: radius.pill },
  chip: {
    paddingVertical: 5,
    paddingHorizontal: spacing.md,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: colors.surface,
  },
  chipSelected: { borderColor: colors.primary, backgroundColor: withAlpha(colors.primary, 0.12) },
  name: { color: colors.textSecondary, fontSize: 12, fontWeight: '700' },
  nameSelected: { color: colors.primary },
  direction: { color: colors.textMuted, fontSize: 9, marginTop: 1 },
});
