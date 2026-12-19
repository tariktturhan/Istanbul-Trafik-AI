import { useState } from 'react';
import { ActivityIndicator, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';

import type { PlaceHit } from '../types/api';
import { colors, radius, spacing, typography, withAlpha } from '../theme';

export type SearchField = 'origin' | 'destination';

interface RouteSearchBarProps {
  originText: string;
  destinationText: string;
  originHint?: string;
  /** Tapping the GPS hint under "Nereden?" re-runs the location fix. */
  onPressOriginHint?: () => void;
  onChangeOrigin: (value: string) => void;
  onChangeDestination: (value: string) => void;
  onFocusField: (field: SearchField) => void;
  activeField: SearchField | null;
  suggestions: PlaceHit[];
  searching: boolean;
  searchError?: string | null;
  onPick: (place: PlaceHit) => void;
}

export function RouteSearchBar({
  originText,
  destinationText,
  originHint,
  onPressOriginHint,
  onChangeOrigin,
  onChangeDestination,
  onFocusField,
  activeField,
  suggestions,
  searching,
  searchError,
  onPick,
}: RouteSearchBarProps) {
  const [focused, setFocused] = useState<SearchField | null>(null);
  const showList = activeField != null && (searching || suggestions.length > 0 || !!searchError);

  return (
    <View style={styles.card}>
      <Field
        dot={colors.primary}
        value={originText}
        placeholder="Nereden? (Varsayılan: Mevcut GPS Konumu)"
        hint={originHint}
        onPressHint={onPressOriginHint}
        active={focused === 'origin'}
        onChangeText={onChangeOrigin}
        onFocus={() => {
          setFocused('origin');
          onFocusField('origin');
        }}
      />
      <View style={styles.divider} />
      <Field
        dot={colors.danger}
        value={destinationText}
        placeholder="Nereye? (Örn: Ataşehir Dozze, Kadıköy, Maslak...)"
        active={focused === 'destination'}
        onChangeText={onChangeDestination}
        onFocus={() => {
          setFocused('destination');
          onFocusField('destination');
        }}
      />
      {showList ? (
        <ScrollView style={styles.list} keyboardShouldPersistTaps="handled" nestedScrollEnabled>
          {searching ? <ActivityIndicator color={colors.primary} style={styles.spinner} /> : null}
          {suggestions.map((place) => (
            <Pressable
              key={`${place.lat},${place.lon},${place.label}`}
              onPress={() => onPick(place)}
              style={styles.hit}
              accessibilityRole="button"
            >
              <Text style={styles.hitName} numberOfLines={1}>
                {place.name}
              </Text>
              <Text style={styles.hitLabel} numberOfLines={1}>
                {place.label}
              </Text>
            </Pressable>
          ))}
          {!searching && suggestions.length === 0 && searchError ? (
            <Text style={styles.empty}>{searchError}</Text>
          ) : null}
        </ScrollView>
      ) : (
        <Text style={styles.tapHint}>Haritaya dokunarak veya basılı tutarak hedef seçin.</Text>
      )}
    </View>
  );
}

function Field({
  dot,
  value,
  placeholder,
  hint,
  onPressHint,
  active,
  onChangeText,
  onFocus,
}: {
  dot: string;
  value: string;
  placeholder: string;
  hint?: string;
  onPressHint?: () => void;
  active: boolean;
  onChangeText: (value: string) => void;
  onFocus: () => void;
}) {
  return (
    <View style={styles.field}>
      <View style={[styles.dot, { backgroundColor: dot }, active && styles.dotActive]} />
      <View style={styles.fieldBody}>
        <TextInput
          value={value}
          onChangeText={onChangeText}
          onFocus={onFocus}
          placeholder={placeholder}
          placeholderTextColor={colors.textMuted}
          style={styles.input}
          autoCorrect={false}
          autoCapitalize="sentences"
          returnKeyType="search"
          selectionColor={colors.primary}
        />
        {hint && onPressHint ? (
          <Pressable onPress={onPressHint} hitSlop={8} accessibilityRole="button" accessibilityLabel="GPS konumunu yenile">
            <Text style={styles.hint}>{hint}</Text>
          </Pressable>
        ) : hint ? (
          <Text style={styles.hint}>{hint}</Text>
        ) : null}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: withAlpha('#0B111E', 0.94),
    borderRadius: radius.lg,
    borderWidth: 1,
    borderColor: colors.border,
    paddingHorizontal: spacing.md,
    paddingTop: spacing.sm,
    paddingBottom: spacing.sm,
  },
  field: { flexDirection: 'row', alignItems: 'center', minHeight: 40 },
  fieldBody: { flex: 1 },
  dot: { width: 8, height: 8, borderRadius: 4, marginRight: spacing.sm },
  dotActive: { width: 10, height: 10, borderRadius: 5 },
  input: { color: colors.text, fontSize: 14, fontWeight: '600', paddingVertical: 6 },
  hint: { ...typography.caption, marginTop: -2, marginBottom: 4 },
  divider: { height: 1, backgroundColor: colors.border, marginLeft: spacing.lg },
  list: { maxHeight: 180, marginTop: spacing.xs, borderTopWidth: 1, borderTopColor: colors.border },
  spinner: { marginVertical: spacing.sm },
  hit: { paddingVertical: spacing.sm, borderBottomWidth: 1, borderBottomColor: withAlpha(colors.primary, 0.08) },
  hitName: { color: colors.text, fontSize: 14, fontWeight: '700' },
  hitLabel: { ...typography.caption, marginTop: 2 },
  empty: { ...typography.caption, paddingVertical: spacing.sm },
  tapHint: { ...typography.caption, marginTop: 2, marginBottom: 2, marginLeft: spacing.lg },
});
