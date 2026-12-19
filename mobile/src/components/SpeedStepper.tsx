import { Minus, Plus } from 'lucide-react-native';
import type { ReactNode } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, radius, spacing, withAlpha } from '../theme';

export interface SpeedStepperProps {
  value: number;
  onChange: (value: number) => void;
  step?: number;
  label?: string;
  hint?: string;
  /** GPS is feeding the speed; the +/- buttons do nothing. */
  disabled?: boolean;
}

export function SpeedStepper({
  value,
  onChange,
  step = 2,
  label = 'Anlık Ortalama Hız',
  hint = 'Canlı hız akışı bağlanana kadar elle ayarlanabilir.',
  disabled = false,
}: SpeedStepperProps) {
  return (
    <View style={[styles.container, disabled && styles.disabled]}>
      <View style={styles.textWrap}>
        <Text style={styles.label}>{label}</Text>
        <Text style={styles.hint}>{hint}</Text>
      </View>
      <View style={styles.controls}>
        <StepButton onPress={() => onChange(value - step)} label="Hızı azalt" disabled={disabled}>
          <Minus size={16} color={disabled ? colors.textMuted : colors.primary} />
        </StepButton>
        <Text style={styles.value}>
          {Math.round(value)}
          <Text style={styles.unit}> km/sa</Text>
        </Text>
        <StepButton onPress={() => onChange(value + step)} label="Hızı artır" disabled={disabled}>
          <Plus size={16} color={disabled ? colors.textMuted : colors.primary} />
        </StepButton>
      </View>
    </View>
  );
}

function StepButton({
  onPress,
  label,
  disabled,
  children,
}: {
  onPress: () => void;
  label: string;
  disabled?: boolean;
  children: ReactNode;
}) {
  return (
    <Pressable
      onPress={onPress}
      disabled={disabled}
      hitSlop={8}
      style={({ pressed }) => [styles.button, pressed && !disabled && styles.buttonPressed, disabled && styles.buttonDisabled]}
      accessibilityRole="button"
      accessibilityLabel={label}
      accessibilityState={{ disabled: Boolean(disabled) }}
    >
      {children}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  container: { flexDirection: 'row', alignItems: 'center' },
  textWrap: { flex: 1, marginRight: spacing.md },
  label: { color: colors.text, fontSize: 14, fontWeight: '700' },
  hint: { color: colors.textMuted, fontSize: 11, marginTop: 2 },
  controls: { flexDirection: 'row', alignItems: 'center' },
  button: {
    width: 32,
    height: 32,
    borderRadius: radius.sm,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
    borderColor: colors.borderStrong,
    backgroundColor: withAlpha(colors.primary, 0.08),
  },
  buttonPressed: { backgroundColor: withAlpha(colors.primary, 0.25) },
  buttonDisabled: { opacity: 0.45 },
  disabled: { opacity: 0.85 },
  value: { minWidth: 76, textAlign: 'center', color: colors.text, fontSize: 18, fontWeight: '800' },
  unit: { fontSize: 11, color: colors.textSecondary, fontWeight: '600' },
});
