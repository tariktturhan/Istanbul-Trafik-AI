import { Pressable, StyleSheet, Text, View } from 'react-native';

import type { GpsPermission } from '../hooks/useCorridorGps';
import type { GpsMotionStatus } from '../services/locationService';
import { colors, radius, spacing, withAlpha } from '../theme';
import { SpeedStepper } from './SpeedStepper';

export interface GpsSpeedControlProps {
  gpsAuto: boolean;
  onGpsAutoChange: (enabled: boolean) => void;
  status: GpsMotionStatus;
  gpsSpeedKmh: number;
  permission: GpsPermission;
  error: string | null;
  speed: number;
  onSpeedChange: (speed: number) => void;
}

export function GpsSpeedControl({
  gpsAuto,
  onGpsAutoChange,
  status,
  gpsSpeedKmh,
  permission,
  error,
  speed,
  onSpeedChange,
}: GpsSpeedControlProps) {
  const linked = gpsAuto && status === 'GPS_ACTIVE_ON_CORRIDOR' && permission === 'granted';

  return (
    <View>
      <View style={styles.modes}>
        <ModeButton label="GPS Otomatik" selected={gpsAuto} onPress={() => onGpsAutoChange(true)} />
        <ModeButton label="Manuel Simülasyon" selected={!gpsAuto} onPress={() => onGpsAutoChange(false)} />
      </View>

      {gpsAuto ? (
        <Text style={[styles.badge, linked ? styles.badgeLive : styles.badgeIdle]}>
          {linked ? `🟢 GPS Bağlı (${gpsSpeedKmh} km/sa)` : '🟡 GPS Beklemede (Manuel mod aktif)'}
        </Text>
      ) : null}
      {gpsAuto && error ? <Text style={styles.error}>{error}</Text> : null}

      <SpeedStepper
        value={linked ? gpsSpeedKmh : speed}
        onChange={onSpeedChange}
        disabled={linked}
        hint={
          linked
            ? 'Koridor üzerindeki GPS hızı tahmin modeline iletiliyor.'
            : gpsAuto
              ? 'Koridordan uzaktasınız ya da hızınız 5 km/sa altında. Hızı elle ayarlayabilirsiniz.'
              : 'Simülasyon hızı. GPS Otomatik ile koridordaki gerçek hız kullanılır.'
        }
      />
    </View>
  );
}

function ModeButton({ label, selected, onPress }: { label: string; selected: boolean; onPress: () => void }) {
  return (
    <Pressable
      onPress={onPress}
      style={[styles.mode, selected && styles.modeSelected]}
      accessibilityRole="button"
      accessibilityState={{ selected }}
    >
      <Text style={[styles.modeLabel, selected && styles.modeLabelSelected]}>{label}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  modes: { flexDirection: 'row', gap: spacing.sm, marginBottom: spacing.sm },
  mode: {
    flex: 1,
    alignItems: 'center',
    paddingVertical: spacing.sm,
    paddingHorizontal: spacing.sm,
    borderRadius: radius.pill,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: colors.surfaceElevated,
  },
  modeSelected: {
    borderColor: colors.borderStrong,
    backgroundColor: withAlpha(colors.primary, 0.16),
  },
  modeLabel: { color: colors.textSecondary, fontSize: 12, fontWeight: '700', textAlign: 'center' },
  modeLabelSelected: { color: colors.text },
  badge: { fontSize: 13, fontWeight: '700', marginBottom: spacing.sm },
  badgeLive: { color: colors.success },
  badgeIdle: { color: colors.warning },
  error: { color: colors.textMuted, fontSize: 11, marginTop: -4, marginBottom: spacing.sm },
});
