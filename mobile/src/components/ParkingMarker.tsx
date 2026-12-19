import { StyleSheet, Text, View } from 'react-native';

import { colors, congestionColor, withAlpha } from '../theme';

export interface ParkingMarkerProps {
  /** Occupancy percentage 0–100. */
  occupancy: number;
}

/** Custom map marker: "P" pin with an occupancy badge coloured like congestion. */
export function ParkingMarker({ occupancy }: ParkingMarkerProps) {
  const color = congestionColor(occupancy);
  return (
    <View style={styles.wrap}>
      <View style={[styles.pin, { borderColor: color, shadowColor: color }]}>
        <Text style={[styles.p, { color }]}>P</Text>
      </View>
      <View style={[styles.badge, { backgroundColor: color }]}>
        <Text style={styles.badgeText}>%{Math.round(occupancy)}</Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  wrap: { alignItems: 'center', padding: 4 },
  pin: {
    width: 30,
    height: 30,
    borderRadius: 15,
    borderWidth: 2,
    backgroundColor: withAlpha('#0B111E', 0.9),
    alignItems: 'center',
    justifyContent: 'center',
    shadowOpacity: 0.8,
    shadowRadius: 6,
    shadowOffset: { width: 0, height: 0 },
  },
  p: { fontSize: 15, fontWeight: '900' },
  badge: { marginTop: -6, paddingHorizontal: 5, paddingVertical: 1, borderRadius: 6 },
  badgeText: { color: colors.background, fontSize: 10, fontWeight: '800' },
});
