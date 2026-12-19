import type { LatLng } from 'react-native-maps';

export interface Corridor {
  /** Stable app id. */
  id: string;
  /**
   * `location_id` sent to the backend. Map this to the IBB sensor geohash of
   * the corridor's reference segment so the model can use its real history;
   * unknown ids still work (cold-start imputation, `history_coverage = 0`).
   */
  locationId: string;
  name: string;
  direction: string;
  /** Speed (km/h) used as "current" until a live traffic feed is connected. */
  defaultSpeed: number;
  path: LatLng[];
}

export const CORRIDORS: Corridor[] = [
  {
    id: 'd100-kartal-anadolu',
    locationId: 'd100-kartal-anadolu',
    name: 'D-100 Kartal',
    direction: 'Anadolu Yönü',
    defaultSpeed: 34,
    path: [
      { latitude: 40.9065, longitude: 29.19 },
      { latitude: 40.918, longitude: 29.159 },
      { latitude: 40.931, longitude: 29.132 },
      { latitude: 40.945, longitude: 29.11 },
      { latitude: 40.96, longitude: 29.09 },
    ],
  },
  {
    id: 'tem-mahmutbey-avrupa',
    locationId: 'tem-mahmutbey-avrupa',
    name: 'TEM Mahmutbey',
    direction: 'Avrupa Yönü',
    defaultSpeed: 42,
    path: [
      { latitude: 41.056, longitude: 28.815 },
      { latitude: 41.07, longitude: 28.865 },
      { latitude: 41.08, longitude: 28.92 },
      { latitude: 41.093, longitude: 28.98 },
    ],
  },
  {
    id: '15-temmuz-koprusu',
    locationId: '15-temmuz-koprusu',
    name: '15 Temmuz Şehitler Köprüsü',
    direction: 'Anadolu Yönü',
    defaultSpeed: 28,
    path: [
      { latitude: 41.0475, longitude: 29.024 },
      { latitude: 41.045, longitude: 29.034 },
      { latitude: 41.042, longitude: 29.044 },
    ],
  },
  {
    id: 'fsm-koprusu',
    locationId: 'fsm-koprusu',
    name: 'FSM Köprüsü',
    direction: 'Avrupa Yönü',
    defaultSpeed: 38,
    path: [
      { latitude: 41.093, longitude: 29.078 },
      { latitude: 41.0915, longitude: 29.061 },
      { latitude: 41.09, longitude: 29.045 },
    ],
  },
  {
    id: 'basin-ekspres',
    locationId: 'basin-ekspres',
    name: 'Basın Ekspres Yolu',
    direction: 'Kuzey Yönü',
    defaultSpeed: 47,
    path: [
      { latitude: 41.005, longitude: 28.83 },
      { latitude: 41.035, longitude: 28.815 },
      { latitude: 41.065, longitude: 28.805 },
    ],
  },
];

export const DEFAULT_CORRIDOR_ID = CORRIDORS[0].id;

export function getCorridor(id: string): Corridor {
  return CORRIDORS.find((c) => c.id === id) ?? CORRIDORS[0];
}

export function corridorLabel(corridor: Corridor): string {
  return `${corridor.name} - ${corridor.direction}`;
}
