import type { MapStyleElement } from 'react-native-maps';

/** Google Maps night style tuned to the app palette (used with PROVIDER_GOOGLE). */
export const darkMapStyle: MapStyleElement[] = [
  { elementType: 'geometry', stylers: [{ color: '#0B111E' }] },
  { elementType: 'labels.text.fill', stylers: [{ color: '#8E9AA8' }] },
  { elementType: 'labels.text.stroke', stylers: [{ color: '#0B111E' }] },
  { featureType: 'administrative', elementType: 'geometry', stylers: [{ color: '#1C2742' }] },
  { featureType: 'administrative.locality', elementType: 'labels.text.fill', stylers: [{ color: '#B8C4D2' }] },
  { featureType: 'poi', stylers: [{ visibility: 'off' }] },
  { featureType: 'transit', stylers: [{ visibility: 'off' }] },
  { featureType: 'road', elementType: 'geometry', stylers: [{ color: '#18233A' }] },
  { featureType: 'road', elementType: 'geometry.stroke', stylers: [{ color: '#0B111E' }] },
  { featureType: 'road', elementType: 'labels.icon', stylers: [{ visibility: 'off' }] },
  { featureType: 'road.highway', elementType: 'geometry', stylers: [{ color: '#22314F' }] },
  { featureType: 'road.highway', elementType: 'labels.text.fill', stylers: [{ color: '#6FA8C9' }] },
  { featureType: 'water', elementType: 'geometry', stylers: [{ color: '#06223A' }] },
  { featureType: 'water', elementType: 'labels.text.fill', stylers: [{ color: '#2C6E8F' }] },
  { featureType: 'landscape.natural', elementType: 'geometry', stylers: [{ color: '#0E1626' }] },
];
