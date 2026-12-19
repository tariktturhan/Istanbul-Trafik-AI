/**
 * Offline fallback payloads (storyboard values). Shapes are identical to the
 * live API so screens render the same way when the backend is unreachable.
 */
import type {
  BenchmarkSummaryResponse,
  HorizonPrediction,
  ParkingLiveResponse,
  PredictionResponse,
  XAIExplainResponse,
} from '../types/api';

const FALLBACK_REFERENCE_SPEED = 75;
/** Storyboard ratios relative to the current speed (34 → 24 / 31 / 46 km/h). */
const HORIZON_RATIOS: ReadonlyArray<[string, number]> = [
  ['1h', 24 / 34],
  ['3h', 31 / 34],
  ['6h', 46 / 34],
];

function congestion(speed: number, reference: number): number {
  return Math.round(Math.min(1, Math.max(0, 1 - speed / reference)) * 1000) / 10;
}

export function statusLabel(congestionPct: number): string {
  if (congestionPct < 25) return 'Akıcı Trafik';
  if (congestionPct < 50) return 'Orta Yoğunluk';
  if (congestionPct < 75) return 'Yoğun Trafik';
  return 'Çok Yoğun Trafik';
}

export function mockPrediction(locationId: string, currentSpeed: number): PredictionResponse {
  const predictions: HorizonPrediction[] = HORIZON_RATIOS.map(([horizon, ratio]) => {
    const speed = Math.round(currentSpeed * ratio * 10) / 10;
    const pct = congestion(speed, FALLBACK_REFERENCE_SPEED);
    return { horizon, predicted_speed: speed, congestion_index: pct, status: statusLabel(pct) };
  });
  return {
    location_id: locationId,
    timestamp: new Date().toISOString(),
    current_speed: currentSpeed,
    reference_speed: FALLBACK_REFERENCE_SPEED,
    predictions,
    trend: 'improving',
    model_name: 'Örnek Veri',
    history_coverage: 0,
  };
}

export function mockExplanation(locationId: string): XAIExplainResponse {
  return {
    location_id: locationId,
    base_value: 32.5,
    predicted_speed: 24.1,
    top_factors: [
      { factor: 'Yoğun Saat', impact: -8.1, direction: 'decrease' },
      { factor: 'Son 1 Saat Hız', impact: -6.4, direction: 'decrease' },
      { factor: 'Yağış Miktarı', impact: -3.2, direction: 'decrease' },
      { factor: 'Cuma Günü', impact: -2.7, direction: 'decrease' },
      { factor: 'Sıcaklık', impact: 0.8, direction: 'increase' },
    ],
    summary_text:
      'Son bir saatte hız belirgin şekilde düştü. Ayrıca yoğun saat ve yağış miktarı etkili oldu.',
    model_name: 'Örnek Veri',
  };
}

export function mockBenchmark(): BenchmarkSummaryResponse {
  return {
    mae_scores: { Persistence: 6.82, RF: 4.91, XGBoost: 4.27, LSTM: 4.58 },
    best_model: 'XGBoost',
    radar_metrics: [
      { category: 'Genel', RF: 28.0, XGBoost: 37.4, LSTM: 32.8 },
      { category: 'Yoğun Saat', RF: 31.5, XGBoost: 41.2, LSTM: 36.9 },
      { category: 'Yağışlı Hava', RF: 22.4, XGBoost: 34.8, LSTM: 27.1 },
      { category: 'Hafta Sonu', RF: 25.9, XGBoost: 30.3, LSTM: 33.6 },
      { category: 'Sakin Saat', RF: 19.7, XGBoost: 24.5, LSTM: 21.2 },
    ],
    radar_metric: 'skill',
    split: 'test',
    variant: 'full',
    weather_gain_pct: { Persistence: 0, RF: 3.1, XGBoost: 4.6, LSTM: 2.4 },
    updated_at: null,
  };
}

const MOCK_PARKING: ReadonlyArray<[number, string, string, number, number, number]> = [
  [9001, 'Kadıköy Rıhtım Katlı Otoparkı', 'KADIKÖY', 40.9923, 29.023, 450],
  [9002, 'Beşiktaş Barbaros Otoparkı', 'BEŞİKTAŞ', 41.043, 29.007, 300],
  [9003, 'Taksim Gümüşsuyu Otoparkı', 'BEYOĞLU', 41.0369, 28.9897, 250],
  [9004, 'Üsküdar Doğancılar Otoparkı', 'ÜSKÜDAR', 41.0247, 29.0153, 180],
  [9006, 'Mecidiyeköy Katlı Otoparkı', 'ŞİŞLİ', 41.067, 28.994, 400],
  [9007, 'Saraçhane Katlı Otoparkı', 'FATİH', 41.0136, 28.954, 500],
  [9009, 'Ataşehir Bulvar Otoparkı', 'ATAŞEHİR', 40.9923, 29.1244, 220],
];

export function mockParking(): ParkingLiveResponse {
  const now = new Date().toISOString();
  const facilities = MOCK_PARKING.map(([park_id, name, district, latitude, longitude, capacity], i) => {
    const occupancy = [0.92, 0.64, 0.81, 0.35, 0.73, 0.55, 0.28][i] ?? 0.5;
    const empty = Math.round(capacity * (1 - occupancy));
    return {
      park_id,
      name,
      district,
      latitude,
      longitude,
      capacity,
      empty_capacity: empty,
      occupancy_rate: Math.round((1000 * (capacity - empty)) / capacity) / 10,
      updated_at: now,
    };
  });
  return { facilities, count: facilities.length, source: 'mock', updated_at: now };
}
