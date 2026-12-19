import { useApp } from '../context/AppContext';
import {
  getBenchmarkMetrics,
  getLiveParking,
  getPrediction,
  getXAIExplanation,
  type ApiResult,
} from '../services/api';
import { toWeatherOverride } from '../services/weather';
import type {
  BenchmarkSummaryResponse,
  ParkingLiveResponse,
  PredictionResponse,
  RadarMetricName,
  XAIExplainResponse,
} from '../types/api';
import { useAsync, type AsyncState } from './useAsync';

/** Prediction for the selected corridor, re-fetched when corridor, speed or live weather changes. */
export function usePrediction(): AsyncState<ApiResult<PredictionResponse>> {
  const { corridor, currentSpeed, weather } = useApp();
  const override = toWeatherOverride(weather);
  return useAsync(
    () => getPrediction(corridor.locationId, currentSpeed, { weather: override }),
    [corridor.locationId, currentSpeed, override?.temperature_2m, override?.precipitation, override?.weather_code],
  );
}

export function useExplanation(topK = 4): AsyncState<ApiResult<XAIExplainResponse>> {
  const { corridor, currentSpeed, weather } = useApp();
  const override = toWeatherOverride(weather);
  return useAsync(
    () => getXAIExplanation(corridor.locationId, currentSpeed, { weather: override, topK }),
    [corridor.locationId, currentSpeed, topK, override?.temperature_2m, override?.precipitation, override?.weather_code],
  );
}

export function useBenchmark(radarMetric: RadarMetricName = 'skill'): AsyncState<ApiResult<BenchmarkSummaryResponse>> {
  return useAsync(() => getBenchmarkMetrics({ radarMetric }), [radarMetric]);
}

export function useParking(): AsyncState<ApiResult<ParkingLiveResponse>> {
  return useAsync(() => getLiveParking(), []);
}
