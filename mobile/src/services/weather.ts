/** Live weather badge data straight from Open-Meteo (free, no API key). */
import { config } from '../config';
import type { WeatherOverride } from '../types/api';
import type { DataSource } from './api';

export type WeatherKind = 'clear' | 'cloudy' | 'fog' | 'drizzle' | 'rain' | 'snow' | 'storm';

export interface CurrentWeather {
  temperature: number;
  precipitation: number;
  rain: number;
  weatherCode: number;
  kind: WeatherKind;
  label: string;
  isRaining: boolean;
  source: DataSource;
}

interface OpenMeteoCurrentResponse {
  current?: {
    temperature_2m?: number;
    precipitation?: number;
    rain?: number;
    weather_code?: number;
  };
}

const KIND_LABELS: Record<WeatherKind, string> = {
  clear: 'Açık',
  cloudy: 'Bulutlu',
  fog: 'Sisli',
  drizzle: 'Çisenti',
  rain: 'Yağmurlu',
  snow: 'Karlı',
  storm: 'Fırtınalı',
};

/** WMO weather interpretation code → coarse kind. */
export function weatherKind(code: number): WeatherKind {
  if (code === 0) return 'clear';
  if (code <= 3) return 'cloudy';
  if (code === 45 || code === 48) return 'fog';
  if (code >= 51 && code <= 57) return 'drizzle';
  if ((code >= 61 && code <= 67) || (code >= 80 && code <= 82)) return 'rain';
  if ((code >= 71 && code <= 77) || code === 85 || code === 86) return 'snow';
  if (code >= 95) return 'storm';
  return 'cloudy';
}

function build(temperature: number, precipitation: number, rain: number, code: number, source: DataSource): CurrentWeather {
  const kind = weatherKind(code);
  return {
    temperature,
    precipitation,
    rain,
    weatherCode: code,
    kind,
    label: KIND_LABELS[kind],
    isRaining: precipitation > 0 || kind === 'rain' || kind === 'drizzle' || kind === 'storm',
    source,
  };
}

export const FALLBACK_WEATHER: CurrentWeather = build(15, 0, 0, 1, 'fallback');

export async function getCurrentWeather(
  latitude: number = config.cityCenter.latitude,
  longitude: number = config.cityCenter.longitude,
): Promise<CurrentWeather> {
  const url =
    `${config.openMeteoUrl}?latitude=${latitude}&longitude=${longitude}` +
    '&current=temperature_2m,precipitation,rain,weather_code&timezone=Europe%2FIstanbul';
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), config.requestTimeoutMs);
  try {
    const response = await fetch(url, { signal: controller.signal });
    if (!response.ok) return FALLBACK_WEATHER;
    const body = (await response.json()) as OpenMeteoCurrentResponse;
    const current = body.current;
    if (!current || typeof current.temperature_2m !== 'number') return FALLBACK_WEATHER;
    return build(
      current.temperature_2m,
      current.precipitation ?? 0,
      current.rain ?? 0,
      current.weather_code ?? 0,
      'live',
    );
  } catch {
    return FALLBACK_WEATHER;
  } finally {
    clearTimeout(timer);
  }
}

/** Pass live weather to the backend so predictions use the same conditions as the badge. */
export function toWeatherOverride(weather: CurrentWeather): WeatherOverride | undefined {
  if (weather.source !== 'live') return undefined;
  return {
    temperature_2m: weather.temperature,
    precipitation: weather.precipitation,
    rain: weather.rain,
    weather_code: weather.weatherCode,
  };
}
