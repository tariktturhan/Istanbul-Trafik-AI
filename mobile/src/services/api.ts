/**
 * Type-safe client for the FastAPI backend (`/api/v1`).
 *
 * Every public call resolves to an {@link ApiResult}: on network failure,
 * timeout or 5xx/404 responses it returns storyboard fallback data with
 * `source: 'fallback'` and the concrete reason in `error`, so screens can show
 * why live data is missing. Validation errors (422) are surfaced as {@link ApiError}.
 * Handled network failures (timeout, tunnel HTML, 5xx) are logged with
 * `console.warn` so Expo Go does not raise the red error banner. Each
 * endpoint key owns one AbortController: a newer call cancels only the
 * previous call to that same path.
 */
import { config } from '../config';
import type {
  BenchmarkSummaryResponse,
  HealthResponse,
  Language,
  ParkingLiveResponse,
  PlaceSearchResponse,
  PredictionRequest,
  PredictionResponse,
  RadarMetricName,
  CatalogVehicleEntry,
  FuelEstimateRequest,
  FuelEstimateResponse,
  RoutePredictRequest,
  RoutePredictResponse,
  VehicleCatalogResponse,
  WeatherOverride,
  XAIExplainResponse,
} from '../types/api';
import { mockBenchmark, mockExplanation, mockParking, mockPrediction } from './mockData';

export type DataSource = 'live' | 'fallback';

export interface ApiResult<T> {
  data: T;
  source: DataSource;
  /** Human-readable reason when `source === 'fallback'`. */
  error?: string;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
    readonly detail?: unknown,
    /** True when a newer call to the same endpoint aborted this one. */
    readonly superseded = false,
  ) {
    super(message);
    this.name = 'ApiError';
  }

  /** Errors worth retrying with fallback data (offline, timeout, server-side). */
  get isRecoverable(): boolean {
    return this.status === undefined || this.status >= 500 || this.status === 404;
  }
}

type QueryValue = string | number | boolean | undefined | null;

interface RequestOptions {
  method?: 'GET' | 'POST';
  query?: Record<string, QueryValue>;
  body?: unknown;
  timeoutMs?: number;
  /** Caller-owned cancel; aborting it rejects with a `superseded` {@link ApiError}. */
  signal?: AbortSignal;
}

const DEFAULT_HEADERS = {
  Accept: 'application/json',
  'Content-Type': 'application/json',
  // Localtunnel interstitial; both casings — some clients normalize header names.
  'Bypass-Tunnel-Reminder': 'true',
  'bypass-tunnel-reminder': 'true',
  'User-Agent': 'IstanbulTrafficAI-Mobile',
} as const;

const TUNNEL_DOWN_HINT =
  'Tunnel/backend yanıt vermiyor — PC’de uvicorn :8000 çalıştığından emin olun veya EXPO_PUBLIC_API_URL’i yerel IP yapın';

/** One in-flight call per endpoint. A new call aborts only its own predecessor. */
const inflight = new Map<string, InflightCall>();

interface InflightCall {
  controller: AbortController;
  timedOut: boolean;
  superseded: boolean;
}

console.log(`[api] Backend base URL: ${config.apiBaseUrl}`);

function buildUrl(path: string, query?: Record<string, QueryValue>): string {
  const params = Object.entries(query ?? {})
    .filter(([, value]) => value !== undefined && value !== null)
    .map(([key, value]) => `${encodeURIComponent(key)}=${encodeURIComponent(String(value))}`)
    .join('&');
  return `${config.apiBaseUrl}${path}${params ? `?${params}` : ''}`;
}

function describeDetail(detail: unknown): string | undefined {
  if (typeof detail === 'string') return detail;
  if (detail === undefined || detail === null) return undefined;
  try {
    return JSON.stringify(detail);
  } catch {
    return String(detail);
  }
}

function isAbortError(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  return error.name === 'AbortError' || /aborted|canceled|cancelled/i.test(error.message);
}

function looksLikeHtml(contentType: string, body: string): boolean {
  return /text\/html/i.test(contentType) || /^\s*</.test(body);
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const method = options.method ?? 'GET';
  const url = buildUrl(path, options.query);
  const timeoutMs = options.timeoutMs ?? config.requestTimeoutMs;
  const endpointKey = `${method} ${path}`;
  const tag = `[api] ${method} ${url}`;
  const startedAt = Date.now();

  if (options.signal?.aborted) {
    throw new ApiError('İstek yenilendi', undefined, undefined, true);
  }
  const previous = inflight.get(endpointKey);
  if (previous) {
    previous.superseded = true;
    previous.controller.abort();
  }
  const call: InflightCall = { controller: new AbortController(), timedOut: false, superseded: false };
  inflight.set(endpointKey, call);
  const timer = setTimeout(() => {
    call.timedOut = true;
    call.controller.abort();
  }, timeoutMs);
  const onCallerAbort = () => {
    call.superseded = true;
    call.controller.abort();
  };
  options.signal?.addEventListener('abort', onCallerAbort);

  let response: Response;
  try {
    response = await fetch(url, {
      method,
      headers: DEFAULT_HEADERS,
      body: options.body === undefined ? undefined : JSON.stringify(options.body),
      signal: call.controller.signal,
    });
  } catch (error) {
    clearTimeout(timer);
    options.signal?.removeEventListener('abort', onCallerAbort);
    if (inflight.get(endpointKey) === call) inflight.delete(endpointKey);
    const elapsed = Date.now() - startedAt;
    if (isAbortError(error)) {
      if (call.superseded) {
        console.warn(`${tag} → stale request canceled (${elapsed} ms)`);
        throw new ApiError('İstek yenilendi', undefined, undefined, true);
      }
      console.warn(`${tag} → timeout after ${elapsed} ms (limit ${timeoutMs} ms)`);
      throw new ApiError(`Sunucu zaman aşımına uğradı (${timeoutMs / 1000} sn)`);
    }
    const reason = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
    console.warn(`${tag} → network error after ${elapsed} ms: ${reason}`);
    throw new ApiError(`Sunucuya ulaşılamadı (${reason})`);
  }

  try {
    const contentType = response.headers.get('content-type') ?? '';
    const text = await response.text();
    // Localtunnel returns empty or HTML 503 when the origin (uvicorn :8000) is down.
    if (!response.ok && response.status === 503 && (!text.trim() || looksLikeHtml(contentType, text))) {
      console.warn(`${tag} → HTTP 503 empty/HTML tunnel (origin likely down)`);
      throw new ApiError(`HTTP 503: ${TUNNEL_DOWN_HINT}`, 503);
    }
    if (looksLikeHtml(contentType, text)) {
      console.warn(`${tag} → HTTP ${response.status} HTML/tunnel page, not JSON`);
      throw new ApiError(
        `HTTP ${response.status || 502}: JSON değil (tunnel sayfası?) — Bypass-Tunnel-Reminder veya yerel IP kullanın`,
        response.ok ? 502 : response.status,
      );
    }

    let payload: unknown = null;
    if (text.trim()) {
      const jsonType = /json/i.test(contentType) || text.trim().startsWith('{') || text.trim().startsWith('[');
      if (!jsonType) {
        console.warn(`${tag} → HTTP ${response.status} unexpected content-type ${contentType || 'unknown'}`);
        throw new ApiError(`HTTP ${response.status || 502}: JSON değil`, response.ok ? 502 : response.status);
      }
      try {
        payload = JSON.parse(text);
      } catch {
        console.warn(`${tag} → HTTP ${response.status} invalid JSON`);
        throw new ApiError(`Geçersiz yanıt (HTTP ${response.status}, JSON değil)`, response.status >= 400 ? response.status : 502);
      }
    }
    if (!response.ok) {
      const detail = (payload as { detail?: unknown } | null)?.detail;
      const detailText = describeDetail(detail);
      console.warn(`${tag} → HTTP ${response.status} after ${Date.now() - startedAt} ms: ${detailText ?? 'no detail'}`);
      // Backend model not loaded → InferenceDep 503 with English detail.
      throw new ApiError(detailText ? `HTTP ${response.status}: ${detailText}` : `HTTP ${response.status}`, response.status, detail);
    }
    return payload as T;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    const reason = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
    console.warn(`${tag} → failed while reading response: ${reason}`);
    throw new ApiError(`Yanıt okunamadı (${reason})`, response.status);
  } finally {
    clearTimeout(timer);
    options.signal?.removeEventListener('abort', onCallerAbort);
    if (inflight.get(endpointKey) === call) inflight.delete(endpointKey);
  }
}

/** Waits `ms`, or rejects as superseded as soon as `signal` aborts. */
function abortableDelay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new ApiError('İstek yenilendi', undefined, undefined, true));
      return;
    }
    const onAbort = () => {
      clearTimeout(timer);
      reject(new ApiError('İstek yenilendi', undefined, undefined, true));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort);
  });
}

async function withFallback<T>(label: string, call: () => Promise<T>, fallback: () => T): Promise<ApiResult<T>> {
  try {
    return { data: await call(), source: 'live' };
  } catch (error) {
    if (error instanceof ApiError && error.superseded) throw error;
    if (error instanceof ApiError && !error.isRecoverable) throw error;
    const message = error instanceof Error ? error.message : 'Bilinmeyen hata';
    console.warn(`[api] ${label}: using offline mock data — ${message}`);
    return { data: fallback(), source: 'fallback', error: message };
  }
}

export interface PredictionOptions {
  timestamp?: Date;
  weather?: WeatherOverride;
  vehicleCount?: number;
  language?: Language;
}

function predictionBody(corridorId: string, currentSpeed: number, options: PredictionOptions): PredictionRequest {
  const body: PredictionRequest = {
    location_id: corridorId.trim(),
    current_speed: Math.max(0, currentSpeed),
  };

  if (options.timestamp) {
    body.timestamp = options.timestamp.toISOString();
  }
  if (options.vehicleCount !== undefined) {
    body.vehicle_count = options.vehicleCount;
  }
  if (options.weather) {
    body.weather = options.weather;
  }
  if (options.language || config.language) {
    body.language = options.language ?? config.language;
  }

  return body;
}

/** `POST /predict` — +1h/+3h/+6h speeds, congestion and trend. */
export function getPrediction(
  corridorId: string,
  currentSpeed: number,
  options: PredictionOptions = {},
): Promise<ApiResult<PredictionResponse>> {
  return withFallback(
    'POST /predict',
    () =>
      request<PredictionResponse>('/predict', {
        method: 'POST',
        body: predictionBody(corridorId, currentSpeed, options),
      }),
    () => mockPrediction(corridorId, currentSpeed),
  );
}

/** `POST /explain` — SHAP factor breakdown of the +1h prediction. */
export function getXAIExplanation(
  corridorId: string,
  currentSpeed: number,
  options: PredictionOptions & { topK?: number } = {},
): Promise<ApiResult<XAIExplainResponse>> {
  return withFallback(
    'POST /explain',
    () =>
      request<XAIExplainResponse>('/explain', {
        method: 'POST',
        query: { top_k: options.topK ?? 4 },
        body: predictionBody(corridorId, currentSpeed, options),
        timeoutMs: Math.max(config.requestTimeoutMs, 15_000),
      }),
    () => mockExplanation(corridorId),
  );
}

/** `GET /benchmark/metrics` — MAE bar chart and radar data. */
export function getBenchmarkMetrics(
  params: { variant?: 'full' | 'no_weather'; radarMetric?: RadarMetricName } = {},
): Promise<ApiResult<BenchmarkSummaryResponse>> {
  return withFallback(
    'GET /benchmark/metrics',
    () =>
      request<BenchmarkSummaryResponse>('/benchmark/metrics', {
        query: { variant: params.variant, radar_metric: params.radarMetric },
      }),
    mockBenchmark,
  );
}

/** `GET /parking/live` — latest validated ISPARK snapshot per facility. */
export function getLiveParking(
  params: { district?: string; refresh?: boolean } = {},
): Promise<ApiResult<ParkingLiveResponse>> {
  return withFallback(
    'GET /parking/live',
    () => request<ParkingLiveResponse>('/parking/live', { query: { district: params.district, refresh: params.refresh } }),
    mockParking,
  );
}

/** `GET /health` — throws {@link ApiError} when the backend is unreachable. */
export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>('/health');
}

export const ROUTE_RETRY_DELAY_MS = 400;

/**
 * `POST /route/predict` — OSRM line scored with per-geohash XGBoost speeds.
 *
 * Transient failures (timeout, tunnel page, 5xx) are retried once after
 * {@link ROUTE_RETRY_DELAY_MS}; validation errors and cancellations are not.
 */
export async function predictRoute(
  body: RoutePredictRequest,
  options: { signal?: AbortSignal } = {},
): Promise<RoutePredictResponse> {
  const call = () =>
    request<RoutePredictResponse>('/route/predict', {
      method: 'POST',
      body,
      timeoutMs: 15_000,
      signal: options.signal,
    });
  try {
    return await call();
  } catch (error) {
    if (!isTransientRouteError(error)) throw error;
    console.warn(`[api] POST /route/predict: retrying once in ${ROUTE_RETRY_DELAY_MS} ms`);
    await abortableDelay(ROUTE_RETRY_DELAY_MS, options.signal);
    return call();
  }
}

/** Connection-level failures worth one more try (not 4xx, not a cancelled call). */
export function isTransientRouteError(error: unknown): boolean {
  return error instanceof ApiError && !error.superseded && error.isRecoverable;
}

/** `POST /fuel/estimate` — fuel and tailpipe CO2 for the selected route's segments. */
export function estimateFuel(
  body: FuelEstimateRequest,
  options: { signal?: AbortSignal } = {},
): Promise<FuelEstimateResponse> {
  return request<FuelEstimateResponse>('/fuel/estimate', {
    method: 'POST',
    body,
    timeoutMs: 15_000,
    signal: options.signal,
  });
}

let catalogCache: CatalogVehicleEntry[] | null = null;

/**
 * `GET /vehicles/catalog` — official brand/model/trim rows. Cached after the
 * first successful call; on failure the picker gets an empty list (manual entry).
 */
export async function getVehicleCatalog(): Promise<ApiResult<CatalogVehicleEntry[]>> {
  if (catalogCache) return { data: catalogCache, source: 'live' };
  const result = await withFallback(
    'GET /vehicles/catalog',
    () => request<VehicleCatalogResponse>('/vehicles/catalog', { timeoutMs: 15_000 }).then((r) => r.vehicles),
    () => [],
  );
  if (result.source === 'live') catalogCache = result.data;
  return result;
}

/** `GET /route/search` — Istanbul place search (Nominatim, bounded). */
export function searchPlaces(query: string): Promise<PlaceSearchResponse> {
  return request<PlaceSearchResponse>('/route/search', {
    query: { q: query },
    timeoutMs: 15_000,
  });
}

export const api = {
  getPrediction,
  getXAIExplanation,
  getBenchmarkMetrics,
  getLiveParking,
  getHealth,
  predictRoute,
  searchPlaces,
  estimateFuel,
  getVehicleCatalog,
};