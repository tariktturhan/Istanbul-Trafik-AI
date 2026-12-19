import Constants from 'expo-constants';
import { Platform } from 'react-native';

// Expo inlines `process.env.EXPO_PUBLIC_*` at build time; declared locally to avoid a Node types dependency.
declare const process: { env: Record<string, string | undefined> };

const BACKEND_PORT = 8000;
const API_PREFIX = '/api/v1';

/**
 * Backend base URL resolution order:
 * 1. `EXPO_PUBLIC_API_URL` ortam değişkeni (tanımlıysa, olduğu gibi kullanılır)
 * 2. Expo geliştirme sunucusunun ana makinesi (hostUri) — telefon Metro'ya hangi
 *    IP'den bağlandıysa backend'e de oradan gider; ağ değişince kendiliğinden uyar.
 * 3. Android emülatör (10.0.2.2) veya localhost fallback
 *
 * IP'yi koda sabitlemeyin: Wi-Fi/hotspot değişince uygulama backend'e ulaşamaz.
 */
function resolveApiBaseUrl(): string {
  const fromEnv = process.env.EXPO_PUBLIC_API_URL?.trim();
  if (fromEnv) return fromEnv.replace(/\/+$/, '');

  const host = devServerHost();
  if (host) return `http://${host}:${BACKEND_PORT}${API_PREFIX}`;

  const fallbackHost = Platform.OS === 'android' ? '10.0.2.2' : 'localhost';
  return `http://${fallbackHost}:${BACKEND_PORT}${API_PREFIX}`;
}

/** Host part of the Metro URL the app was loaded from, e.g. "172.20.10.3" from "172.20.10.3:8081". */
function devServerHost(): string | null {
  const constants = Constants as unknown as {
    expoConfig?: { hostUri?: string } | null;
    expoGoConfig?: { debuggerHost?: string } | null;
    manifest2?: { extra?: { expoGo?: { debuggerHost?: string } } } | null;
  };
  const hostUri =
    constants.expoConfig?.hostUri ??
    constants.expoGoConfig?.debuggerHost ??
    constants.manifest2?.extra?.expoGo?.debuggerHost;
  if (!hostUri) return null;
  const host = hostUri.split(':')[0]?.trim();
  // Tunnel hosts (exp.direct / ngrok) do not reach the PC's port 8000.
  if (!host || /exp\.direct|ngrok/i.test(host)) return null;
  return host;
}

export const config = {
  apiBaseUrl: resolveApiBaseUrl(),
  requestTimeoutMs: 10000,
  language: 'tr' as const,
  cityCenter: { latitude: 41.0082, longitude: 28.9784 },
  congestionAlertThreshold: 70,
  openMeteoUrl: 'https://api.open-meteo.com/v1/forecast',
};