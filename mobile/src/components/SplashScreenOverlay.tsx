import { useCallback, useEffect, useRef, useState } from 'react';
import { Image, Pressable, StyleSheet, Text, View } from 'react-native';
import Animated, {
  Easing,
  FadeIn,
  FadeInDown,
  runOnJS,
  useAnimatedStyle,
  useSharedValue,
  withTiming,
} from 'react-native-reanimated';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import Svg, { Defs, Ellipse, LinearGradient, RadialGradient, Rect, Stop } from 'react-native-svg';

import { config } from '../config';
import { getHealth } from '../services/api';

const SPLASH_IMAGE = require('../../assets/images/splash_bg.png');

const CYAN = '#00D4FF';
const SCRIM = '#070D19';
const MIN_VISIBLE_MS = 2200;
const MAX_WAIT_MS = config.requestTimeoutMs + 500;
const ZOOM_MS = 6000;
const FADE_MS = 520;

export interface SplashScreenOverlayProps {
  onFinish: () => void;
}

/** Full-screen launch overlay drawn above the navigator; fades out once health resolves. */
export function SplashScreenOverlay({ onFinish }: SplashScreenOverlayProps) {
  const insets = useSafeAreaInsets();
  const zoom = useSharedValue(1);
  const progress = useSharedValue(0);
  const opacity = useSharedValue(1);
  const [imageFailed, setImageFailed] = useState(false);
  const [minElapsed, setMinElapsed] = useState(false);
  const [healthDone, setHealthDone] = useState(false);
  const [timedOut, setTimedOut] = useState(false);
  const [status, setStatus] = useState('Sunucu bağlantısı kontrol ediliyor…');
  const closing = useRef(false);

  const close = useCallback(() => {
    if (closing.current) return;
    closing.current = true;
    progress.value = withTiming(1, { duration: 220 });
    opacity.value = withTiming(0, { duration: FADE_MS, easing: Easing.out(Easing.quad) }, (finished) => {
      if (finished) runOnJS(onFinish)();
    });
  }, [onFinish, opacity, progress]);

  useEffect(() => {
    zoom.value = withTiming(1.06, { duration: ZOOM_MS, easing: Easing.out(Easing.quad) });
    progress.value = withTiming(0.9, { duration: MIN_VISIBLE_MS, easing: Easing.inOut(Easing.quad) });
    const minTimer = setTimeout(() => setMinElapsed(true), MIN_VISIBLE_MS);
    const maxTimer = setTimeout(() => setTimedOut(true), MAX_WAIT_MS);
    return () => {
      clearTimeout(minTimer);
      clearTimeout(maxTimer);
    };
  }, [progress, zoom]);

  useEffect(() => {
    let active = true;
    getHealth()
      .then((health) => {
        console.log(`[api] /health OK: ${JSON.stringify(health)}`);
        if (!health.model_loaded) {
          console.error(`[api] /health: model not loaded — ${health.model_error ?? 'unknown reason'}`);
        }
        if (!active) return;
        setStatus(
          health.model_loaded
            ? `Sunucu bağlı · ${health.model_name ?? 'model'} hazır`
            : 'Sunucu bağlı · model henüz yüklenmedi, örnek veriler kullanılacak',
        );
      })
      .catch((error: unknown) => {
        const reason = error instanceof Error ? error.message : String(error);
        if (active) setStatus(`Çevrimdışı mod · ${reason}`);
      })
      .finally(() => {
        if (active) setHealthDone(true);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (minElapsed && (healthDone || timedOut)) close();
  }, [minElapsed, healthDone, timedOut, close]);

  const rootStyle = useAnimatedStyle(() => ({ opacity: opacity.value }));
  const zoomStyle = useAnimatedStyle(() => ({ transform: [{ scale: zoom.value }] }));
  const barStyle = useAnimatedStyle(() => ({ width: `${progress.value * 100}%` as `${number}%` }));

  return (
    <Animated.View style={[StyleSheet.absoluteFill, styles.root, rootStyle]}>
      <Pressable style={StyleSheet.absoluteFill} onPress={close} accessibilityHint="Geçmek için dokunun">
        <Animated.View style={[StyleSheet.absoluteFill, zoomStyle]}>
          <NightGlowFallback />
          {imageFailed ? null : (
            <Image
              source={SPLASH_IMAGE}
              style={StyleSheet.absoluteFill}
              resizeMode="cover"
              onError={() => setImageFailed(true)}
            />
          )}
        </Animated.View>
        <Svg style={StyleSheet.absoluteFill} width="100%" height="100%" preserveAspectRatio="none">
          <Defs>
            <LinearGradient id="splashScrim" x1="0" y1="0" x2="0" y2="1">
              <Stop offset="0" stopColor={SCRIM} stopOpacity={0.65} />
              <Stop offset="0.42" stopColor={SCRIM} stopOpacity={0} />
              <Stop offset="0.6" stopColor={SCRIM} stopOpacity={0} />
              <Stop offset="1" stopColor={SCRIM} stopOpacity={0.85} />
            </LinearGradient>
          </Defs>
          <Rect x="0" y="0" width="100%" height="100%" fill="url(#splashScrim)" />
        </Svg>

        <View style={[styles.content, { paddingTop: insets.top + 72, paddingBottom: insets.bottom + 36 }]}>
          <Animated.View entering={FadeIn.duration(700)} style={styles.brand}>
            <Text style={styles.title}>Istanbul</Text>
            <Text style={styles.title}>
              Traffic <Text style={styles.titleAi}>AI</Text>
            </Text>
            <Text style={styles.subtitle}>Bugünü anla, yarını öngör.</Text>
            <Text style={styles.subtitleSmall}>Yapay zeka ile daha akıllı bir İstanbul</Text>
          </Animated.View>

          <Animated.View entering={FadeInDown.delay(250).duration(600)} style={styles.footer}>
            <View style={styles.track}>
              <Animated.View style={[styles.bar, barStyle]} />
            </View>
            <Text style={styles.status} numberOfLines={1}>
              {status}
            </Text>
            <Text style={styles.tagline}>Yollar konuşur,{'\n'}geleceği biz dinleriz.</Text>
          </Animated.View>
        </View>
      </Pressable>
    </Animated.View>
  );
}

/** Bosphorus night glow drawn underneath the photo so a missing asset never leaves a blank screen. */
function NightGlowFallback() {
  return (
    <Svg style={StyleSheet.absoluteFill} width="100%" height="100%" preserveAspectRatio="none">
      <Defs>
        <LinearGradient id="splashSky" x1="0" y1="0" x2="0" y2="1">
          <Stop offset="0" stopColor="#050A16" />
          <Stop offset="0.45" stopColor="#0B1A33" />
          <Stop offset="0.7" stopColor="#0A2540" />
          <Stop offset="1" stopColor="#050A16" />
        </LinearGradient>
        <RadialGradient id="splashAmber" cx="50%" cy="78%" rx="65%" ry="22%">
          <Stop offset="0" stopColor="#FFB020" stopOpacity={0.38} />
          <Stop offset="1" stopColor="#FFB020" stopOpacity={0} />
        </RadialGradient>
        <RadialGradient id="splashCyan" cx="50%" cy="52%" rx="70%" ry="18%">
          <Stop offset="0" stopColor={CYAN} stopOpacity={0.32} />
          <Stop offset="1" stopColor={CYAN} stopOpacity={0} />
        </RadialGradient>
      </Defs>
      <Rect x="0" y="0" width="100%" height="100%" fill="url(#splashSky)" />
      <Ellipse cx="50%" cy="52%" rx="70%" ry="18%" fill="url(#splashCyan)" />
      <Ellipse cx="50%" cy="78%" rx="65%" ry="22%" fill="url(#splashAmber)" />
    </Svg>
  );
}

const styles = StyleSheet.create({
  root: { backgroundColor: SCRIM, zIndex: 100, elevation: 100 },
  content: { flex: 1, justifyContent: 'space-between', paddingHorizontal: 32 },
  brand: { alignItems: 'center' },
  title: {
    color: '#FFFFFF',
    fontSize: 36,
    fontWeight: '800',
    lineHeight: 42,
    textAlign: 'center',
    textShadowColor: 'rgba(0, 0, 0, 0.55)',
    textShadowRadius: 10,
  },
  titleAi: {
    color: CYAN,
    textShadowColor: 'rgba(0, 212, 255, 0.85)',
    textShadowRadius: 16,
  },
  subtitle: { marginTop: 14, color: '#94A3B8', fontSize: 15, fontWeight: '600', textAlign: 'center' },
  subtitleSmall: { marginTop: 4, color: '#94A3B8', fontSize: 13, fontWeight: '500', textAlign: 'center' },
  footer: { alignItems: 'center' },
  track: {
    width: '62%',
    height: 5,
    borderRadius: 999,
    backgroundColor: '#1E293B',
    overflow: 'hidden',
  },
  bar: {
    height: '100%',
    borderRadius: 999,
    backgroundColor: CYAN,
    shadowColor: CYAN,
    shadowOpacity: 0.9,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 0 },
  },
  status: { marginTop: 10, color: 'rgba(148, 163, 184, 0.7)', fontSize: 11, textAlign: 'center' },
  tagline: {
    marginTop: 28,
    color: '#CBD5E1',
    fontSize: 15,
    fontWeight: '500',
    lineHeight: 22,
    textAlign: 'center',
  },
});
