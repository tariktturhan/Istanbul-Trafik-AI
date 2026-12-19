import * as Location from 'expo-location';
import * as Speech from 'expo-speech';
import { VoiceQuality, type Voice } from 'expo-speech';
import { LogOut, Play, Square, Volume2, VolumeX } from 'lucide-react-native';
import { type RefObject, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BackHandler, Pressable, StyleSheet, Text, View } from 'react-native';
import type MapView from 'react-native-maps';
import Animated, { FadeIn, FadeInDown, FadeInUp } from 'react-native-reanimated';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import Svg, { Defs, Path, RadialGradient, Stop, Circle } from 'react-native-svg';

import { haversineMeters, speedMpsToKmh, type GeoPoint } from '../services/geo';
import { requestForegroundLocation } from '../services/locationService';
import {
  announcement,
  APPROACH_ANNOUNCE_METERS,
  buildTrack,
  easeHeading,
  formatClock,
  formatManeuverDistance,
  headingAlong,
  maneuverGlyph,
  OFF_ROUTE_METERS,
  pointAlong,
  previewLabel,
  projectOntoTrack,
  remainingAiMinutes,
  routeSteps,
  speedProfile,
  startAnnouncement,
  STEP_ADVANCE_METERS,
  stepDistances,
  stepPoint,
} from '../services/navigation';
import { glow, palette, radius, spacing, withAlpha } from '../theme';
import type { RoutePredictResponse } from '../types/api';

const NAV_CYAN = '#00D4FF';
const NAV_DEEP = '#070D19';
const NAV_GLASS = '#0D1626';
const NAV_RED = '#FF3B30';

const CAMERA_PITCH = 45;
const CAMERA_ZOOM = 17.5;
/** Apple Maps ignores `zoom`; this altitude frames about the same street view. */
const CAMERA_ALTITUDE_M = 420;
/** ~16–20 FPS continuous interpolation along the polyline. */
const FRAME_MS = 60;
const CAMERA_BLEND_MS = 120;
/** Per-frame exponential blend toward the target heading (polyline kinks stay soft). */
const HEADING_SMOOTH = 0.22;
/** Live GPS: ease along-track progress toward each new fix. */
const GPS_ALONG_SMOOTH = 0.28;
/** Banner / cockpit React state; camera updates every frame via refs. */
const UI_MS = 200;
/** Floor for the simulated speed so a red (jammed) segment still moves on stage. */
const DEMO_MIN_KMH = 18;
const DEMO_MULTIPLIERS = [1, 2, 4] as const;
type DemoMultiplier = (typeof DEMO_MULTIPLIERS)[number];

type GpsState = 'waiting' | 'active' | 'denied';

interface Progress {
  along: number;
  nextIndex: number;
  arrived: boolean;
  /** Track segment of the last on-route position; GPS projection searches forward from here. */
  segment: number;
  heading: number;
  /** Demo & GPS target along-track meters; display heading eases toward the road bearing. */
  targetAlong: number;
  targetHeading: number;
  /** Latest raw GPS (used only while off-route). */
  gpsPoint: GeoPoint | null;
  speedKmh: number;
  hasFix: boolean;
  offRoute: boolean;
  demo: boolean;
}

interface ViewState {
  along: number;
  nextIndex: number;
  arrived: boolean;
  hasFix: boolean;
  offRoute: boolean;
  speedKmh: number;
}

interface Props {
  route: RoutePredictResponse;
  /** e.g. "D-100 Üzerinden". */
  routeLabel?: string;
  mapRef: RefObject<MapView | null>;
  onExit: () => void;
  onDemoChange?: (active: boolean) => void;
  /** Along-track meters, throttled with the banner UI (does not run on the 60 ms camera loop). */
  onAlongChange?: (along: number) => void;
}

/**
 * Turn-by-turn driving mode over the home map: follows GPS (or a simulated
 * drive along the polyline), advances OSRM manoeuvres, speaks them in Turkish
 * and keeps a 45° camera behind the vehicle.
 */
export function NavigationOverlay({ route, routeLabel, mapRef, onExit, onDemoChange, onAlongChange }: Props) {
  const insets = useSafeAreaInsets();
  const track = useMemo(() => buildTrack(route.polyline_coords), [route]);
  const steps = useMemo(() => routeSteps(route), [route]);
  const stepAlong = useMemo(() => stepDistances(track, steps), [track, steps]);
  const speedAt = useMemo(() => speedProfile(track, route.segments), [track, route]);
  const firstTarget = steps.length > 1 && steps[0].maneuver_type === 'depart' ? 1 : 0;

  const startHeading = headingAlong(track, 0);
  const progress = useRef<Progress>({
    along: 0,
    nextIndex: firstTarget,
    arrived: false,
    segment: 0,
    heading: startHeading,
    targetAlong: 0,
    targetHeading: startHeading,
    gpsPoint: null,
    speedKmh: 0,
    hasFix: false,
    offRoute: false,
    demo: false,
  });
  const announced = useRef(new Set<number>());
  const voiceId = useRef<string | undefined>(undefined);
  const lastUiAt = useRef(0);
  const [view, setView] = useState<ViewState>({
    along: 0,
    nextIndex: firstTarget,
    arrived: false,
    hasFix: false,
    offRoute: false,
    speedKmh: 0,
  });
  const [muted, setMuted] = useState(false);
  const mutedRef = useRef(false);
  const [demo, setDemo] = useState(false);
  const [multiplier, setMultiplier] = useState<DemoMultiplier>(1);
  const multiplierRef = useRef<DemoMultiplier>(1);
  const [gpsState, setGpsState] = useState<GpsState>('waiting');
  const [, setClockTick] = useState(0);
  const onAlongChangeRef = useRef(onAlongChange);
  onAlongChangeRef.current = onAlongChange;

  const speak = useCallback((text: string) => {
    if (mutedRef.current || !text) return;
    void Speech.stop();
    Speech.speak(text, {
      language: 'tr-TR',
      voice: voiceId.current,
      rate: 0.96,
      pitch: 1.04,
    });
  }, []);

  const applyCamera = useCallback(
    (center: GeoPoint, heading: number, blend: boolean) => {
      const camera = {
        center: { latitude: center.latitude, longitude: center.longitude },
        heading,
        pitch: CAMERA_PITCH,
        zoom: CAMERA_ZOOM,
        altitude: CAMERA_ALTITUDE_M,
      };
      if (blend) mapRef.current?.animateCamera(camera, { duration: CAMERA_BLEND_MS });
      else mapRef.current?.setCamera(camera);
    },
    [mapRef],
  );

  /** Advance manoeuvres / announcements for the current along-track meters. */
  const syncManeuvers = useCallback(
    (along: number, point: GeoPoint) => {
      const p = progress.current;
      if (p.arrived) return;
      const before = p.nextIndex;
      let index = before;
      while (index < steps.length) {
        const reached =
          haversineMeters(point, stepPoint(steps[index])) <= STEP_ADVANCE_METERS ||
          along >= stepAlong[index] - STEP_ADVANCE_METERS;
        if (!reached) break;
        if (index === steps.length - 1) {
          p.arrived = true;
          break;
        }
        index += 1;
      }
      p.nextIndex = index;
      if (p.arrived) {
        speak('Hedefe ulaştınız');
        p.demo = false;
        setDemo(false);
        onDemoChange?.(false);
        return;
      }
      const remaining = Math.max(0, stepAlong[index] - along);
      if (index !== before) {
        const near = remaining <= APPROACH_ANNOUNCE_METERS;
        if (near) announced.current.add(index);
        speak(announcement(steps[index], remaining, near ? 'Ardından ' : ''));
      } else if (!announced.current.has(index) && remaining <= APPROACH_ANNOUNCE_METERS) {
        announced.current.add(index);
        speak(announcement(steps[index], remaining));
      }
    },
    [steps, stepAlong, speak, onDemoChange],
  );

  const pushUi = useCallback(
    (force = false) => {
      const now = Date.now();
      if (!force && now - lastUiAt.current < UI_MS) return;
      lastUiAt.current = now;
      const p = progress.current;
      setView({
        along: p.along,
        nextIndex: p.nextIndex,
        arrived: p.arrived,
        hasFix: p.hasFix,
        offRoute: p.offRoute,
        speedKmh: p.speedKmh,
      });
      onAlongChangeRef.current?.(p.along);
    },
    [],
  );

  // Prefer an enhanced / neural Turkish voice when the device offers one.
  useEffect(() => {
    let cancelled = false;
    void Speech.getAvailableVoicesAsync()
      .then((voices) => {
        if (cancelled) return;
        voiceId.current = pickTurkishVoice(voices)?.identifier;
      })
      .catch((error) => console.warn('[navigation] voice list unavailable', error));
    return () => {
      cancelled = true;
    };
  }, []);

  // Open in the 3D driving view at the route start and say where to go.
  useEffect(() => {
    if (track.points.length > 0) applyCamera(track.points[0], progress.current.heading, true);
    const kickoff = setTimeout(() => speak(startAnnouncement(steps, stepAlong)), 280);
    return () => {
      clearTimeout(kickoff);
      void Speech.stop();
    };
    // Once per navigation session; the overlay is remounted for a new route.
  }, []);

  useEffect(() => {
    const timer = setInterval(() => setClockTick((n) => n + 1), 30_000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    const subscription = BackHandler.addEventListener('hardwareBackPress', () => {
      onExit();
      return true;
    });
    return () => subscription.remove();
  }, [onExit]);

  // Live GPS only sets the target; the 60 ms loop eases the camera along the road.
  useEffect(() => {
    if (demo) return;
    let cancelled = false;
    let subscription: Location.LocationSubscription | null = null;
    void (async () => {
      const granted = await requestForegroundLocation().catch(() => false);
      if (cancelled) return;
      if (!granted) {
        setGpsState('denied');
        return;
      }
      try {
        const watch = await Location.watchPositionAsync(
          { accuracy: Location.Accuracy.BestForNavigation, timeInterval: 800, distanceInterval: 1 },
          (location) => {
            const coords = location.coords;
            const point = { latitude: coords.latitude, longitude: coords.longitude };
            const p = progress.current;
            if (p.demo) return;
            const projection = projectOntoTrack(track, point, Math.max(0, p.segment - 10));
            const offRoute = projection.offset > OFF_ROUTE_METERS;
            if (!offRoute) p.segment = projection.segment;
            const moving = coords.speed != null && coords.speed > 1.5;
            const gpsHeading = moving && coords.heading != null && coords.heading >= 0 ? coords.heading : null;
            p.gpsPoint = point;
            p.hasFix = true;
            p.offRoute = offRoute;
            p.speedKmh = speedMpsToKmh(coords.speed);
            p.targetAlong = offRoute ? p.targetAlong : projection.along;
            p.targetHeading =
              gpsHeading ?? (offRoute ? p.targetHeading : headingAlong(track, projection.along));
            setGpsState('active');
          },
        );
        if (cancelled) watch.remove();
        else subscription = watch;
      } catch (error) {
        console.warn('[navigation] GPS watch failed', error);
        if (!cancelled) setGpsState('denied');
      }
    })();
    return () => {
      cancelled = true;
      subscription?.remove();
    };
  }, [demo, track]);

  // Continuous 60 ms interpolation: demo advances by speed×dt; live GPS eases toward the last fix.
  useEffect(() => {
    let lastTs = Date.now();
    const timer = setInterval(() => {
      const now = Date.now();
      const dt = Math.min(0.12, Math.max(0.016, (now - lastTs) / 1000));
      lastTs = now;
      const p = progress.current;
      if (p.arrived) {
        pushUi(true);
        return;
      }

      if (p.demo) {
        const kmh = Math.max(DEMO_MIN_KMH, speedAt(p.targetAlong));
        p.speedKmh = kmh;
        p.hasFix = true;
        p.offRoute = false;
        p.targetAlong = Math.min(track.total, p.targetAlong + (kmh / 3.6) * dt * multiplierRef.current);
        p.along = p.targetAlong;
        p.targetHeading = headingAlong(track, p.along);
        p.heading = easeHeading(p.heading, p.targetHeading, HEADING_SMOOTH);
        const point = pointAlong(track, p.along);
        p.segment = point.segment;
        // JS already interpolates; setCamera avoids stacking 120 ms native animations every 60 ms.
        applyCamera(point, p.heading, false);
        syncManeuvers(p.along, point);
      } else if (p.hasFix) {
        if (!p.offRoute) {
          p.along += (p.targetAlong - p.along) * Math.min(1, GPS_ALONG_SMOOTH * (dt / 0.06));
          if (Math.abs(p.targetAlong - p.along) < 0.35) p.along = p.targetAlong;
          p.targetHeading = headingAlong(track, p.along);
          p.heading = easeHeading(p.heading, p.targetHeading, HEADING_SMOOTH);
          const point = pointAlong(track, p.along);
          p.segment = point.segment;
          applyCamera(point, p.heading, false);
          syncManeuvers(p.along, point);
        } else if (p.gpsPoint) {
          p.heading = easeHeading(p.heading, p.targetHeading, HEADING_SMOOTH * 0.7);
          applyCamera(p.gpsPoint, p.heading, true);
        }
      }
      pushUi(p.arrived);
    }, FRAME_MS);
    return () => clearInterval(timer);
  }, [track, speedAt, applyCamera, syncManeuvers, pushUi]);

  function toggleDemo() {
    const next = !demo;
    const p = progress.current;
    if (next && p.arrived) {
      // Replay from the start after an arrival, e.g. for the next audience.
      const heading = headingAlong(track, 0);
      Object.assign(p, {
        along: 0,
        targetAlong: 0,
        nextIndex: firstTarget,
        arrived: false,
        segment: 0,
        heading,
        targetHeading: heading,
        offRoute: false,
        hasFix: true,
        speedKmh: DEMO_MIN_KMH,
        demo: true,
      });
      announced.current.clear();
      pushUi(true);
      speak(startAnnouncement(steps, stepAlong));
    } else if (next) {
      p.demo = true;
      p.targetAlong = p.along;
      p.offRoute = false;
      p.hasFix = true;
      speak('Demo sürüş başladı');
    } else {
      p.demo = false;
    }
    setDemo(next);
    onDemoChange?.(next);
  }

  function cycleMultiplier() {
    const next = DEMO_MULTIPLIERS[(DEMO_MULTIPLIERS.indexOf(multiplier) + 1) % DEMO_MULTIPLIERS.length];
    multiplierRef.current = next;
    setMultiplier(next);
  }

  function toggleMute() {
    const next = !muted;
    mutedRef.current = next;
    setMuted(next);
    if (next) void Speech.stop();
  }

  const current = steps[view.nextIndex];
  const following = view.arrived ? undefined : steps[view.nextIndex + 1];
  const toNext = Math.max(0, (stepAlong[view.nextIndex] ?? track.total) - view.along);
  const remainingMin = view.arrived ? 0 : remainingAiMinutes(route, track, view.along);
  const remainingKm = view.arrived ? 0 : Math.max(0, (track.total - view.along) / 1000);
  const arrivalClock = formatClock(new Date(Date.now() + remainingMin * 60_000));
  const actionText = view.arrived
    ? 'Hedefe ulaştınız'
    : (current?.instruction_tr.split('•')[0]?.trim() ?? 'Rotayı takip edin');
  const streetText = view.arrived
    ? routeLabel
      ? `${routeLabel} · Varış Noktası`
      : 'Varış Noktası'
    : current?.street_name?.trim() || current?.instruction_tr.split('•')[1]?.trim() || '';

  let notice: string | null = null;
  if (!demo && !view.arrived) {
    if (gpsState === 'denied') notice = 'Konum izni yok — Demo Sürüş ile simüle edin';
    else if (!view.hasFix) notice = 'GPS sinyali bekleniyor…';
    else if (view.offRoute) notice = 'Rotadan uzaktasınız — Demo Sürüş ile simüle edin';
  }
  const showPuck = demo || (view.hasFix && gpsState === 'active');

  return (
    <View style={StyleSheet.absoluteFill} pointerEvents="box-none">
      {showPuck ? <VehicleChevron /> : null}

      <Animated.View
        entering={FadeInDown.duration(400)}
        style={[
          styles.banner,
          glow(NAV_CYAN, 0.55),
          { top: insets.top + spacing.sm, paddingBottom: following ? spacing.lg + 4 : spacing.md },
        ]}
      >
        <Animated.View key={view.arrived ? 'arrived' : view.nextIndex} entering={FadeIn.duration(250)} style={styles.bannerMain}>
          <View style={styles.arrowColumn}>
            <Text style={styles.arrowGlyph}>{view.arrived ? '🏁' : maneuverGlyph(current)}</Text>
            {!view.arrived ? <Text style={styles.bannerDistance}>{formatManeuverDistance(toNext)}</Text> : null}
          </View>
          <View style={styles.bannerText}>
            <Text style={styles.bannerInstruction} numberOfLines={2}>
              {actionText}
            </Text>
            {streetText ? (
              <Text style={styles.bannerStreet} numberOfLines={1}>
                {streetText}
              </Text>
            ) : null}
          </View>
          <Pressable
            onPress={toggleMute}
            style={[styles.muteButton, muted && styles.muteButtonMuted]}
            hitSlop={8}
            accessibilityRole="switch"
            accessibilityState={{ checked: !muted }}
            accessibilityLabel={muted ? 'Sesli yönlendirmeyi aç' : 'Sesli yönlendirmeyi kapat'}
          >
            {muted ? <VolumeX size={18} color={NAV_RED} /> : <Volume2 size={18} color={NAV_CYAN} />}
          </Pressable>
        </Animated.View>
        {notice ? (
          <Text style={styles.noticeText} numberOfLines={1}>
            {notice}
          </Text>
        ) : null}
        {following ? (
          <View style={styles.thenPill} pointerEvents="none">
            <Text style={styles.thenText} numberOfLines={1}>
              <Text style={styles.thenStrong}>{`Sonra: ${maneuverGlyph(following)} `}</Text>
              {previewLabel(following)}
            </Text>
          </View>
        ) : null}
      </Animated.View>

      <Animated.View
        entering={FadeInUp.duration(400)}
        style={[styles.cockpit, glow(NAV_CYAN, 0.28), { paddingBottom: Math.max(insets.bottom, spacing.sm) + spacing.sm }]}
      >
        <View style={styles.cockpitTop}>
          <View style={styles.demoWrap}>
            <Pressable
              onPress={toggleDemo}
              style={[styles.demoButton, demo && styles.demoButtonActive, glow(NAV_CYAN, demo ? 0.85 : 0.55)]}
              accessibilityRole="switch"
              accessibilityState={{ checked: demo }}
              accessibilityLabel="Demo sürüş simülasyonu"
            >
              {demo ? <Square size={13} color={NAV_DEEP} fill={NAV_DEEP} /> : <Play size={13} color={NAV_DEEP} fill={NAV_DEEP} />}
              <Text style={styles.demoText}>Demo Sürüş</Text>
            </Pressable>
            {demo ? (
              <Pressable
                onPress={cycleMultiplier}
                style={[styles.multiplierBadge, glow(NAV_CYAN, 0.6)]}
                hitSlop={8}
                accessibilityRole="button"
                accessibilityLabel={`Simülasyon hızı ${multiplier} kat`}
              >
                <Text style={styles.multiplierText}>{`${multiplier}×`}</Text>
              </Pressable>
            ) : null}
          </View>
          <View style={styles.metricsRow}>
            <Metric
              label="Süre"
              value={`${Math.max(0, Math.round(remainingMin))} dk`}
              accessibilityLabel={`Kalan süre ${Math.max(0, Math.round(remainingMin))} dakika`}
            />
            <Metric
              label="Mesafe"
              value={`${remainingKm.toFixed(1).replace('.', ',')} km`}
              accessibilityLabel={`Kalan mesafe ${remainingKm.toFixed(1).replace('.', ',')} kilometre`}
            />
            <Metric label="Varış" value={arrivalClock} accent accessibilityLabel={`Varış saati ${arrivalClock}`} />
          </View>
        </View>
        {(view.hasFix || routeLabel) && !view.arrived ? (
          <Text style={styles.speedText} numberOfLines={1}>
            {view.hasFix ? `${demo ? 'AI hız' : 'GPS'} ${Math.round(view.speedKmh)} km/sa` : ''}
            {routeLabel ? <Text style={styles.routeLabel}>{`${view.hasFix ? '  ·  ' : ''}${routeLabel}`}</Text> : null}
          </Text>
        ) : null}
        <Pressable
          onPress={onExit}
          style={styles.exitButton}
          accessibilityRole="button"
          accessibilityLabel="Navigasyondan çık ve rota özetine dön"
        >
          <LogOut size={15} color={NAV_RED} />
          <Text style={styles.exitText}>Çıkış</Text>
        </Pressable>
      </Animated.View>
    </View>
  );
}

/** Screen-centered cyan chevron; camera heading already aligns travel with “up”. */
function VehicleChevron() {
  return (
    <View style={styles.puckAnchor} pointerEvents="none">
      <Svg width={78} height={78} viewBox="0 0 78 78">
        <Defs>
          <RadialGradient id="navPuckHalo" cx="50%" cy="58%" r="48%">
            <Stop offset="0%" stopColor={NAV_CYAN} stopOpacity={0.55} />
            <Stop offset="55%" stopColor={NAV_CYAN} stopOpacity={0.18} />
            <Stop offset="100%" stopColor={NAV_CYAN} stopOpacity={0} />
          </RadialGradient>
        </Defs>
        <Circle cx={39} cy={44} r={30} fill="url(#navPuckHalo)" />
        <Path
          d="M39 12 L58 58 L39 48 L20 58 Z"
          fill={NAV_CYAN}
          stroke={withAlpha('#FFFFFF', 0.85)}
          strokeWidth={1.6}
          strokeLinejoin="round"
        />
        <Path d="M39 22 L48 48 L39 42 L30 48 Z" fill={withAlpha('#FFFFFF', 0.22)} />
      </Svg>
    </View>
  );
}

function Metric({
  label,
  value,
  accent,
  accessibilityLabel,
}: {
  label: string;
  value: string;
  accent?: boolean;
  accessibilityLabel?: string;
}) {
  return (
    <View style={styles.metric} accessible accessibilityLabel={accessibilityLabel ?? `${label} ${value}`}>
      <Text style={styles.metricLabel} numberOfLines={1} adjustsFontSizeToFit minimumFontScale={0.85}>
        {label}
      </Text>
      <Text
        style={[styles.metricValue, accent && styles.metricValueAccent]}
        numberOfLines={1}
        adjustsFontSizeToFit
        minimumFontScale={0.8}
      >
        {value}
      </Text>
    </View>
  );
}

/** Prefer enhanced / neural / Siri / Yelda Turkish voices over the compact default. */
function pickTurkishVoice(voices: readonly Voice[]): Voice | undefined {
  const turkish = voices.filter((voice) => {
    const language = voice.language.toLowerCase();
    return language === 'tr' || language === 'tr-tr' || language.startsWith('tr-');
  });
  if (turkish.length === 0) return undefined;
  const score = (voice: Voice): number => {
    const blob = `${voice.name} ${voice.identifier} ${voice.quality}`.toLowerCase();
    let points = 0;
    if (voice.quality === VoiceQuality.Enhanced) points += 120;
    if (blob.includes('enhanced')) points += 100;
    if (blob.includes('premium') || blob.includes('neural') || blob.includes('natural')) points += 80;
    if (blob.includes('siri')) points += 70;
    if (blob.includes('yelda')) points += 65;
    if (blob.includes('compact') || blob.includes('eloquence')) points -= 50;
    return points;
  };
  return [...turkish].sort((a, b) => score(b) - score(a) || a.name.localeCompare(b.name))[0];
}

const styles = StyleSheet.create({
  puckAnchor: {
    position: 'absolute',
    top: '50%',
    left: '50%',
    width: 78,
    height: 78,
    marginLeft: -39,
    marginTop: -39,
    alignItems: 'center',
    justifyContent: 'center',
  },
  banner: {
    position: 'absolute',
    left: spacing.md,
    right: spacing.md,
    borderRadius: 22,
    borderWidth: 1.5,
    borderColor: withAlpha(NAV_CYAN, 0.75),
    backgroundColor: 'rgba(7, 13, 25, 0.90)',
  },
  bannerMain: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.md,
    paddingTop: spacing.md,
    paddingBottom: spacing.sm,
    paddingHorizontal: spacing.md,
  },
  arrowColumn: {
    minWidth: 64,
    alignItems: 'center',
    justifyContent: 'center',
  },
  arrowGlyph: {
    color: NAV_CYAN,
    fontSize: 42,
    fontWeight: '900',
    lineHeight: 46,
    textShadowColor: withAlpha(NAV_CYAN, 0.9),
    textShadowRadius: 12,
    textShadowOffset: { width: 0, height: 0 },
  },
  bannerDistance: {
    marginTop: 2,
    color: palette.white,
    fontSize: 15,
    fontWeight: '700',
    letterSpacing: 0.2,
  },
  bannerText: { flex: 1, minWidth: 0, paddingRight: spacing.xs },
  bannerInstruction: { color: palette.white, fontSize: 20, fontWeight: '800', lineHeight: 24 },
  bannerStreet: { color: '#A8B8C8', fontSize: 13, fontWeight: '600', marginTop: 3 },
  muteButton: {
    width: 40,
    height: 40,
    borderRadius: 20,
    alignItems: 'center',
    justifyContent: 'center',
    alignSelf: 'flex-start',
    marginTop: 2,
    backgroundColor: withAlpha(NAV_CYAN, 0.1),
    borderWidth: 1,
    borderColor: withAlpha(NAV_CYAN, 0.4),
  },
  muteButtonMuted: { backgroundColor: withAlpha(NAV_RED, 0.14), borderColor: withAlpha(NAV_RED, 0.5) },
  thenPill: {
    position: 'absolute',
    alignSelf: 'center',
    bottom: -14,
    maxWidth: '86%',
    paddingVertical: 6,
    paddingHorizontal: spacing.lg,
    borderRadius: radius.pill,
    backgroundColor: withAlpha(NAV_GLASS, 0.96),
    borderWidth: 1.2,
    borderColor: withAlpha(NAV_CYAN, 0.55),
  },
  thenText: { color: '#CFE9F5', fontSize: 12, fontWeight: '600', textAlign: 'center' },
  thenStrong: { color: NAV_CYAN, fontWeight: '800' },
  noticeText: {
    marginTop: spacing.xs,
    marginHorizontal: spacing.md,
    color: palette.amber,
    fontSize: 11,
    fontWeight: '700',
    textAlign: 'center',
  },
  cockpit: {
    position: 'absolute',
    left: 0,
    right: 0,
    bottom: 0,
    paddingTop: spacing.lg,
    paddingHorizontal: spacing.lg,
    borderTopLeftRadius: 24,
    borderTopRightRadius: 24,
    borderWidth: 1,
    borderBottomWidth: 0,
    borderColor: withAlpha(NAV_CYAN, 0.4),
    backgroundColor: 'rgba(7, 13, 25, 0.94)',
  },
  cockpitTop: { flexDirection: 'row', alignItems: 'center', gap: spacing.md },
  demoWrap: { position: 'relative', marginRight: 2 },
  demoButton: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 7,
    minHeight: 42,
    paddingVertical: 10,
    paddingHorizontal: spacing.lg,
    borderRadius: radius.pill,
    backgroundColor: NAV_CYAN,
  },
  demoButtonActive: { backgroundColor: NAV_CYAN },
  demoText: { color: NAV_DEEP, fontSize: 13, fontWeight: '900' },
  multiplierBadge: {
    position: 'absolute',
    top: -8,
    right: -8,
    minWidth: 30,
    height: 24,
    paddingHorizontal: 7,
    borderRadius: radius.pill,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: NAV_DEEP,
    borderWidth: 1.5,
    borderColor: NAV_CYAN,
  },
  multiplierText: { color: NAV_CYAN, fontSize: 11, fontWeight: '900' },
  metricsRow: { flex: 1, flexDirection: 'row', alignItems: 'center', gap: spacing.xs },
  metric: { flex: 1, minWidth: 0, alignItems: 'center' },
  metricLabel: {
    width: '100%',
    color: palette.slate,
    fontSize: 9.5,
    fontWeight: '800',
    letterSpacing: 0.4,
    textTransform: 'uppercase',
    textAlign: 'center',
  },
  metricValue: {
    marginTop: 3,
    color: palette.white,
    fontSize: 18,
    fontWeight: '900',
    textAlign: 'center',
  },
  metricValueAccent: {
    color: NAV_CYAN,
    fontSize: 20,
    textShadowColor: withAlpha(NAV_CYAN, 0.8),
    textShadowRadius: 8,
    textShadowOffset: { width: 0, height: 0 },
  },
  speedText: {
    marginTop: spacing.sm,
    color: '#A8B8C8',
    fontSize: 11,
    fontWeight: '700',
    textAlign: 'center',
  },
  routeLabel: { color: palette.slate, fontWeight: '600' },
  exitButton: {
    marginTop: spacing.md,
    minHeight: 42,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    borderRadius: radius.md,
    borderWidth: 1.5,
    borderColor: withAlpha(NAV_RED, 0.75),
    backgroundColor: withAlpha('#2A0E12', 0.85),
  },
  exitText: { color: NAV_RED, fontSize: 14, fontWeight: '900' },
});
