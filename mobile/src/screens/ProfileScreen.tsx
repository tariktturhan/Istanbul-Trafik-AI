import { Car, Check, Leaf, Pencil, Plus, Trash2, X, Zap } from 'lucide-react-native';
import { useEffect, useMemo, useRef, useState, type ComponentType, type ReactNode } from 'react';
import {
  PanResponder,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
  type LayoutChangeEvent,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { useApp } from '../context/AppContext';
import type { RootScreenProps } from '../navigation/types';
import { getVehicleCatalog } from '../services/api';
import {
  CONSUMPTION_PRESETS,
  CONSUMPTION_RANGE,
  catalogConsumption,
  catalogIdOf,
  consumptionClassOf,
  consumptionUnit,
  displayVehicleName,
  FUEL_OPTIONS,
  fuelLabel,
  isElectric,
  linkFromCatalog,
  MAX_PROFILES,
  newProfileId,
  ratedCo2GramsPerKm,
  VEHICLE_CATEGORIES,
  type CatalogLink,
  type CategoryId,
  type ConsumptionClass,
  type VehicleProfile,
} from '../services/vehicleProfiles';
import { colors, glow, palette, radius, spacing, typography, withAlpha } from '../theme';
import type { CatalogVehicleEntry, FuelKind } from '../types/api';

const CLASS_LABEL: Record<ConsumptionClass, string> = {
  low: 'Düşük',
  mid: 'Ortalama',
  high: 'Yüksek',
};

const CLASS_BADGE: Record<ConsumptionClass, string> = {
  low: 'Şehir Dostu Sürücü',
  mid: 'Dengeli Sürüş',
  high: 'Yüksek Tüketim',
};

const CATEGORY_ICON: Record<CategoryId, ComponentType<{ size?: number; color?: string }>> = {
  ekonomik: Car,
  aile: Car,
  sportif: Car,
  suv: Car,
  elektrik: Zap,
};

interface Draft {
  id: string | null;
  createdAt: number | null;
  name: string;
  category: CategoryId;
  fuel: FuelKind;
  consumption: number;
  link: CatalogLink | null;
}

function blankDraft(): Draft {
  return {
    id: null,
    createdAt: null,
    name: '',
    category: 'ekonomik',
    fuel: 'benzin',
    consumption: CONSUMPTION_PRESETS.benzin.mid,
    link: null,
  };
}

function draftFrom(profile: VehicleProfile): Draft {
  return {
    id: profile.id,
    createdAt: profile.createdAt,
    name: profile.name,
    category: profile.category,
    fuel: profile.fuel,
    consumption: profile.consumption,
    link: profile.catalog ?? null,
  };
}

function round1(value: number): number {
  return Math.round(value * 10) / 10;
}

function formatTripDate(timestamp: number): string {
  const date = new Date(timestamp);
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${pad(date.getDate())}.${pad(date.getMonth() + 1)} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

export function ProfileScreen({ navigation }: RootScreenProps<'Profile'>) {
  const {
    vehicles,
    activeVehicle,
    vehiclesLoaded,
    upsertVehicle,
    removeVehicle,
    setActiveVehicle,
    trips,
    deleteTrip,
    clearTrips,
  } = useApp();

  const [draft, setDraft] = useState<Draft>(blankDraft);
  const dirty = useRef(false);
  const [message, setMessage] = useState<string | null>(null);

  // The saved profiles load asynchronously; show the active one once they arrive, unless the user has started editing.
  useEffect(() => {
    if (!vehiclesLoaded || dirty.current) return;
    if (activeVehicle) setDraft(draftFrom(activeVehicle));
  }, [vehiclesLoaded, activeVehicle]);

  const electric = isElectric(draft.fuel);
  const range = CONSUMPTION_RANGE[draft.fuel];
  const unit = consumptionUnit(draft.fuel);
  const currentClass = consumptionClassOf(draft.fuel, draft.consumption);
  const officialCo2 = draft.link?.officialCo2 ?? null;
  const co2 = officialCo2 ?? ratedCo2GramsPerKm(draft.fuel, draft.consumption);

  function update(patch: Partial<Draft>) {
    dirty.current = true;
    setMessage(null);
    setDraft((prev) => ({ ...prev, ...patch }));
  }

  function selectCategory(id: CategoryId) {
    const category = VEHICLE_CATEGORIES.find((c) => c.id === id);
    if (!category) return;
    if (category.electric && draft.fuel !== 'elektrik') {
      update({ category: id, fuel: 'elektrik', consumption: CONSUMPTION_PRESETS.elektrik.mid });
    } else if (!category.electric && draft.fuel === 'elektrik') {
      update({ category: id, fuel: 'benzin', consumption: CONSUMPTION_PRESETS.benzin.mid });
    } else {
      update({ category: id });
    }
  }

  function selectFuel(fuel: FuelKind) {
    if (fuel === draft.fuel) return;
    const isElectricFuel = fuel === 'elektrik';
    update({
      fuel,
      consumption: CONSUMPTION_PRESETS[fuel].mid,
      category: isElectricFuel ? 'elektrik' : draft.category === 'elektrik' ? 'ekonomik' : draft.category,
      link: null,
    });
  }

  function selectClass(cls: ConsumptionClass) {
    update({ consumption: CONSUMPTION_PRESETS[draft.fuel][cls], link: null });
  }

  function selectCatalog(entry: CatalogVehicleEntry) {
    update({
      link: linkFromCatalog(entry),
      fuel: entry.fuel_type,
      consumption: catalogConsumption(entry),
      category: draft.category === 'elektrik' ? 'ekonomik' : draft.category,
      name: draft.name.trim() ? draft.name : `${entry.brand} ${entry.model}`,
    });
    setMessage(`Resmi katalogdan seçildi: ${entry.brand} ${entry.model} ${entry.trim}`);
  }

  function clearCatalog() {
    update({ link: null });
  }

  function save() {
    const isNew = draft.id === null;
    if (isNew && vehicles.length >= MAX_PROFILES) {
      setMessage(`En fazla ${MAX_PROFILES} araç ekleyebilirsiniz.`);
      return;
    }
    const id = draft.id ?? newProfileId();
    const profile: VehicleProfile = {
      id,
      name: draft.name.trim(),
      category: draft.category,
      fuel: draft.fuel,
      consumption: round1(draft.consumption),
      createdAt: draft.createdAt ?? Date.now(),
      catalog: draft.link,
    };
    upsertVehicle(profile);
    setActiveVehicle(id);
    dirty.current = false;
    setDraft(draftFrom(profile));
    setMessage('Araç kaydedildi ve aktif seçildi.');
  }

  function editProfile(profile: VehicleProfile) {
    dirty.current = false;
    setDraft(draftFrom(profile));
    setMessage(null);
  }

  function deleteProfile(profile: VehicleProfile) {
    removeVehicle(profile.id);
    if (draft.id === profile.id) {
      dirty.current = false;
      setDraft(blankDraft());
    }
  }

  function startNewVehicle() {
    dirty.current = false;
    setDraft(blankDraft());
    setMessage(null);
  }

  const selectedCategory = VEHICLE_CATEGORIES.find((c) => c.id === draft.category);

  return (
    <View style={styles.root}>
      <SafeAreaView edges={['top']} style={styles.safe}>
        <View style={styles.headerRow}>
          <View style={styles.headerTitle}>
            <Text style={styles.title}>Profil & Garajım</Text>
            <Text style={styles.subtitle}>Aracını seç, rotana özel yakıt ve karbon analizini aç.</Text>
          </View>
          <Pressable style={styles.saveButton} onPress={save} accessibilityRole="button" accessibilityLabel="Aracı kaydet">
            <Text style={styles.saveButtonText}>Kaydet</Text>
          </Pressable>
          <Pressable
            style={styles.closeButton}
            onPress={() => navigation.goBack()}
            accessibilityRole="button"
            accessibilityLabel="Kapat"
          >
            <X size={18} color={colors.textSecondary} />
          </Pressable>
        </View>

        <ScrollView contentContainerStyle={styles.content} showsVerticalScrollIndicator={false}>
          {message ? <Text style={styles.message}>{message}</Text> : null}

          <Text style={styles.sectionLabel}>Araç Tipi</Text>
          <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.carousel}>
            {VEHICLE_CATEGORIES.map((category) => {
              const selected = category.id === draft.category;
              const Icon = CATEGORY_ICON[category.id];
              return (
                <Pressable
                  key={category.id}
                  onPress={() => selectCategory(category.id)}
                  style={[styles.categoryCard, selected && styles.categoryCardActive, selected && glow(palette.emerald, 0.6)]}
                  accessibilityRole="button"
                  accessibilityState={{ selected }}
                >
                  <Icon size={36} color={selected ? palette.emerald : colors.textSecondary} />
                  <Text style={[styles.categoryText, selected && styles.categoryTextActive]} numberOfLines={1}>
                    {category.label}
                  </Text>
                </Pressable>
              );
            })}
          </ScrollView>

          <Text style={styles.sectionLabel}>Marka / Model / Donanım</Text>
          <CatalogPicker
            selected={draft.link}
            onSelect={selectCatalog}
            onManual={clearCatalog}
          />

          <TextInput
            value={draft.name}
            onChangeText={(name) => update({ name })}
            placeholder={`Araç adı (örn. ${selectedCategory?.label ?? 'Arabam'})`}
            placeholderTextColor={colors.textMuted}
            style={styles.input}
            maxLength={40}
            accessibilityLabel="Araç adı"
          />

          <Text style={styles.sectionLabel}>Yakıt Tipi</Text>
          <View style={styles.chipRow}>
            {FUEL_OPTIONS.map((option) => (
              <Chip
                key={option.id}
                label={option.label}
                active={option.id === draft.fuel}
                onPress={() => selectFuel(option.id)}
              />
            ))}
          </View>

          <Text style={styles.sectionLabel}>{electric ? 'Enerji Tüketimi Sınıfı' : 'Motor / Tüketim Sınıfı'}</Text>
          <View style={styles.classRow}>
            {(['low', 'mid', 'high'] as const).map((cls) => (
              <Pressable
                key={cls}
                onPress={() => selectClass(cls)}
                style={[styles.classChip, currentClass === cls && styles.classChipActive]}
                accessibilityRole="button"
                accessibilityState={{ selected: currentClass === cls }}
              >
                <Text style={[styles.classLabel, currentClass === cls && styles.classLabelActive]}>{CLASS_LABEL[cls]}</Text>
                <Text style={[styles.classValue, currentClass === cls && styles.classLabelActive]}>
                  {`${CONSUMPTION_PRESETS[draft.fuel][cls].toFixed(1)} ${unit}`}
                </Text>
              </Pressable>
            ))}
          </View>

          <ConsumptionSlider
            min={range.min}
            max={range.max}
            value={draft.consumption}
            onChange={(consumption) => update({ consumption: round1(consumption), link: null })}
          />

          <View style={styles.identityCard}>
            <Text style={styles.identityTitle}>Araç Kimlik Kartı</Text>
            <View style={styles.identityRow}>
              <Text style={styles.identityKey}>Ortalama Tüketim</Text>
              <Text style={styles.identityValue}>{`${draft.consumption.toFixed(1)} ${unit}`}</Text>
            </View>
            <View style={styles.identityRow}>
              <Text style={styles.identityKey}>{officialCo2 !== null ? 'CO₂ (resmi)' : 'CO₂ Faktörü'}</Text>
              <Text style={styles.identityValue}>
                {co2 === null ? 'Egzoz emisyonu yok' : `${co2} g/km`}
              </Text>
            </View>
            <View style={styles.identityFooter}>
              <Text style={styles.identityFuel} numberOfLines={1}>
                {fuelLabel(draft.fuel)}
              </Text>
              <View style={styles.badge}>
                {electric ? <Leaf size={12} color={palette.emerald} /> : null}
                <Text style={styles.badgeText}>{CLASS_BADGE[currentClass]}</Text>
              </View>
            </View>
          </View>

          <Text style={styles.sectionLabel}>
            {`Kayıtlı Araçlar (${vehicles.length}/${MAX_PROFILES})`}
          </Text>
          {vehicles.length === 0 ? (
            <Text style={styles.empty}>Henüz araç eklenmedi. Yukarıdan bir araç oluşturup kaydedin.</Text>
          ) : (
            vehicles.map((profile) => {
              const isActive = profile.id === activeVehicle?.id;
              return (
                <View key={profile.id} style={[styles.vehicleRow, isActive && styles.vehicleRowActive]}>
                  <View style={styles.vehicleInfo}>
                    <Text style={styles.vehicleName} numberOfLines={1}>
                      {displayVehicleName(profile)}
                    </Text>
                    <Text style={styles.vehicleMeta} numberOfLines={1}>
                      {`${fuelLabel(profile.fuel)} · ${profile.consumption.toFixed(1)} ${consumptionUnit(profile.fuel)}`}
                    </Text>
                  </View>
                  {isActive ? (
                    <View style={styles.activeBadge}>
                      <Check size={12} color={palette.emerald} />
                      <Text style={styles.activeText}>Aktif</Text>
                    </View>
                  ) : (
                    <IconButton label="Aktif yap" onPress={() => setActiveVehicle(profile.id)}>
                      <Check size={16} color={colors.primary} />
                    </IconButton>
                  )}
                  <IconButton label="Düzenle" onPress={() => editProfile(profile)}>
                    <Pencil size={16} color={colors.primary} />
                  </IconButton>
                  <IconButton label="Sil" onPress={() => deleteProfile(profile)}>
                    <Trash2 size={16} color={palette.coral} />
                  </IconButton>
                </View>
              );
            })
          )}
          {vehicles.length < MAX_PROFILES ? (
            <Pressable style={styles.newButton} onPress={startNewVehicle} accessibilityRole="button">
              <Plus size={16} color={colors.primary} />
              <Text style={styles.newButtonText}>Yeni araç ekle</Text>
            </Pressable>
          ) : null}

          <Text style={styles.sectionLabel}>{`Aranan Rotalar (${trips.length})`}</Text>
          {trips.length === 0 ? (
            <Text style={styles.empty}>Rota aradığınızda burada görünür.</Text>
          ) : (
            <>
              {trips.map((trip) => (
                <View key={trip.id} style={styles.tripRow}>
                  <View style={styles.tripInfo}>
                    <Text style={styles.tripRoute} numberOfLines={1}>
                      {`${trip.originLabel} → ${trip.destinationLabel}`}
                    </Text>
                    <Text style={styles.tripMeta} numberOfLines={1}>
                      {`${formatTripDate(trip.searchedAt)} · ${trip.distanceKm.toFixed(1)} km`}
                      {trip.energyKwh !== null
                        ? ` · ${trip.energyKwh.toFixed(2)} kWh`
                        : trip.fuelLitres !== null
                          ? ` · ${trip.fuelLitres.toFixed(2)} L`
                          : ''}
                      {trip.co2Kg !== null ? ` · ${trip.co2Kg.toFixed(2)} kg CO₂` : ''}
                    </Text>
                    {trip.vehicleName ? (
                      <Text style={styles.tripVehicle} numberOfLines={1}>{trip.vehicleName}</Text>
                    ) : null}
                  </View>
                  <IconButton label="Rotayı sil" onPress={() => deleteTrip(trip.id)}>
                    <Trash2 size={16} color={palette.coral} />
                  </IconButton>
                </View>
              ))}
              <Pressable style={styles.clearHistory} onPress={clearTrips} accessibilityRole="button">
                <Text style={styles.clearHistoryText}>Geçmişi temizle</Text>
              </Pressable>
            </>
          )}
          <Text style={styles.footnote}>
            Tüketim ve CO₂ değerleri tahminidir. Geçmiş yalnızca aranan rotaları listeler, gerçekten sürülen yolları değil.
          </Text>
        </ScrollView>
      </SafeAreaView>
    </View>
  );
}

function uniqueSorted(values: string[]): string[] {
  return Array.from(new Set(values)).sort((a, b) => a.localeCompare(b, 'tr'));
}

function consumptionText(entry: CatalogVehicleEntry): string {
  const { combined_l_per_100km_min: lo, combined_l_per_100km_max: hi } = entry;
  const range = lo === hi ? lo.toFixed(1) : `${lo.toFixed(1)}–${hi.toFixed(1)}`;
  const co2 = entry.co2_g_per_km_min === null ? '' : ` · ${Math.round(entry.co2_g_per_km_min)} g/km`;
  return `${fuelLabel(entry.fuel_type)} · ${range} L/100km${co2}`;
}

/** Brand → model → trim picker over the official catalog. Manual entry is always available. */
function CatalogPicker({
  selected,
  onSelect,
  onManual,
}: {
  selected: CatalogLink | null;
  onSelect: (entry: CatalogVehicleEntry) => void;
  onManual: () => void;
}) {
  const [entries, setEntries] = useState<CatalogVehicleEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const [brand, setBrand] = useState<string | null>(selected?.brand ?? null);
  const [model, setModel] = useState<string | null>(selected?.model ?? null);

  useEffect(() => {
    let active = true;
    getVehicleCatalog().then((result) => {
      if (!active) return;
      setEntries(result.data);
      setFailed(result.source === 'fallback');
      setLoading(false);
    });
    return () => {
      active = false;
    };
  }, []);

  // Follow the saved link (or its absence after manual entry); browsing brands alone leaves it alone.
  useEffect(() => {
    setBrand(selected?.brand ?? null);
    setModel(selected?.model ?? null);
  }, [selected?.brand, selected?.model]);

  const brands = useMemo(() => uniqueSorted(entries.map((e) => e.brand)), [entries]);
  const models = useMemo(
    () => (brand ? uniqueSorted(entries.filter((e) => e.brand === brand).map((e) => e.model)) : []),
    [entries, brand],
  );
  const trims = useMemo(
    () => (brand && model ? entries.filter((e) => e.brand === brand && e.model === model) : []),
    [entries, brand, model],
  );

  if (loading) return <Text style={styles.empty}>Resmi katalog yükleniyor…</Text>;

  return (
    <View>
      {failed ? <Text style={styles.empty}>Katalog şu an alınamadı. Değerleri elle girebilirsiniz.</Text> : null}
      <View style={styles.chipRow}>
        {brands.map((name) => (
          <Chip
            key={name}
            label={name}
            active={name === brand}
            onPress={() => {
              setBrand(name);
              setModel(null);
            }}
          />
        ))}
        <Chip label="Listede yok — manuel" active={false} onPress={onManual} />
      </View>
      {brand ? (
        <View style={[styles.chipRow, styles.pickerGap]}>
          {models.map((name) => (
            <Chip key={name} label={name} active={name === model} onPress={() => setModel(name)} />
          ))}
        </View>
      ) : null}
      {brand && model ? (
        <View style={styles.trimList}>
          {trims.map((entry) => {
            const active = selected?.catalogId === catalogIdOf(entry);
            return (
              <Pressable
                key={catalogIdOf(entry)}
                onPress={() => onSelect(entry)}
                style={[styles.trimRow, active && styles.chipActive]}
                accessibilityRole="button"
                accessibilityState={{ selected: active }}
              >
                <Text style={[styles.trimName, active && styles.chipTextActive]} numberOfLines={2}>
                  {entry.trim}
                </Text>
                <Text style={styles.trimMeta}>{consumptionText(entry)}</Text>
              </Pressable>
            );
          })}
        </View>
      ) : null}
      {selected ? (
        <Text style={styles.pickerSelected}>{`Seçili: ${selected.brand} ${selected.model} ${selected.trim}`}</Text>
      ) : null}
    </View>
  );
}

function Chip({ label, active, onPress }: { label: string; active: boolean; onPress: () => void }) {
  return (
    <Pressable
      onPress={onPress}
      style={[styles.chip, active && styles.chipActive, active && glow(palette.emerald, 0.5)]}
      accessibilityRole="button"
      accessibilityState={{ selected: active }}
    >
      <Text style={[styles.chipText, active && styles.chipTextActive]}>{label}</Text>
    </Pressable>
  );
}

function IconButton({ label, onPress, children }: { label: string; onPress: () => void; children: ReactNode }) {
  return (
    <Pressable onPress={onPress} style={styles.iconButton} hitSlop={6} accessibilityRole="button" accessibilityLabel={label}>
      {children}
    </Pressable>
  );
}

/** Drag-or-tap slider on a plain View; values snap to 0.1. */
function ConsumptionSlider({
  min,
  max,
  value,
  onChange,
}: {
  min: number;
  max: number;
  value: number;
  onChange: (value: number) => void;
}) {
  const [width, setWidth] = useState(0);
  const widthRef = useRef(0);
  const bounds = useRef({ min, max, onChange });
  bounds.current = { min, max, onChange };

  const responder = useMemo(() => {
    const apply = (x: number) => {
      const w = widthRef.current;
      if (w <= 0) return;
      const { min: lo, max: hi, onChange: emit } = bounds.current;
      const ratio = Math.min(1, Math.max(0, x / w));
      emit(lo + ratio * (hi - lo));
    };
    return PanResponder.create({
      onStartShouldSetPanResponder: () => true,
      onMoveShouldSetPanResponder: () => true,
      onPanResponderGrant: (event) => apply(event.nativeEvent.locationX),
      onPanResponderMove: (event) => apply(event.nativeEvent.locationX),
    });
  }, []);

  const onLayout = (event: LayoutChangeEvent) => {
    widthRef.current = event.nativeEvent.layout.width;
    setWidth(event.nativeEvent.layout.width);
  };

  const ratio = max > min ? Math.min(1, Math.max(0, (value - min) / (max - min))) : 0;
  const thumbLeft = ratio * width;

  return (
    <View style={styles.sliderWrap}>
      <View style={styles.sliderTouch} onLayout={onLayout} {...responder.panHandlers}>
        <View style={styles.sliderTrack} />
        <View style={[styles.sliderFill, { width: thumbLeft }]} />
        <View style={[styles.sliderThumb, { left: thumbLeft - 11 }]} />
      </View>
      <View style={styles.sliderLabels}>
        <Text style={styles.sliderEnd}>{`${min}`}</Text>
        <Text style={styles.sliderEnd}>{`${max}`}</Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.background },
  safe: { flex: 1 },
  headerRow: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm, paddingHorizontal: spacing.lg, paddingTop: spacing.sm },
  headerTitle: { flex: 1, minWidth: 0 },
  title: { color: colors.text, fontSize: 24, fontWeight: '800' },
  subtitle: { color: colors.textSecondary, fontSize: 12, marginTop: 2 },
  saveButton: {
    paddingVertical: 8,
    paddingHorizontal: spacing.md,
    borderRadius: radius.pill,
    borderWidth: 1.5,
    borderColor: palette.cyan,
    backgroundColor: withAlpha(palette.cyan, 0.1),
  },
  saveButtonText: { color: palette.cyan, fontWeight: '800', fontSize: 13 },
  closeButton: { width: 36, height: 36, borderRadius: 18, alignItems: 'center', justifyContent: 'center', backgroundColor: withAlpha('#151E32', 0.9) },
  content: { paddingHorizontal: spacing.lg, paddingTop: spacing.lg, paddingBottom: spacing.xxl },
  message: { color: palette.emerald, fontSize: 12, fontWeight: '700', marginBottom: spacing.sm },
  sectionLabel: { color: colors.text, fontSize: 14, fontWeight: '800', marginTop: spacing.lg, marginBottom: spacing.sm },
  carousel: { gap: spacing.md, paddingVertical: spacing.xs },
  categoryCard: {
    width: 130,
    height: 120,
    borderRadius: radius.lg,
    alignItems: 'center',
    justifyContent: 'center',
    gap: spacing.sm,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: withAlpha('#151E32', 0.9),
  },
  categoryCardActive: { borderColor: palette.emerald, backgroundColor: withAlpha(palette.emerald, 0.1) },
  categoryText: { color: colors.textSecondary, fontSize: 12, fontWeight: '700' },
  categoryTextActive: { color: colors.text },
  input: {
    marginTop: spacing.md,
    paddingVertical: 10,
    paddingHorizontal: spacing.md,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    color: colors.text,
    backgroundColor: withAlpha('#151E32', 0.9),
    fontSize: 14,
  },
  chipRow: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm },
  chip: {
    paddingVertical: 8,
    paddingHorizontal: spacing.md,
    borderRadius: radius.pill,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: withAlpha('#151E32', 0.9),
  },
  chipActive: { borderColor: palette.emerald, backgroundColor: withAlpha(palette.emerald, 0.12) },
  chipText: { color: colors.textSecondary, fontSize: 13, fontWeight: '700' },
  chipTextActive: { color: palette.emerald },
  classRow: { flexDirection: 'row', gap: spacing.sm },
  classChip: {
    flex: 1,
    alignItems: 'center',
    paddingVertical: spacing.sm,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: withAlpha('#151E32', 0.9),
  },
  classChipActive: { borderColor: palette.cyan, backgroundColor: withAlpha(palette.cyan, 0.1) },
  classLabel: { color: colors.textSecondary, fontSize: 13, fontWeight: '800' },
  classValue: { color: colors.textMuted, fontSize: 11, fontWeight: '600', marginTop: 2 },
  classLabelActive: { color: palette.cyan },
  sliderWrap: { marginTop: spacing.md },
  sliderTouch: { height: 34, justifyContent: 'center' },
  sliderTrack: { height: 6, borderRadius: 3, backgroundColor: colors.track },
  sliderFill: { position: 'absolute', left: 0, height: 6, borderRadius: 3, backgroundColor: palette.cyan },
  sliderThumb: {
    position: 'absolute',
    top: 6,
    width: 22,
    height: 22,
    borderRadius: 11,
    backgroundColor: palette.cyan,
    borderWidth: 3,
    borderColor: colors.background,
  },
  sliderLabels: { flexDirection: 'row', justifyContent: 'space-between' },
  sliderEnd: { color: colors.textMuted, fontSize: 11, fontWeight: '600' },
  identityCard: {
    marginTop: spacing.lg,
    padding: spacing.lg,
    borderRadius: radius.lg,
    borderWidth: 1.5,
    borderColor: withAlpha(palette.emerald, 0.6),
    backgroundColor: withAlpha('#151E32', 0.95),
    ...glow(palette.emerald, 0.4),
  },
  identityTitle: { color: colors.text, fontSize: 17, fontWeight: '800', marginBottom: spacing.sm },
  identityRow: { flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 4 },
  identityKey: { color: colors.textSecondary, fontSize: 14 },
  identityValue: { color: colors.text, fontSize: 14, fontWeight: '800' },
  identityFooter: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: spacing.sm, gap: spacing.sm },
  identityFuel: { flexShrink: 1, color: colors.textSecondary, fontSize: 12, fontWeight: '600' },
  badge: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    paddingVertical: 3,
    paddingHorizontal: spacing.sm,
    borderRadius: radius.pill,
    borderWidth: 1,
    borderColor: withAlpha(palette.emerald, 0.6),
    backgroundColor: withAlpha(palette.emerald, 0.12),
  },
  badgeText: { color: palette.emerald, fontSize: 11, fontWeight: '800' },
  empty: { ...typography.caption, color: colors.textSecondary },
  vehicleRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.xs,
    padding: spacing.sm,
    marginBottom: spacing.xs,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: withAlpha('#151E32', 0.9),
  },
  vehicleRowActive: { borderColor: withAlpha(palette.emerald, 0.6) },
  vehicleInfo: { flex: 1, minWidth: 0 },
  vehicleName: { color: colors.text, fontSize: 14, fontWeight: '800' },
  vehicleMeta: { color: colors.textSecondary, fontSize: 12, marginTop: 1 },
  activeBadge: { flexDirection: 'row', alignItems: 'center', gap: 3, paddingHorizontal: 6 },
  activeText: { color: palette.emerald, fontSize: 12, fontWeight: '800' },
  iconButton: { width: 32, height: 32, borderRadius: 16, alignItems: 'center', justifyContent: 'center' },
  newButton: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    minHeight: 40,
    marginTop: spacing.xs,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.primary,
    backgroundColor: withAlpha(colors.primary, 0.08),
  },
  newButtonText: { color: colors.primary, fontWeight: '800', fontSize: 13 },
  tripRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.xs,
    padding: spacing.sm,
    marginBottom: spacing.xs,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: withAlpha('#151E32', 0.9),
  },
  tripInfo: { flex: 1, minWidth: 0 },
  tripRoute: { color: colors.text, fontSize: 13, fontWeight: '700' },
  tripMeta: { color: colors.textSecondary, fontSize: 11, marginTop: 2 },
  tripVehicle: { color: colors.textMuted, fontSize: 11, marginTop: 1 },
  clearHistory: { alignSelf: 'center', marginTop: spacing.sm, padding: spacing.sm },
  clearHistoryText: { color: palette.coral, fontSize: 12, fontWeight: '700' },
  pickerGap: { marginTop: spacing.sm },
  trimList: { marginTop: spacing.sm, gap: spacing.xs },
  trimRow: {
    padding: spacing.sm,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: withAlpha('#151E32', 0.9),
  },
  trimName: { color: colors.textSecondary, fontSize: 13, fontWeight: '700' },
  trimMeta: { color: colors.textMuted, fontSize: 11, marginTop: 2 },
  pickerSelected: { color: palette.emerald, fontSize: 12, fontWeight: '700', marginTop: spacing.sm },
  footnote: { ...typography.caption, color: colors.textMuted, marginTop: spacing.lg, textAlign: 'center' },
});
