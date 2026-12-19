"""Bağımsız trafik hızı tahmin modülü — xgb_v003_traffic_only (eğitim kodundan bağımsız; yalnızca numpy/pandas/xgboost).

    from app.inference.predictor import TrafficPredictor, ParquetHistory
    p = TrafficPredictor(history=ParquetHistory("data/processed/traffic_parquet"))
    out = p.predict(["sxk8zb"], issue_time="2024-11-10 13:00")        # +1h, +3h, +6h

Zaman semantiği (feature_contract.json; DOĞRULANMAMIŞ varsayımlar):
  DATE_TIME = t ↔ ölçüm aralığı [t, t+1h). Tahmin anı (issue_time) = t + 1h, yani t saati tamamlandıktan sonra.
  issue_time verilirse t = floor(issue_time, saat) − 1h (son tamamlanmış saat). Hedef: [t+h, t+h+1h).
  Saat dilimi: naive girdiler Europe/Istanbul kabul edilir; tz bilgili girdiler Europe/Istanbul'a çevrilir.
  Çıktı birimi km/h; geohash hücresinin ortalama hızı (yön ayrımı yok; yol segmenti değil).

Güvenli davranış:
  - Model, kodlama ve sözleşme dosyaları manifestteki SHA-256 ile doğrulanır; uyuşmazlıkta yükleme reddedilir.
  - Geçersiz / bilinmeyen / uygun olmayan hücre → error/... (tahmin yok) + remediation.
  - t saatinde gözlem yok → status "error/no_observation_at_reference_hour" (model bu durumla eğitilmedi).
  - Diğer eksik geçmiş saatler → ilgili özellik NaN (eğitimdeki gibi) + missing_features, history_gaps, quality_flags.
  - Gelecek verisi engeli: kaynaktan yalnızca [t−168h, t] istenir; kaynak t sonrası satır döndürürse FutureDataAccessError.
    ParquetHistory(max_time=...) ile mutlak bir üst sınır da konabilir (ör. kilitli test dönemini hiç açmamak için).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "inference_config.json").read_text(encoding="utf-8"))
MODEL_VERSION = "xgb_v003_traffic_only"
TZ = CONFIG["timezone"]["local"]
GEOHASH_RE = re.compile(r"^[0-9b-hjkmnp-z]{6}$")  # geohash base32 (a, i, l, o yok), precision 6


def _read_cell_encoding(registry: Path) -> pd.DataFrame:
    """CSV-first cell table so Windows App Control blocks on pyarrow still allow serving."""
    csv_path = registry / "cell_encoding.csv"
    parquet_path = registry / "cell_encoding.parquet"
    if csv_path.is_file():
        return pd.read_csv(csv_path)
    try:
        return pd.read_parquet(parquet_path)
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            f"cell_encoding okunamadı ({exc}). pyarrow engelliysa {csv_path.name} ekleyin."
        ) from exc

REMEDIATION = {
    "error/invalid_geohash": "6 karakterli geohash (precision 6, base32) gönderin; ör. 'sxk8zb'.",
    "error/unknown_cell": "Bu geohash dondurulmuş 2.458 hücrelik İBB envanterinde yok. Hücreyi /cells listesinden seçin veya en yakın "
                          "envanter hücresini kullanın; yeni hücre için model yeniden eğitilmelidir (bu sürümde yapılmaz).",
    "error/ineligible_cell": "Hücre envanterde var ama P1 train döneminde kapsaması < %50; model bu hücreyle eğitilmedi ve doğrulanmadı. "
                             "Komşu uygun hücreyi kullanın.",
    "error/no_observation_at_reference_hour": "Son tamamlanmış saatin (reference_time) ölçümü yok. Veri sağlayıcının o saati yayımlamasını "
                                              "bekleyin veya daha erken bir issue_time ile tekrar deneyin.",
    "error/duplicate_history": "Geçmiş verisinde aynı geohash-saat için birden fazla kayıt var; kaynağı tekilleştirin.",
    "error/holiday_calendar_not_covered": "Tatil listesi bu tarihi kapsamıyor (holiday_list_covers). Listeyi doğrulanmış resmî tatillerle "
                                          "genişletin veya holiday_out_of_range_policy='warn' ile uyarılı tahmin alın.",
}


class IntegrityError(RuntimeError):
    pass


class FutureDataAccessError(RuntimeError):
    """Tahmin anından (reference_time t) veya mutlak üst sınırdan (max_time) sonraki veriye erişim girişimi."""


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def to_local_naive(x) -> pd.Timestamp:
    """Girdi zamanını naive Europe/Istanbul'a çevirir (naive girdiler zaten Europe/Istanbul kabul edilir)."""
    ts = pd.Timestamp(x)
    if ts is pd.NaT:
        raise ValueError(f"geçersiz zaman: {x!r}")
    return ts.tz_convert(TZ).tz_localize(None) if ts.tzinfo is not None else ts


# --------------------------------------------------------------------------- geçmiş veri kaynakları


def _check_window(end: pd.Timestamp, max_time: pd.Timestamp | None):
    if max_time is not None and end > max_time:
        raise FutureDataAccessError(f"istenen bitiş {end} > izin verilen üst sınır {max_time}")


class ParquetHistory:
    """data/processed/traffic_parquet (year=/month= bölümlü) üzerinden geçmiş ölçümler.

    Yalnızca istenen [start, end] aralığının ayları açılır (bölüm budaması); DATE_TIME istatistikleri sayesinde aralık dışı
    row-group'lar da okunmaz. max_time verilirse bu andan sonrasını isteyen her çağrı FutureDataAccessError verir.
    access_log her isteğin (start, end) aralığını tutar (denetim/test için).
    """

    def __init__(self, root: str | Path, max_time=None):
        try:
            import pyarrow.dataset as ds
        except ImportError as exc:  # pragma: no cover — App Control / missing pyarrow
            raise ImportError(
                "ParquetHistory requires pyarrow.dataset; use DataFrameHistory/CSV when App Control blocks pyarrow"
            ) from exc

        self.ds = ds.dataset(str(root), format="parquet", partitioning="hive")
        self.max_time = None if max_time is None else to_local_naive(max_time)
        self.access_log: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    @staticmethod
    def partition_filter(start: pd.Timestamp, end: pd.Timestamp):
        try:
            import pyarrow.compute as pc
        except ImportError as exc:  # pragma: no cover
            raise ImportError("ParquetHistory.partition_filter requires pyarrow.compute") from exc

        f = None
        for m in pd.period_range(start.to_period("M"), end.to_period("M"), freq="M"):
            e = (pc.field("year") == m.year) & (pc.field("month") == m.month)
            f = e if f is None else f | e
        return f

    def get(self, geohashes: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        try:
            import pyarrow.compute as pc
        except ImportError as exc:  # pragma: no cover
            raise ImportError("ParquetHistory.get requires pyarrow.compute") from exc

        _check_window(end, self.max_time)
        self.access_log.append((start, end))
        t = pc.field("DATE_TIME")
        f = (self.partition_filter(start, end) & (t >= start.to_pydatetime()) & (t <= end.to_pydatetime())
             & pc.field("GEOHASH").isin(list(geohashes)))
        df = self.ds.to_table(columns=["GEOHASH", "DATE_TIME", "AVERAGE_SPEED", "NUMBER_OF_VEHICLES"], filter=f).to_pandas()
        return df.rename(columns={"GEOHASH": "geohash"})


class DataFrameHistory:
    """Kullanıcının verdiği geçmiş: sütunlar geohash, DATE_TIME, AVERAGE_SPEED, NUMBER_OF_VEHICLES.

    get() yalnızca [start, end] satırlarını döndürür; t sonrası satırlar sayılmaz veya incelenmez. max_time verilirse tablo bu
    andan sonraki bir satır içerdiğinde oluşturma reddedilir (ör. demo fikstürünün test dönemini içermediğini garanti etmek için).
    """

    def __init__(self, df: pd.DataFrame, max_time=None):
        d = df.rename(columns={"GEOHASH": "geohash"}).copy()
        d["DATE_TIME"] = pd.to_datetime(d["DATE_TIME"])
        self.max_time = None if max_time is None else to_local_naive(max_time)
        if self.max_time is not None and (d["DATE_TIME"] > self.max_time).any():
            raise FutureDataAccessError(f"geçmiş tablosu max_time={self.max_time} sonrası satır içeriyor")
        self.df = d
        self.access_log: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def get(self, geohashes, start, end) -> pd.DataFrame:
        _check_window(end, self.max_time)
        self.access_log.append((start, end))
        d = self.df
        return d[d["geohash"].isin(geohashes) & (d["DATE_TIME"] >= start) & (d["DATE_TIME"] <= end)]


# --------------------------------------------------------------------------- sonuç


@dataclass
class Prediction:
    model_version: str
    geohash: str
    reference_time: str          # t (özelliklerin referans saati; son tamamlanmış saat)
    issue_time: str              # t + 1h
    horizon_h: int
    target_time: str             # t + h
    target_interval: str         # [t+h, t+h+1h)
    pred_speed_kmh: float | None
    unit: str = "km/h"
    timezone: str = TZ + " (naive)"
    status: str = "ok"
    remediation: str | None = None
    warnings: list[str] = field(default_factory=list)
    quality_flags: list[str] = field(default_factory=list)
    missing_features: list[str] = field(default_factory=list)
    history_coverage_168h: float | None = None
    history_coverage_24h: float | None = None
    history_gaps: list[list[str]] = field(default_factory=list)   # eksik saat aralıkları [ilk, son] (dahil), [t−168h, t]
    latest_observation_time: str | None = None
    data_age_h: float | None = None   # issue_time − (son gözlem saatinin bitişi); 0 = t saati mevcut
    holiday_calendar_covered: bool | None = None

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def gaps(mask: pd.Series) -> list[list[str]]:
    """mask: saatlik ızgarada True = eksik. Ardışık eksik saatleri [ilk, son] aralıkları olarak döndürür."""
    m = mask.to_numpy()
    if not m.any():
        return []
    idx = mask.index
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(np.int8), 0]))
    return [[str(idx[a]), str(idx[b - 1])] for a, b in zip(edges[::2], edges[1::2])]


# --------------------------------------------------------------------------- tahminci


class TrafficPredictor:
    def __init__(self, history=None, registry_dir: str | Path | None = None, holiday_policy: str | None = None):
        import xgboost as xgb

        self.reg = Path(registry_dir or CONFIG["registry_dir"])
        if not self.reg.is_absolute() and not self.reg.exists():
            self.reg = HERE.parents[1] / self.reg
        man = json.loads((self.reg / "manifest.json").read_text(encoding="utf-8"))
        if man.get("model_version") != MODEL_VERSION:
            raise IntegrityError(f"beklenmeyen model sürümü: {man.get('model_version')}")
        if _sha(self.reg / "feature_contract.json") != man["feature_contract_sha256"]:
            raise IntegrityError("feature_contract.json SHA-256 uyuşmuyor")
        if _sha(self.reg / "cell_encoding.parquet") != man["cell_encoding"]["sha256"]:
            raise IntegrityError("cell_encoding.parquet SHA-256 uyuşmuyor")
        con = json.loads((self.reg / "feature_contract.json").read_text(encoding="utf-8"))
        self.features = [f["name"] for f in sorted(con["features"], key=lambda f: f["index"])]
        if len(self.features) != 41:
            raise IntegrityError("özellik sözleşmesi 41 özellik içermiyor")
        self.models = {}
        for h in CONFIG["horizons_h"]:
            e = man["models"][f"h{h}"]
            p = self.reg / e["file"]
            if _sha(p) != e["sha256"]:
                raise IntegrityError(f"{p.name} SHA-256 uyuşmuyor")
            b = xgb.Booster(model_file=str(p))
            if b.feature_names != self.features:
                raise IntegrityError(f"{p.name} özellik sırası sözleşmeyle uyuşmuyor")
            self.models[h] = b
        self.manifest = man
        self.enc = _read_cell_encoding(self.reg).set_index("geohash")
        self.ineligible = set(CONFIG["eligibility"]["ineligible_cells"])
        self.history = history
        hol = CONFIG["public_holidays"]
        self.hol_full = set(pd.to_datetime(hol["full_day"]).normalize())
        self.hol_eve = set(pd.to_datetime(hol["half_day_eve"]).normalize())
        self.hol_range = tuple(pd.Timestamp(x) for x in CONFIG["holiday_list_covers"])
        self.holiday_policy = holiday_policy or CONFIG["holiday_out_of_range_policy"]
        if self.holiday_policy not in ("warn", "error"):
            raise ValueError("holiday_policy 'warn' veya 'error' olmalı")

    # ---- özellik üretimi (panel tanımlarıyla birebir)

    def features_for(self, s: pd.Series, v: pd.Series, t: pd.Timestamp, geohash: str, h: int) -> dict:
        """s, v: [t−168h, t] saatlik ızgarada hız ve araç (NaN = gözlem yok); son eleman t olmalı."""
        assert s.index[-1] == t and v.index[-1] == t, "ızgara t'de bitmeli"
        at = lambda ser, k: float(ser.get(t - pd.Timedelta(hours=k), np.nan))
        f: dict[str, float] = {}
        day = t.normalize()
        f["hour"], f["dayofweek"] = t.hour, t.day_of_week
        f["is_weekend"] = float(t.day_of_week >= 5)
        f["is_public_holiday"] = float(day in self.hol_full)
        f["is_holiday_eve"] = float(day in self.hol_eve)
        f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * t.hour / 24), np.cos(2 * np.pi * t.hour / 24)
        f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * t.day_of_week / 7), np.cos(2 * np.pi * t.day_of_week / 7)
        f["speed_t"] = at(s, 0)
        for k in CONFIG["speed_lags_h"]:
            f[f"speed_lag_{k}h"] = at(s, k)
        f["vehicles_t"] = at(v, 0)
        for k in CONFIG["vehicle_lags_h"]:
            f[f"vehicles_lag_{k}h"] = at(v, k)
        f["speed_diff_1h"] = f["speed_t"] - f["speed_lag_1h"]
        # Panel ile aynı aritmetik: pandas kayan pencere (artımlı) algoritması, saatlik ızgara üzerinde. Doğrudan pencere ortalaması
        # 1 float32 ulp farklı olabilir ve bölünme eşiğine denk gelen nadir satırlarda tahmini değiştirir (test edildi).
        last = lambda x: float(x.iloc[-1])
        for w in CONFIG["rolling_windows_h"]:
            f[f"speed_roll_mean_{w}h"] = last(s.rolling(w, min_periods=1).mean())
            f[f"speed_roll_std_{w}h"] = last(s.rolling(w, min_periods=2).std())
            f[f"obs_count_{w}h"] = last(s.notna().astype("float32").rolling(w, min_periods=1).sum())
        f["speed_roll_min_24h"] = last(s.rolling(24, min_periods=1).min())
        f["speed_roll_max_24h"] = last(s.rolling(24, min_periods=1).max())
        f["vehicles_roll_mean_24h"] = last(v.rolling(24, min_periods=1).mean())
        e = self.enc.loc[geohash]
        for c in ("cell_lat", "cell_lon", "cell_train_speed_mean", "cell_train_speed_p15", "cell_train_speed_p85", "cell_train_vehicles_mean"):
            f[c] = float(e[c])
        f["speed_target_daily_lag"] = at(s, 24 - h)    # hız(t+h−24), t'ye göre geçmiş
        f["speed_target_weekly_lag"] = at(s, 168 - h)  # hız(t+h−168)
        return f

    # ---- tahmin

    @staticmethod
    def reference_from_issue(issue_time) -> pd.Timestamp:
        return to_local_naive(issue_time).floor("h") - pd.Timedelta(hours=1)

    def cell_status(self, g: str) -> str | None:
        if not isinstance(g, str) or not GEOHASH_RE.match(g):
            return "error/invalid_geohash"
        if g not in self.enc.index:
            return "error/unknown_cell"
        if g in self.ineligible:
            return "error/ineligible_cell"
        return None

    def predict(self, geohashes, issue_time=None, reference_time=None, horizons=None, history=None) -> list[dict]:
        if (issue_time is None) == (reference_time is None):
            raise ValueError("issue_time veya reference_time'dan tam olarak biri verilmeli")
        if reference_time is not None:
            t = to_local_naive(reference_time)
            if t != t.floor("h"):
                raise ValueError("reference_time tam saat olmalı")
        else:
            t = self.reference_from_issue(issue_time)
        hs = list(horizons or CONFIG["horizons_h"])
        for h in hs:
            if h not in self.models:
                raise ValueError(f"desteklenmeyen ufuk: {h} (yalnızca {sorted(self.models)})")
        geohashes = [geohashes] if isinstance(geohashes, str) else list(geohashes)
        src = history or self.history
        if src is None:
            raise ValueError("geçmiş veri kaynağı (history) verilmedi")
        start = t - pd.Timedelta(hours=CONFIG["history_hours_required"])
        issue = t + pd.Timedelta(hours=1)
        valid = [g for g in geohashes if self.cell_status(g) is None]
        H = src.get(valid, start, t).copy() if valid else pd.DataFrame(columns=["geohash", "DATE_TIME", "AVERAGE_SPEED", "NUMBER_OF_VEHICLES"])
        H["DATE_TIME"] = pd.to_datetime(H["DATE_TIME"])
        if (H["DATE_TIME"] > t).any():  # kaynak sözleşmeyi bozdu: değerler kullanılmadan durdur
            raise FutureDataAccessError(f"geçmiş kaynağı reference_time={t} sonrası satır döndürdü")
        hol_ok = bool(self.hol_range[0] <= t <= self.hol_range[1])
        grid = pd.date_range(start, t, freq="h")
        out = []

        def rec(g, h, **kw):
            tt = t + pd.Timedelta(hours=h)
            return Prediction(model_version=MODEL_VERSION, geohash=g, reference_time=str(t), issue_time=str(issue), horizon_h=h,
                              target_time=str(tt), target_interval=f"[{tt}, {tt + pd.Timedelta(hours=1)})",
                              holiday_calendar_covered=hol_ok, **kw)

        def fail(g, status, warn, **kw):
            return [rec(g, h, pred_speed_kmh=None, status=status, remediation=REMEDIATION[status], warnings=list(warn), **kw).as_dict()
                    for h in hs]

        for g in geohashes:
            st = self.cell_status(g)
            if st:
                out += fail(g, st, [{"error/invalid_geohash": "geçersiz geohash biçimi",
                                     "error/unknown_cell": "geohash dondurulmuş hücre kodlamasında yok",
                                     "error/ineligible_cell": "hücre P1 uygunluk kuralını sağlamıyor (train kapsaması < 0.5)"}[st]])
                continue
            d = H[H["geohash"] == g]
            warn, flags = [], []
            if not hol_ok:
                warn.append(f"tatil listesi bu tarihi kapsamıyor ({self.hol_range[0].date()} … {self.hol_range[1].date()}); "
                            "is_public_holiday/is_holiday_eve = 0 verildi ama gerçek değer bilinmiyor")
                flags.append("holiday_calendar_not_covered")
                if self.holiday_policy == "error":
                    out += fail(g, "error/holiday_calendar_not_covered", warn, quality_flags=flags)
                    continue
            bad = d["DATE_TIME"] != d["DATE_TIME"].dt.floor("h")
            if bad.any():
                warn.append(f"tam saat olmayan {int(bad.sum())} kayıt yok sayıldı")
                d = d[~bad]
            if d["DATE_TIME"].duplicated().any():
                out += fail(g, "error/duplicate_history", warn + ["aynı saate ait birden fazla kayıt"], quality_flags=flags)
                continue
            d = d.set_index("DATE_TIME").reindex(grid)
            s, v = d["AVERAGE_SPEED"].astype("float32"), d["NUMBER_OF_VEHICLES"].astype("float32")
            obs = s.notna()
            last_obs = obs[obs].index.max() if obs.any() else None
            q = dict(history_coverage_168h=float(obs.mean()), history_coverage_24h=float(obs.iloc[-24:].mean()),
                     history_gaps=gaps(~obs), latest_observation_time=None if last_obs is None else str(last_obs),
                     data_age_h=None if last_obs is None else float((issue - (last_obs + pd.Timedelta(hours=1))) / pd.Timedelta(hours=1)))
            th = CONFIG["quality_thresholds"]
            if q["history_coverage_24h"] < th["low_coverage_24h"]:
                flags.append("low_coverage_24h")
            if q["history_coverage_168h"] < th["low_coverage_168h"]:
                flags.append("low_coverage_168h")
            if not obs.get(start, False):
                flags.append("speed_lag_168h_missing")
            if not obs.get(t, False):
                out += fail(g, "error/no_observation_at_reference_hour",
                            warn + ["t saatinde ölçüm yok; model bu durumla eğitilmedi, tahmin üretilmedi"],
                            quality_flags=flags, **q)
                continue
            for h in hs:
                p = rec(g, h, pred_speed_kmh=None, warnings=list(warn), quality_flags=list(flags), **q)
                f = self.features_for(s, v, t, g, h)
                x = np.array([[f[n] for n in self.features]], dtype=np.float32)
                miss = [n for n, val in zip(self.features, x[0]) if np.isnan(val)]
                if miss:
                    p.missing_features = miss
                    p.warnings.append(f"{len(miss)} özellik eksik geçmiş nedeniyle NaN (modelde eğitimdeki gibi işlenir)")
                    p.status = "ok/partial_history"
                elif not hol_ok:
                    p.status = "ok/holiday_calendar_not_covered"
                import xgboost as xgb

                p.pred_speed_kmh = float(self.models[h].predict(xgb.DMatrix(x, feature_names=self.features))[0])
                out.append(p.as_dict())
        return out

    def predict_frame(self, *a, **k) -> pd.DataFrame:
        return pd.DataFrame(self.predict(*a, **k))
