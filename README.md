# İstanbul Trafik AI

İstanbul'daki ana koridorlar için **makine öğrenmesi tabanlı trafik hızı tahmini**, açıklanabilir yapay zekâ (SHAP), trafiğe duyarlı rota/yakıt hesabı ve canlı İSPARK otopark verisi sunan uçtan uca bir sistem. Bitirme tezi projesidir.

- **Backend:** FastAPI + XGBoost / LSTM / ensemble modeller, özellik mühendisliği ve benchmark hattı
- **Mobil:** React Native (Expo) uygulaması — harita, rota, tahmin, açıklama ve benchmark ekranları

## Özellikler

| Alan | Açıklama |
|---|---|
| Trafik tahmini | Hücre (geohash) bazında 1, 3 ve 6 saat sonrası ortalama hız tahmini (`xgb_v003_traffic_only`) |
| Açıklanabilirlik | SHAP ile her tahmin için en etkili özelliklerin listesi |
| Rota & navigasyon | OSRM rotası üzerinde tahmini segment hızları, sesli adım adım yönlendirme, ara duraklar |
| Yakıt / maliyet | Araç kataloğuna göre trafik koşullu yakıt tüketimi ve maliyet tahmini |
| Meteoroloji | Open-Meteo geçmiş hava verisiyle hava durumunun tahmine etkisinin incelenmesi |
| Otopark | İSPARK API'sinden periyodik anlık görüntü toplayan arka plan işçisi |
| Benchmark | Modellerin (XGBoost, LSTM, ensemble, diurnal baseline) MAE/RMSE karşılaştırması |

## Proje yapısı

```
backend/
  app/
    api/v1/endpoints/   # predict, route, fuel, vehicles, benchmark, parking
    core/config.py      # ayarlar (pydantic-settings, .env ile geçersiz kılınabilir)
    data/               # İSPARK ve Open-Meteo istemcileri
    models/             # XGBoost, LSTM, ensemble, SHAP açıklayıcı, handover modeli
    pipeline/           # özellik mühendisliği, zaman serisi bölme, deneyler
    services/           # inference, routing, yakıt, koridorlar
    workers/            # İSPARK arka plan işçisi
  traffic_inference/    # dondurulmuş modelin bağımsız inference paketi
  models/xgb_v003_traffic_only/  # eğitilmiş model dosyaları (h1, h3, h6)
  data/                 # koridorlar, araç kataloğu, hava durumu verisi
  tests/                # pytest (137 test)
mobile/
  App.tsx
  src/                  # screens, components, services, hooks, theme
```

## Kurulum

### Backend

Python 3.11+ gerekir.

```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate   |   macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API dokümantasyonu: <http://localhost:8000/docs>

Testler:

```bash
cd backend
pytest
```

### Mobil uygulama

Node.js 20+ ve telefonda **Expo Go** gerekir.

```bash
cd mobile
npm install
cp .env.example .env      # EXPO_PUBLIC_API_URL değerini bilgisayarının IP'siyle güncelle
npx expo start
```

Telefon ile bilgisayar aynı Wi-Fi ağında olmalıdır. Backend'e erişilemezse uygulama çevrimdışı uyarısı gösterir.

## API uç noktaları (`/api/v1`)

| Metot | Yol | Açıklama |
|---|---|---|
| POST | `/predict` | Trafik hızı tahmini |
| POST | `/explain` | Tahminin SHAP açıklaması |
| POST | `/route/predict` | Trafiğe duyarlı rota ve segment hızları |
| GET | `/route/search` | Adres / yer arama |
| POST | `/fuel/estimate` | Yakıt tüketimi ve maliyet tahmini |
| GET | `/vehicles/catalog` | Araç kataloğu |
| GET | `/benchmark/metrics` | Model karşılaştırma sonuçları |
| GET | `/parking/live` | Canlı İSPARK otopark doluluğu |

## Veri

- **İBB saatlik trafik verisi** — `backend/data/raw/ibb_hourly_traffic.csv` (~140 MB, boyutu nedeniyle repoda yok; İBB Açık Veri Portalı'ndan indirilebilir). Yalnızca modeli yeniden eğitmek için gerekir; eğitilmiş modeller repoda hazırdır.
- **Hava durumu** — Open-Meteo arşiv API'si (`backend/download_weather.py`)
- **Otopark** — İBB İSPARK açık API'si

## Model

Sunulan model `xgb_v003_traffic_only`, Şubat–Ekim 2024 verisiyle eğitilip Kasım 2024 ile doğrulanmıştır; Ocak 2025 bağımsız test seti olarak ayrılmıştır. Ayrıntılar: `backend/models/xgb_v003_traffic_only/manifest.json`.

## Teknolojiler

Python · FastAPI · XGBoost · PyTorch · scikit-learn · SHAP · pandas · SQLAlchemy · React Native · Expo · TypeScript · react-native-maps
