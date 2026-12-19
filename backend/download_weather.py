import os
from datetime import date
from app.data.weather_client import fetch_historical_weather

os.makedirs("data", exist_ok=True)
start = date(2024, 1, 1)
end = date(2025, 1, 31)

print(f"Open-Meteo API'den 2024 - Ocak 2025 verisi çekiliyor: {start} -> {end}...")

# Istanbul D-100 Kartal civari koordinatlari (lat=40.90, lon=29.21)
df = fetch_historical_weather(start_date=start, end_date=end, lat=40.90, lon=29.21)
output_path = os.path.join("data", "historical_weather_2024_2025jan.csv")
df.to_csv(output_path)

print(f"Hava durumu verisi başarıyla kaydedildi: {output_path}")
print(f"Toplam kayıt sayısı: {len(df)} saatlik satır (Beklenen: 9528)")
print(df.head())
