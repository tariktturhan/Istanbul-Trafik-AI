"""Synthetic IBB-like traffic and Open-Meteo-like weather for tests and demos.

Speeds drop during working-day rush hours and with precipitation, with AR(1)
noise, so models and SHAP have real signal to recover.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_inputs(
    *,
    days: int = 10,
    n_locations: int = 2,
    start: str = "2024-03-04",
    rush_hours: tuple[int, ...] = (7, 8, 9, 17, 18, 19),
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(traffic, weather)`` frames in the Phase-1 raw schemas."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=days * 24, freq="h")
    hours = ts.hour.to_numpy()
    rush = np.isin(hours, rush_hours) & (ts.dayofweek.to_numpy() < 5)
    precip = np.where(rng.random(len(ts)) < 0.2, rng.gamma(2.0, 1.5, len(ts)), 0.0)
    weather = pd.DataFrame(
        {
            "timestamp": ts,
            "temperature_2m": 12 + 6 * np.sin(2 * np.pi * (hours - 15) / 24) + rng.normal(0, 1, len(ts)),
            "precipitation": precip,
            "rain": precip,
            "weather_code": np.where(precip > 0, 61, 3),
        }
    )

    frames = []
    for loc in range(n_locations):
        noise = np.zeros(len(ts))
        for i in range(1, len(ts)):
            noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 1.5)
        speed = np.clip(55 + 5 * loc - 18 * rush - 2.5 * precip + noise, 5, 90)
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": ts,
                    "latitude": 41.0 + 0.01 * loc,
                    "longitude": 29.0 + 0.01 * loc,
                    "avg_speed": speed,
                    "min_speed": speed - 4,
                    "max_speed": speed + 4,
                    "vehicle_count": np.clip(300 + 200 * rush + rng.normal(0, 20, len(ts)), 10, None),
                }
            )
        )
    weather["wind_speed_10m"] = np.clip(12 + 6 * rng.standard_normal(len(ts)), 0, None)
    return pd.concat(frames, ignore_index=True), weather
