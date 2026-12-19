"""Hourly weather providers used at inference time.

Serving needs weather for the forecast origin and the following hours
(target-hour ``*_lead_1h`` features). Providers return a frame with
``timestamp`` + ``settings.weather_hourly_variables`` covering the requested
range, always fully populated (gaps are forward/back filled, then defaults).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import Final, Protocol

import httpx
import pandas as pd

from app.core.config import Settings
from app.data.weather_client import OpenMeteoClient, RetryPolicy, WeatherClientError

logger = logging.getLogger(__name__)

DEFAULT_WEATHER: Final[Mapping[str, float]] = {
    "temperature_2m": 15.0,
    "precipitation": 0.0,
    "rain": 0.0,
    "weather_code": 0.0,
    "wind_speed_10m": 10.0,
}
SERVING_HTTP_TIMEOUT_SECONDS: Final[float] = 5.0


class WeatherProvider(Protocol):
    async def hourly(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...

    async def aclose(self) -> None: ...


class LiveWeatherProvider(WeatherProvider, Protocol):
    async def live_hourly(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame | None:
        """Like :meth:`hourly`, but ``None`` when no live data covers ``end`` (no defaults)."""
        ...


def hourly_grid(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start.floor("h"), end.ceil("h"), freq="h", name="timestamp")


def constant_weather_frame(
    start: pd.Timestamp, end: pd.Timestamp, values: Mapping[str, float]
) -> pd.DataFrame:
    """Same weather for every hour in ``[start, end]``."""
    grid = hourly_grid(start, end)
    return pd.DataFrame({"timestamp": grid, **{k: float(v) for k, v in values.items()}})


class StaticWeatherProvider:
    """Constant weather (defaults to mild and dry)."""

    def __init__(self, values: Mapping[str, float] | None = None) -> None:
        self.values = {**DEFAULT_WEATHER, **(values or {})}

    async def hourly(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return constant_weather_frame(start, end, self.values)

    async def aclose(self) -> None:
        return None


class OpenMeteoForecastProvider:
    """Open-Meteo forecast (incl. the past day) with TTL caching and static fallback.

    Uses a short timeout and a single retry so a slow upstream cannot stall
    API requests; any failure degrades to the last cached frame or defaults.
    """

    def __init__(self, settings: Settings, *, client: OpenMeteoClient | None = None) -> None:
        self._settings = settings
        self._http: httpx.AsyncClient | None = None
        if client is None:
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(SERVING_HTTP_TIMEOUT_SECONDS))
            client = OpenMeteoClient(
                settings,
                http_client=self._http,
                retry_policy=RetryPolicy(max_retries=1, backoff_base_seconds=0.2, backoff_max_seconds=1.0),
            )
        self._client = client
        self._fallback = StaticWeatherProvider()
        self._cache: tuple[float, pd.DataFrame] | None = None

    async def hourly(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        live = await self.live_hourly(start, end, require_coverage=False)
        return live if live is not None else await self._fallback.hourly(start, end)

    async def live_hourly(
        self, start: pd.Timestamp, end: pd.Timestamp, *, require_coverage: bool = True
    ) -> pd.DataFrame | None:
        forecast = await self._forecast()
        if forecast is None or forecast.empty:
            return None
        if require_coverage and pd.Timestamp(forecast["timestamp"].max()) < end.floor("h"):
            logger.info("Live weather ends at %s, before the forecast window end %s", forecast["timestamp"].max(), end)
            return None

        grid = hourly_grid(start, end)
        variables = list(self._settings.weather_hourly_variables)
        frame = (
            forecast.set_index("timestamp")[variables]
            .astype("float64")
            .reindex(grid)
            .ffill()
            .bfill()
        )
        for var in variables:
            frame[var] = frame[var].fillna(DEFAULT_WEATHER.get(var, 0.0))
        return frame.reset_index()

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()

    async def _forecast(self) -> pd.DataFrame | None:
        ttl = self._settings.serving_weather_cache_seconds
        if self._cache is not None and time.monotonic() - self._cache[0] < ttl:
            return self._cache[1]
        try:
            frame = await self._client.fetch_forecast(forecast_days=2, past_days=1)
        except (WeatherClientError, httpx.HTTPError, ValueError) as exc:
            logger.warning("Open-Meteo forecast unavailable, using fallback weather: %s", exc)
            return None if self._cache is None else self._cache[1]
        self._cache = (time.monotonic(), frame)
        return frame
