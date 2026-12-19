"""Asynchronous Open-Meteo client (Historical Archive + Forecast APIs).

Features:
    * Single shared :class:`httpx.AsyncClient` with configurable timeout.
    * Exponential backoff with full jitter on transport errors and retryable
      HTTP status codes (408, 425, 429, 5xx); ``Retry-After`` is honoured.
    * Long archive ranges are split into chunks to stay within API limits.
    * Responses are validated and returned as tidy hourly ``pandas`` frames
      with a tz-naive ``timestamp`` column expressed in the configured local
      timezone (the same convention used for IBB traffic data).
    * :func:`fetch_historical_weather` is a synchronous one-call helper for
      training/notebooks; it requests UTC from the API (no DST ambiguity) and
      returns a gap-free hourly grid with a tz-aware Europe/Istanbul timestamp.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from types import TracebackType
from typing import Any, Final

import httpx
import pandas as pd

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({408, 425, 429, 500, 502, 503, 504})
MAX_FORECAST_DAYS: Final[int] = 16
MAX_PAST_DAYS: Final[int] = 92
TIMESTAMP_COL: Final[str] = "timestamp"
HISTORICAL_WEATHER_VARIABLES: Final[tuple[str, ...]] = (
    "temperature_2m",
    "precipitation",
    "rain",
    "weather_code",
    "wind_speed_10m",
)
# Pre-2023 Open-Meteo names; requested names are normalised to the current ones.
LEGACY_VARIABLE_NAMES: Final[Mapping[str, str]] = {
    "weathercode": "weather_code",
    "windspeed_10m": "wind_speed_10m",
}
DEFAULT_HISTORICAL_LATITUDE: Final[float] = 40.9
DEFAULT_HISTORICAL_LONGITUDE: Final[float] = 29.2


class WeatherClientError(Exception):
    """Base class for all weather client failures."""


class WeatherAPIError(WeatherClientError):
    """Open-Meteo returned a non-success status or an explicit error payload."""

    def __init__(self, message: str, *, status_code: int | None = None, reason: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.reason = reason


class WeatherResponseError(WeatherClientError):
    """The response payload is malformed or missing requested variables."""


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Exponential backoff with full jitter.

    Attributes:
        max_retries: Number of retries after the first attempt.
        backoff_base_seconds: Base delay for attempt 0.
        backoff_max_seconds: Upper bound for any single delay.
        jitter: If ``True`` the delay is sampled uniformly in ``[0, cap]``.
    """

    max_retries: int = 4
    backoff_base_seconds: float = 0.5
    backoff_max_seconds: float = 20.0
    jitter: bool = True

    def delay_for(self, attempt: int, retry_after: float | None = None) -> float:
        """Return the sleep duration (seconds) before retry number ``attempt``."""
        if retry_after is not None and retry_after >= 0:
            return min(retry_after, self.backoff_max_seconds)
        cap = min(self.backoff_max_seconds, self.backoff_base_seconds * (2**attempt))
        return random.uniform(0.0, cap) if self.jitter else cap

    @classmethod
    def from_settings(cls, settings: Settings) -> RetryPolicy:
        return cls(
            max_retries=settings.open_meteo_max_retries,
            backoff_base_seconds=settings.open_meteo_backoff_base_seconds,
            backoff_max_seconds=settings.open_meteo_backoff_max_seconds,
        )


class OpenMeteoClient:
    """Async client for the Open-Meteo Archive and Forecast endpoints.

    Usage::

        async with OpenMeteoClient() as client:
            history = await client.fetch_historical(date(2024, 1, 1), date(2024, 12, 31))
            forecast = await client.fetch_forecast(forecast_days=2)
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._retry = retry_policy or RetryPolicy.from_settings(self._settings)
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._settings.http_timeout_seconds),
            headers={"Accept": "application/json"},
        )

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    async def __aenter__(self) -> OpenMeteoClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying HTTP client if it was created by this instance."""
        if self._owns_client:
            await self._client.aclose()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    async def fetch_historical(
        self,
        start_date: date,
        end_date: date,
        *,
        latitude: float | None = None,
        longitude: float | None = None,
        variables: Sequence[str] | None = None,
        timezone: str | None = None,
    ) -> pd.DataFrame:
        """Fetch observed/reanalysis hourly weather from the Archive API.

        Args:
            start_date: First day (inclusive).
            end_date: Last day (inclusive).
            latitude: Defaults to ``settings.default_latitude``.
            longitude: Defaults to ``settings.default_longitude``.
            variables: Hourly variables; defaults to ``settings.weather_hourly_variables``.
            timezone: Timezone of the returned (tz-naive) timestamps; defaults
                to ``settings.timezone``.

        Returns:
            DataFrame with ``timestamp`` plus one column per variable, sorted and
            de-duplicated by timestamp.
        """
        if start_date > end_date:
            raise ValueError(f"start_date ({start_date}) must not be after end_date ({end_date})")
        lat, lon = self._resolve_coordinates(latitude, longitude)
        hourly = self._resolve_variables(variables)

        frames: list[pd.DataFrame] = []
        for chunk_start, chunk_end in self._date_chunks(start_date, end_date):
            params: dict[str, Any] = {
                "latitude": lat,
                "longitude": lon,
                "start_date": chunk_start.isoformat(),
                "end_date": chunk_end.isoformat(),
                "hourly": ",".join(hourly),
                "timezone": timezone or self._settings.timezone,
            }
            payload = await self._request_json(self._settings.open_meteo_archive_url, params)
            frames.append(self.parse_hourly_payload(payload, hourly))

        return self._concat_frames(frames, hourly)

    async def fetch_forecast(
        self,
        *,
        latitude: float | None = None,
        longitude: float | None = None,
        forecast_days: int = 2,
        past_days: int = 0,
        variables: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Fetch hourly forecast (optionally with recent past days) from the Forecast API.

        Args:
            forecast_days: Number of forecast days, ``1..16``.
            past_days: Number of past days to include, ``0..92``.
        """
        if not 1 <= forecast_days <= MAX_FORECAST_DAYS:
            raise ValueError(f"forecast_days must be in [1, {MAX_FORECAST_DAYS}]")
        if not 0 <= past_days <= MAX_PAST_DAYS:
            raise ValueError(f"past_days must be in [0, {MAX_PAST_DAYS}]")
        lat, lon = self._resolve_coordinates(latitude, longitude)
        hourly = self._resolve_variables(variables)

        params: dict[str, Any] = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(hourly),
            "forecast_days": forecast_days,
            "past_days": past_days,
            "timezone": self._settings.timezone,
        }
        payload = await self._request_json(self._settings.open_meteo_forecast_url, params)
        return self._concat_frames([self.parse_hourly_payload(payload, hourly)], hourly)

    # ------------------------------------------------------------------ #
    # Parsing
    # ------------------------------------------------------------------ #
    @staticmethod
    def parse_hourly_payload(payload: Mapping[str, Any], variables: Sequence[str]) -> pd.DataFrame:
        """Convert an Open-Meteo JSON payload into a tidy hourly DataFrame.

        Raises:
            WeatherResponseError: If ``hourly`` block, ``time`` axis or any
                requested variable is missing, or array lengths disagree.
        """
        hourly = payload.get("hourly")
        if not isinstance(hourly, Mapping):
            raise WeatherResponseError("response does not contain an 'hourly' object")
        times = hourly.get("time")
        if not isinstance(times, list):
            raise WeatherResponseError("response 'hourly' block has no 'time' array")

        missing = [v for v in variables if v not in hourly]
        if missing:
            raise WeatherResponseError(f"response is missing hourly variables: {missing}")

        data: dict[str, Any] = {TIMESTAMP_COL: pd.to_datetime(times)}
        for var in variables:
            values = hourly[var]
            if not isinstance(values, list) or len(values) != len(times):
                raise WeatherResponseError(
                    f"variable '{var}' length does not match the time axis ({len(times)})"
                )
            data[var] = pd.to_numeric(pd.Series(values, dtype="object"), errors="coerce")

        frame = pd.DataFrame(data)
        if "weather_code" in frame.columns:
            frame["weather_code"] = frame["weather_code"].round().astype("Int64")
        return frame

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    async def _request_json(self, url: str, params: Mapping[str, Any]) -> dict[str, Any]:
        """GET ``url`` with retries and return the decoded JSON body."""
        last_error: Exception | None = None

        for attempt in range(self._retry.max_retries + 1):
            retry_after: float | None = None
            try:
                response = await self._client.get(url, params=params)
            except httpx.TransportError as exc:
                last_error = exc
                logger.warning("Open-Meteo transport error (attempt %d): %s", attempt + 1, exc)
            else:
                if response.status_code == 200:
                    return self._decode(response)
                reason = self._extract_reason(response)
                last_error = WeatherAPIError(
                    f"Open-Meteo HTTP {response.status_code}: {reason}",
                    status_code=response.status_code,
                    reason=reason,
                )
                if response.status_code not in RETRYABLE_STATUS_CODES:
                    raise last_error
                retry_after = self._parse_retry_after(response)
                logger.warning(
                    "Open-Meteo retryable status %d (attempt %d): %s",
                    response.status_code,
                    attempt + 1,
                    reason,
                )

            if attempt < self._retry.max_retries:
                await asyncio.sleep(self._retry.delay_for(attempt, retry_after))

        raise WeatherClientError(
            f"Open-Meteo request failed after {self._retry.max_retries + 1} attempts"
        ) from last_error

    @staticmethod
    def _decode(response: httpx.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise WeatherResponseError("Open-Meteo returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise WeatherResponseError("Open-Meteo returned a non-object JSON payload")
        if payload.get("error"):
            reason = str(payload.get("reason", "unknown error"))
            raise WeatherAPIError(f"Open-Meteo error: {reason}", status_code=200, reason=reason)
        return payload

    @staticmethod
    def _extract_reason(response: httpx.Response) -> str:
        try:
            body = response.json()
        except ValueError:
            return response.text[:200] or response.reason_phrase
        if isinstance(body, dict) and "reason" in body:
            return str(body["reason"])
        return response.reason_phrase

    @staticmethod
    def _parse_retry_after(response: httpx.Response) -> float | None:
        header = response.headers.get("Retry-After")
        if header is None:
            return None
        try:
            return float(header)
        except ValueError:
            return None

    def _resolve_coordinates(
        self, latitude: float | None, longitude: float | None
    ) -> tuple[float, float]:
        lat = self._settings.default_latitude if latitude is None else latitude
        lon = self._settings.default_longitude if longitude is None else longitude
        if not -90.0 <= lat <= 90.0:
            raise ValueError(f"latitude out of range: {lat}")
        if not -180.0 <= lon <= 180.0:
            raise ValueError(f"longitude out of range: {lon}")
        return lat, lon

    def _resolve_variables(self, variables: Sequence[str] | None) -> tuple[str, ...]:
        resolved = tuple(variables) if variables else self._settings.weather_hourly_variables
        if not resolved:
            raise ValueError("at least one hourly variable must be requested")
        return resolved

    def _date_chunks(self, start: date, end: date) -> list[tuple[date, date]]:
        step = timedelta(days=self._settings.open_meteo_archive_chunk_days)
        chunks: list[tuple[date, date]] = []
        cursor = start
        while cursor <= end:
            chunk_end = min(cursor + step - timedelta(days=1), end)
            chunks.append((cursor, chunk_end))
            cursor = chunk_end + timedelta(days=1)
        return chunks

    @staticmethod
    def _concat_frames(frames: Sequence[pd.DataFrame], variables: Sequence[str]) -> pd.DataFrame:
        if not frames:
            return pd.DataFrame(columns=[TIMESTAMP_COL, *variables])
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.drop_duplicates(subset=TIMESTAMP_COL, keep="last")
        return combined.sort_values(TIMESTAMP_COL).reset_index(drop=True)


# ---------------------------------------------------------------------- #
# One-call historical helper
# ---------------------------------------------------------------------- #
DateLike = date | str


def normalize_variable_names(variables: Sequence[str]) -> tuple[str, ...]:
    """Map legacy Open-Meteo names (``weathercode``, ``windspeed_10m``) to current ones, de-duplicated."""
    return tuple(dict.fromkeys(LEGACY_VARIABLE_NAMES.get(v, v) for v in variables))


def fetch_historical_weather(
    start_date: DateLike,
    end_date: DateLike,
    lat: float = DEFAULT_HISTORICAL_LATITUDE,
    lon: float = DEFAULT_HISTORICAL_LONGITUDE,
    *,
    variables: Sequence[str] = HISTORICAL_WEATHER_VARIABLES,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
    retry_policy: RetryPolicy | None = None,
) -> pd.DataFrame:
    """Blocking wrapper around :func:`afetch_historical_weather` for scripts and training jobs.

    Raises:
        RuntimeError: When called from a running event loop (use the async variant there).
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "fetch_historical_weather() blocks; inside an event loop await afetch_historical_weather()"
        )
    return asyncio.run(
        afetch_historical_weather(
            start_date, end_date, lat, lon,
            variables=variables, settings=settings, http_client=http_client, retry_policy=retry_policy,
        )
    )


async def afetch_historical_weather(
    start_date: DateLike,
    end_date: DateLike,
    lat: float = DEFAULT_HISTORICAL_LATITUDE,
    lon: float = DEFAULT_HISTORICAL_LONGITUDE,
    *,
    variables: Sequence[str] = HISTORICAL_WEATHER_VARIABLES,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
    retry_policy: RetryPolicy | None = None,
) -> pd.DataFrame:
    """Hourly Open-Meteo archive weather for the local days ``[start_date, end_date]``.

    The archive is queried in UTC (one extra leading day, because local
    midnight falls on the previous UTC day) and converted to
    ``settings.timezone``, so historical DST transitions cannot create
    ambiguous or duplicated hours.

    Returns:
        ``timestamp`` (tz-aware, ``settings.timezone``) on a gap-free hourly
        grid from ``start_date 00:00`` to ``end_date 23:00`` plus one column
        per variable (float64; ``weather_code`` as nullable ``Int64``).
        Hours the API did not return are ``NaN``. The tz-aware timestamp is
        accepted as-is by :class:`~app.pipeline.feature_engineering.TrafficFeaturePipeline`.
    """
    settings = settings or get_settings()
    start, end = _as_date(start_date), _as_date(end_date)
    if start > end:
        raise ValueError(f"start_date ({start}) must not be after end_date ({end})")
    names = normalize_variable_names(variables)

    async with OpenMeteoClient(settings, http_client=http_client, retry_policy=retry_policy) as client:
        raw = await client.fetch_historical(
            start - timedelta(days=1), end, latitude=lat, longitude=lon, variables=names, timezone="UTC"
        )

    grid = pd.date_range(
        pd.Timestamp(start).tz_localize(settings.timezone),
        pd.Timestamp(end).tz_localize(settings.timezone) + pd.Timedelta(hours=23),
        freq="h",
        name=TIMESTAMP_COL,
    )
    frame = raw.copy()
    frame[TIMESTAMP_COL] = pd.to_datetime(frame[TIMESTAMP_COL]).dt.tz_localize("UTC").dt.tz_convert(settings.timezone)
    frame = frame.drop_duplicates(subset=TIMESTAMP_COL, keep="last").set_index(TIMESTAMP_COL)
    frame = frame.reindex(grid)[list(names)]
    for name in names:
        frame[name] = frame[name].astype("Int64" if name == "weather_code" else "float64")

    missing = int(frame[list(names)].isna().all(axis=1).sum())
    if missing:
        logger.warning("Open-Meteo archive returned no data for %d of %d hours", missing, len(frame))
    return frame.reset_index()


def _as_date(value: DateLike) -> date:
    if isinstance(value, datetime):
        return value.date()
    return value if isinstance(value, date) else date.fromisoformat(str(value))
