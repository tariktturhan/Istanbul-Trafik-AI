"""Async client for live ISPARK parking occupancy (IBB Open Data).

The public endpoint (``settings.ispark_api_url``) returns a JSON array such as::

    [{"parkID": 1, "parkName": "...", "lat": "41.01", "lng": "28.97",
      "capacity": 120, "emptyCapacity": 37, "district": "FATİH",
      "parkType": "AÇIK OTOPARK", "isOpen": 1}]

Keys are matched case-insensitively and numeric strings (including decimal
commas) are coerced. When ``ispark_use_mock`` is set, or the live API is
unreachable and ``ispark_mock_fallback`` is enabled, a deterministic mock
generator produces realistic records so the map keeps working offline.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from types import TracebackType
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import httpx

from app.core.config import Settings, get_settings
from app.data.weather_client import RETRYABLE_STATUS_CODES, RetryPolicy

logger = logging.getLogger(__name__)

UTC: Final = timezone.utc
IsparkSource = Literal["live", "mock"]
_TIMESTAMP_KEYS: Final[tuple[str, ...]] = ("updatedate", "lastupdatedate", "updatetime", "timestamp")


class IsparkClientError(Exception):
    """Live ISPARK data could not be retrieved or parsed."""


@dataclass(frozen=True, slots=True)
class IsparkRecord:
    """One raw (not yet quality-checked) facility observation."""

    park_id: int
    name: str
    latitude: float | None
    longitude: float | None
    capacity: int | None
    empty_capacity: int | None
    district: str | None
    park_type: str | None
    is_open: bool | None
    observed_at: datetime


@dataclass(frozen=True, slots=True)
class IsparkFetchResult:
    records: list[IsparkRecord]
    source: IsparkSource
    fetched_at: datetime
    error: str | None = None


# ---------------------------------------------------------------------- #
# Mock data
# ---------------------------------------------------------------------- #
_MOCK_FACILITIES: Final[tuple[tuple[int, str, str, float, float, int], ...]] = (
    (9001, "Kadıköy Rıhtım Katlı Otoparkı", "KADIKÖY", 40.9923, 29.0230, 450),
    (9002, "Beşiktaş Barbaros Otoparkı", "BEŞİKTAŞ", 41.0430, 29.0070, 300),
    (9003, "Taksim Gümüşsuyu Otoparkı", "BEYOĞLU", 41.0369, 28.9897, 250),
    (9004, "Üsküdar Doğancılar Otoparkı", "ÜSKÜDAR", 41.0247, 29.0153, 180),
    (9005, "Bakırköy İncirli Otoparkı", "BAKIRKÖY", 40.9930, 28.8740, 350),
    (9006, "Mecidiyeköy Katlı Otoparkı", "ŞİŞLİ", 41.0670, 28.9940, 400),
    (9007, "Saraçhane Katlı Otoparkı", "FATİH", 41.0136, 28.9540, 500),
    (9008, "Emirgan Sahil Otoparkı", "SARIYER", 41.1060, 29.0560, 120),
    (9009, "Ataşehir Bulvar Otoparkı", "ATAŞEHİR", 40.9923, 29.1244, 220),
    (9010, "Sirkeci Otoparkı", "FATİH", 41.0150, 28.9770, 150),
)


class MockIsparkGenerator:
    """Deterministic occupancy generator with a daily demand profile.

    Values are stable within a 15-minute bucket (same input time → same
    output), which keeps tests and repeated map refreshes consistent.
    """

    def __init__(self, timezone: str = "Europe/Istanbul", seed: int = 42) -> None:
        self._tz = ZoneInfo(timezone)
        self._seed = seed

    def generate(self, now: datetime | None = None) -> list[IsparkRecord]:
        moment = (now or datetime.now(UTC)).astimezone(UTC)
        bucket = moment.replace(minute=moment.minute - moment.minute % 15, second=0, microsecond=0)
        local_hour = bucket.astimezone(self._tz).hour
        records: list[IsparkRecord] = []
        for park_id, name, district, lat, lon, capacity in _MOCK_FACILITIES:
            rng = random.Random(f"{self._seed}:{park_id}:{bucket.isoformat()}")
            occupancy = min(0.98, max(0.05, self._demand(local_hour) + rng.uniform(-0.12, 0.12)))
            records.append(
                IsparkRecord(
                    park_id=park_id,
                    name=name,
                    latitude=lat,
                    longitude=lon,
                    capacity=capacity,
                    empty_capacity=int(round(capacity * (1.0 - occupancy))),
                    district=district,
                    park_type="KATLI OTOPARK",
                    is_open=True,
                    observed_at=bucket,
                )
            )
        return records

    @staticmethod
    def _demand(hour: int) -> float:
        if 8 <= hour < 19:
            return 0.80
        if 19 <= hour < 23:
            return 0.60
        return 0.25


# ---------------------------------------------------------------------- #
# Client
# ---------------------------------------------------------------------- #
class IsparkClient:
    """Fetches live ISPARK records with retries and optional mock fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        retry_policy: RetryPolicy | None = None,
        mock_generator: MockIsparkGenerator | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._retry = retry_policy or RetryPolicy(
            max_retries=2,
            backoff_base_seconds=self._settings.open_meteo_backoff_base_seconds,
            backoff_max_seconds=self._settings.open_meteo_backoff_max_seconds,
        )
        self._mock = mock_generator or MockIsparkGenerator(self._settings.timezone, self._settings.random_seed)
        self._tz = ZoneInfo(self._settings.timezone)
        headers = {"Accept": "application/json"}
        if self._settings.ispark_api_key:
            headers[self._settings.ispark_api_key_header] = self._settings.ispark_api_key
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._settings.http_timeout_seconds), headers=headers
        )

    async def __aenter__(self) -> IsparkClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def fetch_live(self) -> IsparkFetchResult:
        """Return live records, or mock records when configured / when live fetching fails."""
        fetched_at = datetime.now(UTC)
        if self._settings.ispark_use_mock:
            return IsparkFetchResult(self._mock.generate(fetched_at), "mock", fetched_at)
        try:
            payload = await self._get_json(self._settings.ispark_api_url)
            return IsparkFetchResult(self.parse_payload(payload, fetched_at), "live", fetched_at)
        except IsparkClientError as exc:
            if not self._settings.ispark_mock_fallback:
                raise
            logger.warning("ISPARK live fetch failed, serving mock data: %s", exc)
            return IsparkFetchResult(self._mock.generate(fetched_at), "mock", fetched_at, error=str(exc))

    # ------------------------------------------------------------------ #
    # Parsing
    # ------------------------------------------------------------------ #
    def parse_payload(self, payload: Any, fetched_at: datetime) -> list[IsparkRecord]:
        """Convert the raw API payload into :class:`IsparkRecord` objects (unvalidated)."""
        items = payload.get("data", payload) if isinstance(payload, Mapping) else payload
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
            raise IsparkClientError("ISPARK payload is not a list of facilities")

        records: list[IsparkRecord] = []
        for raw in items:
            if not isinstance(raw, Mapping):
                continue
            item = {str(k).lower(): v for k, v in raw.items()}
            park_id = _to_int(item.get("parkid"))
            if park_id is None:
                continue
            records.append(
                IsparkRecord(
                    park_id=park_id,
                    name=str(item.get("parkname") or f"ISPARK {park_id}").strip(),
                    latitude=_to_float(item.get("lat") or item.get("latitude")),
                    longitude=_to_float(item.get("lng") or item.get("lon") or item.get("longitude")),
                    capacity=_to_int(item.get("capacity")),
                    empty_capacity=_to_int(item.get("emptycapacity")),
                    district=_to_str(item.get("district")),
                    park_type=_to_str(item.get("parktype")),
                    is_open=_to_bool(item.get("isopen")),
                    observed_at=self._observed_at(item, fetched_at),
                )
            )
        return records

    def _observed_at(self, item: Mapping[str, Any], fetched_at: datetime) -> datetime:
        for key in _TIMESTAMP_KEYS:
            value = item.get(key)
            if not value:
                continue
            try:
                parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            except ValueError:
                continue
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=self._tz)
            return parsed.astimezone(UTC)
        return fetched_at

    async def _get_json(self, url: str) -> Any:
        last_error: Exception | None = None
        for attempt in range(self._retry.max_retries + 1):
            try:
                response = await self._client.get(url)
            except httpx.TransportError as exc:
                last_error = exc
            else:
                if response.status_code == 200:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise IsparkClientError("ISPARK returned invalid JSON") from exc
                last_error = IsparkClientError(f"ISPARK HTTP {response.status_code}")
                if response.status_code not in RETRYABLE_STATUS_CODES:
                    raise last_error
            if attempt < self._retry.max_retries:
                await asyncio.sleep(self._retry.delay_for(attempt))
        raise IsparkClientError(f"ISPARK request failed: {last_error}") from last_error


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(str(value).replace(",", "."))
    except ValueError:
        return None


def _to_int(value: Any) -> int | None:
    number = _to_float(value)
    return None if number is None else int(round(number))


def _to_str(value: Any) -> str | None:
    return None if value is None else (str(value).strip() or None)


def _to_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "evet", "yes", "açık"}
    return bool(value)
