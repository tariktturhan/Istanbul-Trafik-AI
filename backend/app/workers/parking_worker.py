"""Background ISPARK snapshot collector.

Every ``interval_seconds`` (default 15 min) the worker fetches live ISPARK
records, assigns a ``data_quality_flag`` to each and persists only ``valid``
ones to SQLite. These snapshots form the dataset for conditional
arrival-time parking availability prediction.

Integration with FastAPI lifespan::

    worker = ParkingSnapshotWorker(client, repository)
    await worker.start()
    ...
    await worker.stop()
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Final

from app.data.ispark_client import IsparkClient, IsparkRecord
from app.data.parking_repository import ParkingSnapshot, ParkingSnapshotRepository

logger = logging.getLogger(__name__)

ISTANBUL_BOUNDS: Final[tuple[float, float, float, float]] = (40.75, 41.65, 27.95, 29.95)
FUTURE_TOLERANCE: Final[timedelta] = timedelta(minutes=5)


class DataQualityFlag(str, Enum):
    VALID = "valid"
    MISSING_COORDINATES = "missing_coordinates"
    OUT_OF_BOUNDS = "out_of_bounds"
    INVALID_CAPACITY = "invalid_capacity"
    INVALID_EMPTY_CAPACITY = "invalid_empty_capacity"
    STALE_TIMESTAMP = "stale_timestamp"
    FUTURE_TIMESTAMP = "future_timestamp"


def evaluate_quality(record: IsparkRecord, *, now: datetime, max_age: timedelta) -> DataQualityFlag:
    """Return the first failing quality rule for ``record`` (or ``VALID``).

    Rules: coordinates present and inside Istanbul, ``capacity > 0``,
    ``0 <= empty_capacity <= capacity``, and ``now - max_age <= observed_at <= now + 5 min``.
    """
    if record.latitude is None or record.longitude is None:
        return DataQualityFlag.MISSING_COORDINATES
    lat_min, lat_max, lon_min, lon_max = ISTANBUL_BOUNDS
    if not (lat_min <= record.latitude <= lat_max and lon_min <= record.longitude <= lon_max):
        return DataQualityFlag.OUT_OF_BOUNDS
    if record.capacity is None or record.capacity <= 0:
        return DataQualityFlag.INVALID_CAPACITY
    if record.empty_capacity is None or not 0 <= record.empty_capacity <= record.capacity:
        return DataQualityFlag.INVALID_EMPTY_CAPACITY
    observed = record.observed_at if record.observed_at.tzinfo else record.observed_at.replace(tzinfo=timezone.utc)
    if observed > now + FUTURE_TOLERANCE:
        return DataQualityFlag.FUTURE_TIMESTAMP
    if now - observed > max_age:
        return DataQualityFlag.STALE_TIMESTAMP
    return DataQualityFlag.VALID


def to_snapshot(record: IsparkRecord, *, collected_at: datetime, source: str) -> ParkingSnapshot:
    """Convert a **validated** record into a persistable snapshot."""
    assert record.latitude is not None and record.longitude is not None
    assert record.capacity is not None and record.empty_capacity is not None
    occupied = record.capacity - record.empty_capacity
    return ParkingSnapshot(
        park_id=record.park_id,
        name=record.name,
        district=record.district,
        park_type=record.park_type,
        latitude=record.latitude,
        longitude=record.longitude,
        capacity=record.capacity,
        empty_capacity=record.empty_capacity,
        occupancy_rate=round(100.0 * occupied / record.capacity, 2),
        observed_at=record.observed_at,
        collected_at=collected_at,
        source=source,
        data_quality_flag=DataQualityFlag.VALID.value,
    )


@dataclass(slots=True)
class CollectionStats:
    """Outcome of one collection cycle."""

    started_at: datetime
    source: str = "unknown"
    fetched: int = 0
    valid: int = 0
    saved: int = 0
    rejected: dict[str, int] = field(default_factory=dict)
    error: str | None = None


class ParkingSnapshotWorker:
    """Periodic asyncio task collecting ISPARK snapshots.

    Args:
        client: :class:`IsparkClient` (live with mock fallback).
        repository: Snapshot repository.
        interval_seconds: Collection period.
        max_age: Maximum accepted age of an observation.
        run_on_start: Collect immediately on :meth:`start` instead of after one interval.
    """

    def __init__(
        self,
        client: IsparkClient,
        repository: ParkingSnapshotRepository,
        *,
        interval_seconds: float = 900.0,
        max_age: timedelta = timedelta(minutes=60),
        run_on_start: bool = True,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.client = client
        self.repository = repository
        self.interval_seconds = interval_seconds
        self.max_age = max_age
        self.run_on_start = run_on_start
        self.last_stats: CollectionStats | None = None
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None
        self._lock = asyncio.Lock()

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        """Start the background loop (idempotent)."""
        if self.is_running:
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._loop(), name="ispark-snapshot-worker")
        logger.info("ISPARK worker started (every %.0fs)", self.interval_seconds)

    async def stop(self, timeout: float = 10.0) -> None:
        """Signal the loop to stop and wait for it; cancels if it does not finish in time."""
        if self._task is None:
            return
        assert self._stop_event is not None
        self._stop_event.set()
        try:
            await asyncio.wait_for(self._task, timeout=timeout)
        except asyncio.TimeoutError:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        finally:
            self._task = None
            logger.info("ISPARK worker stopped")

    async def run_once(self) -> CollectionStats:
        """Fetch, validate and persist one batch. Never raises; errors are recorded in the stats."""
        async with self._lock:
            now = datetime.now(timezone.utc)
            stats = CollectionStats(started_at=now)
            try:
                result = await self.client.fetch_live()
                stats.source, stats.fetched = result.source, len(result.records)
                flags = Counter[str]()
                valid: list[ParkingSnapshot] = []
                for record in result.records:
                    flag = evaluate_quality(record, now=now, max_age=self.max_age)
                    flags[flag.value] += 1
                    if flag is DataQualityFlag.VALID:
                        valid.append(to_snapshot(record, collected_at=result.fetched_at, source=result.source))
                stats.valid = len(valid)
                stats.rejected = {k: v for k, v in flags.items() if k != DataQualityFlag.VALID.value}
                stats.saved = await asyncio.to_thread(self.repository.save_snapshots, valid)
                stats.error = result.error
                logger.info(
                    "ISPARK cycle: source=%s fetched=%d valid=%d saved=%d rejected=%s",
                    stats.source, stats.fetched, stats.valid, stats.saved, stats.rejected,
                )
            except Exception as exc:  # noqa: BLE001 - worker must survive any failure
                stats.error = f"{type(exc).__name__}: {exc}"
                logger.exception("ISPARK collection cycle failed")
            self.last_stats = stats
            return stats

    async def _loop(self) -> None:
        assert self._stop_event is not None
        if self.run_on_start:
            await self.run_once()
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.interval_seconds)
            except asyncio.TimeoutError:
                await self.run_once()
