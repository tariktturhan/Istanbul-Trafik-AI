"""SQLite persistence for validated ISPARK snapshots (SQLAlchemy 2.0, sync engine).

Datetimes are stored as naive UTC (SQLite has no tz type) and returned as
tz-aware UTC. ``(park_id, observed_at)`` is unique, so re-collecting the same
observation is idempotent. Calls are blocking; async callers should wrap them
in ``asyncio.to_thread``.

Sensor filtering for features
-----------------------------
All valid snapshots are stored (the live map shows every facility), but only
sensor-backed facilities may feed model features:

* **Type**: ``KAPALI`` / ``KATLI`` / ``AÇIK`` car parks. Roadside parking
  (``YOL ÜSTÜ``) has no occupancy sensors and reports near-constant ~100 %.
* **Capacity**: ``capacity > 0``.
* **Stuck sensors**: facilities reporting a constant >= 99.5 % occupancy over
  a long enough window (default >= 8 observations spanning >= 6 h). Short
  windows are never judged, since a busy garage can truly be full for an hour.

:func:`corridor_parking_occupancy` then turns filtered snapshots into an
hourly, capacity-weighted occupancy rate per traffic segment within a radius.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from sqlalchemy import DateTime, Float, Integer, String, UniqueConstraint, create_engine, func, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


SENSOR_PARK_TYPE_KEYWORDS: Final[tuple[str, ...]] = ("kapali", "katli", "acik")
NON_SENSOR_PARK_TYPE_KEYWORDS: Final[tuple[str, ...]] = ("yol ustu", "yolustu")
STUCK_FULL_THRESHOLD: Final[float] = 99.5
STUCK_MIN_OBSERVATIONS: Final[int] = 8
STUCK_MIN_SPAN: Final[timedelta] = timedelta(hours=6)
EARTH_RADIUS_M: Final[float] = 6_371_000.0
SNAPSHOT_COLUMNS: Final[tuple[str, ...]] = (
    "park_id", "name", "district", "park_type", "latitude", "longitude",
    "capacity", "empty_capacity", "occupancy_rate", "observed_at",
)
PARKING_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "parking_occupancy_rate",
    "parking_facility_count",
    "parking_capacity",
)


class Base(DeclarativeBase):
    pass


class IsparkSnapshotRow(Base):
    __tablename__ = "ispark_snapshots"
    __table_args__ = (UniqueConstraint("park_id", "observed_at", name="uq_park_observed_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    park_id: Mapped[int] = mapped_column(Integer, index=True)
    name: Mapped[str] = mapped_column(String(200))
    district: Mapped[str | None] = mapped_column(String(100), nullable=True)
    park_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    latitude: Mapped[float] = mapped_column(Float)
    longitude: Mapped[float] = mapped_column(Float)
    capacity: Mapped[int] = mapped_column(Integer)
    empty_capacity: Mapped[int] = mapped_column(Integer)
    occupancy_rate: Mapped[float] = mapped_column(Float)
    observed_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    collected_at: Mapped[datetime] = mapped_column(DateTime)
    source: Mapped[str] = mapped_column(String(16))
    data_quality_flag: Mapped[str] = mapped_column(String(32))


@dataclass(frozen=True, slots=True)
class ParkingSnapshot:
    """Detached, validated snapshot record."""

    park_id: int
    name: str
    district: str | None
    park_type: str | None
    latitude: float
    longitude: float
    capacity: int
    empty_capacity: int
    occupancy_rate: float
    observed_at: datetime
    collected_at: datetime
    source: str
    data_quality_flag: str


class ParkingSnapshotRepository:
    """Thin repository over the ``ispark_snapshots`` table."""

    def __init__(self, database_url: str) -> None:
        if database_url.startswith("sqlite:///") and ":memory:" not in database_url:
            Path(database_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self._engine: Engine = create_engine(
            database_url,
            connect_args={"check_same_thread": False} if database_url.startswith("sqlite") else {},
            future=True,
        )
        Base.metadata.create_all(self._engine)
        self._sessions = sessionmaker(self._engine, expire_on_commit=False)

    def save_snapshots(self, snapshots: Sequence[ParkingSnapshot]) -> int:
        """Insert snapshots, ignoring duplicates; returns the number of new rows."""
        if not snapshots:
            return 0
        values = [
            {
                "park_id": s.park_id,
                "name": s.name,
                "district": s.district,
                "park_type": s.park_type,
                "latitude": s.latitude,
                "longitude": s.longitude,
                "capacity": s.capacity,
                "empty_capacity": s.empty_capacity,
                "occupancy_rate": s.occupancy_rate,
                "observed_at": _to_naive_utc(s.observed_at),
                "collected_at": _to_naive_utc(s.collected_at),
                "source": s.source,
                "data_quality_flag": s.data_quality_flag,
            }
            for s in snapshots
        ]
        statement = sqlite_insert(IsparkSnapshotRow).values(values).on_conflict_do_nothing(
            index_elements=["park_id", "observed_at"]
        )
        with self._sessions.begin() as session:
            result = session.execute(statement)
        return int(result.rowcount or 0)

    def latest_snapshots(self, *, district: str | None = None) -> list[ParkingSnapshot]:
        """Most recent snapshot per facility, optionally filtered by district (see :func:`normalize_district`)."""
        latest = (
            select(IsparkSnapshotRow.park_id, func.max(IsparkSnapshotRow.observed_at).label("observed_at"))
            .group_by(IsparkSnapshotRow.park_id)
            .subquery()
        )
        query = select(IsparkSnapshotRow).join(
            latest,
            (IsparkSnapshotRow.park_id == latest.c.park_id)
            & (IsparkSnapshotRow.observed_at == latest.c.observed_at),
        )
        with self._sessions() as session:
            rows = session.scalars(query.order_by(IsparkSnapshotRow.park_id)).all()
        snapshots = [_to_snapshot(row) for row in rows]
        if district:
            wanted = normalize_district(district)
            snapshots = [s for s in snapshots if s.district and normalize_district(s.district) == wanted]
        return snapshots

    def count(self) -> int:
        with self._sessions() as session:
            return int(session.scalar(select(func.count()).select_from(IsparkSnapshotRow)) or 0)

    def snapshot_frame(self, *, start: datetime | None = None, end: datetime | None = None) -> pd.DataFrame:
        """All snapshots with ``start <= observed_at < end`` as a frame (``observed_at`` tz-aware UTC)."""
        query = select(IsparkSnapshotRow)
        if start is not None:
            query = query.where(IsparkSnapshotRow.observed_at >= _to_naive_utc(start))
        if end is not None:
            query = query.where(IsparkSnapshotRow.observed_at < _to_naive_utc(end))
        with self._sessions() as session:
            rows = session.scalars(query.order_by(IsparkSnapshotRow.observed_at)).all()
        frame = pd.DataFrame(
            [{c: getattr(row, c) for c in SNAPSHOT_COLUMNS} for row in rows], columns=list(SNAPSHOT_COLUMNS)
        )
        frame["observed_at"] = pd.to_datetime(frame["observed_at"]).dt.tz_localize("UTC")
        return frame

    def sensor_snapshot_frame(
        self, *, start: datetime | None = None, end: datetime | None = None
    ) -> pd.DataFrame:
        """:meth:`snapshot_frame` restricted to sensor-backed facilities (see :func:`filter_sensor_snapshots`)."""
        return filter_sensor_snapshots(self.snapshot_frame(start=start, end=end))

    def corridor_occupancy(
        self,
        segments: pd.DataFrame,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        radius_m: float = 1000.0,
        timezone_name: str = "Europe/Istanbul",
    ) -> pd.DataFrame:
        """Hourly capacity-weighted occupancy per segment (see :func:`corridor_parking_occupancy`)."""
        return corridor_parking_occupancy(
            self.sensor_snapshot_frame(start=start, end=end),
            segments,
            radius_m=radius_m,
            timezone_name=timezone_name,
        )

    def dispose(self) -> None:
        self._engine.dispose()


_TURKISH_I = str.maketrans({"İ": "i", "I": "i", "ı": "i"})


def normalize_district(value: str) -> str:
    """Case-, Turkish-dotted-i- and accent-insensitive key ("FATİH" == "fatih" == "Fatih")."""
    decomposed = unicodedata.normalize("NFKD", value.strip().translate(_TURKISH_I).lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def is_sensor_park_type(park_type: str | None) -> bool:
    """``True`` for sensor-backed ISPARK types (``KAPALI``/``KATLI``/``AÇIK`` car parks), ``False`` for roadside/unknown."""
    if not park_type:
        return False
    key = normalize_district(park_type)
    if any(word in key for word in NON_SENSOR_PARK_TYPE_KEYWORDS):
        return False
    return any(word in key for word in SENSOR_PARK_TYPE_KEYWORDS)


def stuck_full_facilities(
    snapshots: pd.DataFrame,
    *,
    threshold: float = STUCK_FULL_THRESHOLD,
    min_observations: int = STUCK_MIN_OBSERVATIONS,
    min_span: timedelta = STUCK_MIN_SPAN,
) -> set[int]:
    """Facilities whose every observation is ``>= threshold`` % over a window long enough to judge."""
    if snapshots.empty:
        return set()
    stats = snapshots.groupby("park_id").agg(
        n=("occupancy_rate", "size"),
        low=("occupancy_rate", "min"),
        first=("observed_at", "min"),
        last=("observed_at", "max"),
    )
    stuck = (stats["n"] >= min_observations) & (stats["low"] >= threshold) & (
        stats["last"] - stats["first"] >= pd.Timedelta(min_span)
    )
    return {int(park_id) for park_id in stats.index[stuck]}


def filter_sensor_snapshots(
    snapshots: pd.DataFrame,
    *,
    threshold: float = STUCK_FULL_THRESHOLD,
    min_observations: int = STUCK_MIN_OBSERVATIONS,
    min_span: timedelta = STUCK_MIN_SPAN,
) -> pd.DataFrame:
    """Keep sensor-backed facility types with positive capacity and drop stuck-at-full sensors."""
    if snapshots.empty:
        return snapshots.copy()
    kept = snapshots.loc[snapshots["park_type"].map(is_sensor_park_type) & (snapshots["capacity"] > 0)]
    stuck = stuck_full_facilities(kept, threshold=threshold, min_observations=min_observations, min_span=min_span)
    return kept.loc[~kept["park_id"].isin(stuck)].reset_index(drop=True)


def haversine_m(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Great-circle distance in metres (broadcasting)."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = phi2 - phi1, np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def corridor_parking_occupancy(
    snapshots: pd.DataFrame,
    segments: pd.DataFrame,
    *,
    radius_m: float = 1000.0,
    timezone_name: str = "Europe/Istanbul",
) -> pd.DataFrame:
    """Hourly capacity-weighted parking occupancy around each traffic segment.

    For segment ``s`` and local hour ``t`` (snapshots observed in ``[t, t+1h)``,
    averaged per facility first)::

        parking_occupancy_rate = Σ_i capacity_i · occupancy_i / Σ_i capacity_i

    over facilities ``i`` within ``radius_m`` of the segment, i.e. occupied
    spaces / total spaces in percent. Pass **filtered** snapshots
    (:func:`filter_sensor_snapshots`).

    Args:
        snapshots: ``park_id, latitude, longitude, capacity, occupancy_rate, observed_at``.
        segments: ``location_id, latitude, longitude`` (one row per segment is used).
        radius_m: Search radius in metres.
        timezone_name: Local timezone of the returned tz-naive ``timestamp``
            (same convention as the traffic pipeline).

    Returns:
        ``location_id, timestamp`` + :data:`PARKING_FEATURE_COLUMNS`; only
        (segment, hour) pairs with at least one nearby observation appear.
    """
    columns = ["location_id", "timestamp", *PARKING_FEATURE_COLUMNS]
    if radius_m <= 0:
        raise ValueError("radius_m must be positive")
    if snapshots.empty or segments.empty:
        return pd.DataFrame(columns=columns)

    observed = pd.to_datetime(snapshots["observed_at"], utc=True)
    hourly = (
        snapshots.assign(timestamp=observed.dt.tz_convert(timezone_name).dt.tz_localize(None).dt.floor("h"))
        .groupby(["park_id", "timestamp"], as_index=False)
        .agg(
            occupancy_rate=("occupancy_rate", "mean"),
            capacity=("capacity", "last"),
            latitude=("latitude", "last"),
            longitude=("longitude", "last"),
        )
    )
    facilities = hourly.groupby("park_id")[["latitude", "longitude"]].last()
    segs = segments.drop_duplicates("location_id")[["location_id", "latitude", "longitude"]]

    distances = haversine_m(
        segs["latitude"].to_numpy(dtype=np.float64)[:, None],
        segs["longitude"].to_numpy(dtype=np.float64)[:, None],
        facilities["latitude"].to_numpy(dtype=np.float64)[None, :],
        facilities["longitude"].to_numpy(dtype=np.float64)[None, :],
    )
    seg_idx, fac_idx = np.nonzero(distances <= radius_m)
    if len(seg_idx) == 0:
        return pd.DataFrame(columns=columns)
    pairs = pd.DataFrame(
        {
            "location_id": segs["location_id"].astype(str).to_numpy()[seg_idx],
            "park_id": facilities.index.to_numpy()[fac_idx],
        }
    )

    joined = pairs.merge(hourly, on="park_id", how="inner")
    joined["_weighted"] = joined["occupancy_rate"] * joined["capacity"]
    grouped = joined.groupby(["location_id", "timestamp"], as_index=False).agg(
        _weighted=("_weighted", "sum"),
        parking_capacity=("capacity", "sum"),
        parking_facility_count=("park_id", "nunique"),
    )
    grouped["parking_occupancy_rate"] = grouped["_weighted"] / grouped["parking_capacity"]
    grouped["parking_facility_count"] = grouped["parking_facility_count"].astype("float64")
    grouped["parking_capacity"] = grouped["parking_capacity"].astype("float64")
    return grouped[columns].sort_values(["location_id", "timestamp"]).reset_index(drop=True)


def _to_naive_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _to_snapshot(row: IsparkSnapshotRow) -> ParkingSnapshot:
    return ParkingSnapshot(
        park_id=row.park_id,
        name=row.name,
        district=row.district,
        park_type=row.park_type,
        latitude=row.latitude,
        longitude=row.longitude,
        capacity=row.capacity,
        empty_capacity=row.empty_capacity,
        occupancy_rate=row.occupancy_rate,
        observed_at=row.observed_at.replace(tzinfo=timezone.utc),
        collected_at=row.collected_at.replace(tzinfo=timezone.utc),
        source=row.source,
        data_quality_flag=row.data_quality_flag,
    )
