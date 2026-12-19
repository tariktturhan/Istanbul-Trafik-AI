"""Live ISPARK parking markers for the map."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import APIRouter, Query

from app.api.deps import ServicesDep
from app.schemas.parking import ParkingFacility, ParkingLiveResponse, ParkingSource

router = APIRouter(tags=["parking"])


@router.get(
    "/live",
    response_model=ParkingLiveResponse,
    summary="Latest validated occupancy per ISPARK facility",
)
async def live_parking(
    services: ServicesDep,
    district: Annotated[str | None, Query(max_length=64, description="Filter by district, e.g. KADIKÖY.")] = None,
    refresh: Annotated[bool, Query(description="Force a collection cycle before responding.")] = False,
) -> ParkingLiveResponse:
    """Serves the newest stored snapshot per facility.

    A collection cycle is triggered first if forced, if the database is
    empty, or if the newest snapshot is older than the staleness limit.
    """
    repository = services.parking_repository
    max_age = timedelta(minutes=services.settings.ispark_max_staleness_minutes)

    snapshots = await asyncio.to_thread(repository.latest_snapshots, district=district)
    is_stale = bool(snapshots) and datetime.now(timezone.utc) - max(s.observed_at for s in snapshots) > max_age
    refreshed = False
    if refresh or not snapshots or is_stale:
        await services.parking_worker.run_once()
        snapshots = await asyncio.to_thread(repository.latest_snapshots, district=district)
        refreshed = True

    sources = {s.source for s in snapshots}
    source: ParkingSource = "mock" if "mock" in sources else ("live" if refreshed and snapshots else "database")
    facilities = [
        ParkingFacility(
            park_id=s.park_id,
            name=s.name,
            district=s.district,
            latitude=s.latitude,
            longitude=s.longitude,
            capacity=s.capacity,
            empty_capacity=s.empty_capacity,
            occupancy_rate=s.occupancy_rate,
            updated_at=s.observed_at,
        )
        for s in snapshots
    ]
    return ParkingLiveResponse(
        facilities=facilities,
        count=len(facilities),
        source=source,
        updated_at=max((f.updated_at for f in facilities), default=None),
    )
