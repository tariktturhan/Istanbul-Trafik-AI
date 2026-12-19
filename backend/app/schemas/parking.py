"""Pydantic V2 contracts for live ISPARK parking map markers."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ParkingSource = Literal["live", "mock", "database"]


class ParkingFacility(BaseModel):
    """One parking facility marker."""

    model_config = ConfigDict(extra="forbid")

    park_id: int
    name: str
    district: str | None = None
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    capacity: int = Field(gt=0)
    empty_capacity: int = Field(ge=0)
    occupancy_rate: float = Field(ge=0.0, le=100.0, description="Occupied share of capacity (%).")
    updated_at: datetime


class ParkingLiveResponse(BaseModel):
    """Latest validated snapshot per facility."""

    model_config = ConfigDict(extra="forbid")

    facilities: list[ParkingFacility]
    count: int = Field(ge=0)
    source: ParkingSource
    updated_at: datetime | None = None
