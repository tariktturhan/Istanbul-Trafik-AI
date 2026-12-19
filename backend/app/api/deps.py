"""Shared application services and FastAPI dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from app.core.config import Settings
from app.data.ispark_client import IsparkClient
from app.data.parking_repository import ParkingSnapshotRepository
from app.services.benchmark_summary import BenchmarkReportStore
from app.services.inference import TrafficInferenceService
from app.workers.parking_worker import ParkingSnapshotWorker


@dataclass(slots=True)
class AppServices:
    """Long-lived services created in the application lifespan."""

    settings: Settings
    inference: TrafficInferenceService | None
    inference_error: str | None
    benchmark_reports: BenchmarkReportStore
    parking_repository: ParkingSnapshotRepository
    ispark_client: IsparkClient
    parking_worker: ParkingSnapshotWorker


def get_services(request: Request) -> AppServices:
    services: AppServices | None = getattr(request.app.state, "services", None)
    if services is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="application is starting up")
    return services


ServicesDep = Annotated[AppServices, Depends(get_services)]


def get_inference_service(services: ServicesDep) -> TrafficInferenceService:
    if services.inference is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"prediction model unavailable: {services.inference_error or 'not loaded'}",
        )
    return services.inference


InferenceDep = Annotated[TrafficInferenceService, Depends(get_inference_service)]
