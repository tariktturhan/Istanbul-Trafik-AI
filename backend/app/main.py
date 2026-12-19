"""FastAPI entrypoint for the Istanbul Traffic AI backend.

Run locally::

    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.deps import AppServices
from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.data.ispark_client import IsparkClient
from app.data.parking_repository import ParkingSnapshotRepository
from app.services.artifacts import ModelNotAvailableError
from app.services.benchmark_summary import BenchmarkReportStore
from app.services.inference import TrafficInferenceService
from app.workers.parking_worker import ParkingSnapshotWorker

logger = logging.getLogger(__name__)


async def _load_inference(settings: Settings) -> tuple[TrafficInferenceService | None, str | None]:
    """Pre-load the serving model; failures leave the API up with prediction endpoints returning 503."""
    try:
        service = await asyncio.to_thread(TrafficInferenceService.from_settings, settings)
    except ModelNotAvailableError as exc:
        logger.warning("Prediction model not available: %s", exc)
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001 - corrupt artifacts must not crash startup
        logger.exception("Failed to load prediction model")
        return None, f"{type(exc).__name__}: {exc}"
    logger.info("Prediction model loaded: %s", service.model_name)
    return service, None


def create_app(
    settings: Settings | None = None,
    *,
    inference_service: TrafficInferenceService | None = None,
    ispark_client: IsparkClient | None = None,
    parking_repository: ParkingSnapshotRepository | None = None,
) -> FastAPI:
    """Application factory; optional arguments allow dependency injection in tests."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if inference_service is not None:
            inference, inference_error = inference_service, None
        else:
            inference, inference_error = await _load_inference(settings)

        client = ispark_client or IsparkClient(settings)
        repository = parking_repository or ParkingSnapshotRepository(settings.ispark_db_url)
        worker = ParkingSnapshotWorker(
            client,
            repository,
            interval_seconds=settings.ispark_poll_interval_seconds,
            max_age=timedelta(minutes=settings.ispark_max_staleness_minutes),
        )
        app.state.services = AppServices(
            settings=settings,
            inference=inference,
            inference_error=inference_error,
            benchmark_reports=BenchmarkReportStore(settings),
            parking_repository=repository,
            ispark_client=client,
            parking_worker=worker,
        )
        if settings.ispark_worker_enabled:
            await worker.start()
        try:
            yield
        finally:
            await worker.stop()
            if inference is not None:
                await inference.aclose()
            await client.aclose()
            repository.dispose()
            app.state.services = None

    app = FastAPI(
        title=settings.project_name,
        version="0.3.0",
        description="Traffic speed forecasting, explainability, benchmarks and live ISPARK parking.",
        lifespan=lifespan,
    )

    origins = ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*", "Bypass-Tunnel-Reminder", "User-Agent", "Content-Type", "Accept", "Authorization"],
    )
    app.include_router(api_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
