"""Aggregated v1 API router."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.api.deps import ServicesDep
from app.api.v1.endpoints import benchmark, fuel, parking, predict, route, vehicles

api_router = APIRouter()
api_router.include_router(predict.router)
api_router.include_router(route.router, prefix="/route")
api_router.include_router(fuel.router, prefix="/fuel")
api_router.include_router(vehicles.router, prefix="/vehicles")
api_router.include_router(benchmark.router, prefix="/benchmark")
api_router.include_router(parking.router, prefix="/parking")


@api_router.get("/health", tags=["system"], summary="Liveness and component status")
async def health(services: ServicesDep) -> dict[str, Any]:
    inference = services.inference
    stats = services.parking_worker.last_stats
    return {
        "status": "ok",
        "model_loaded": inference is not None,
        "model_name": None if inference is None else inference.display_name(inference.default_model),
        "available_models": [] if inference is None else list(inference.available_models),
        "traffic_only": None if inference is None else inference.traffic_only_status(),
        "model_error": services.inference_error,
        "history_locations": 0 if inference is None else len(inference.history),
        "parking_worker_running": services.parking_worker.is_running,
        "parking_last_cycle": None
        if stats is None
        else {"at": stats.started_at.isoformat(), "source": stats.source, "saved": stats.saved, "error": stats.error},
    }
