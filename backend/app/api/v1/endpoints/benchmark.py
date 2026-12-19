"""Model benchmark comparison endpoint (bar + radar charts)."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, status

from app.api.deps import ServicesDep
from app.schemas.traffic import BenchmarkSummaryResponse, RadarMetricName
from app.services.artifacts import BenchmarkReportNotFoundError
from app.services.benchmark_summary import build_benchmark_summary, fallback_benchmark_report

logger = logging.getLogger(__name__)

router = APIRouter(tags=["benchmark"])


@router.get(
    "/metrics",
    response_model=BenchmarkSummaryResponse,
    summary="MAE scores per model and 5-axis radar metrics",
)
async def benchmark_metrics(
    services: ServicesDep,
    split: Annotated[Literal["train", "validation", "test"], Query()] = "test",
    variant: Annotated[str | None, Query(description="'full' (with weather) or 'no_weather'.")] = None,
    radar_metric: Annotated[RadarMetricName, Query()] = "skill",
) -> BenchmarkSummaryResponse:
    try:
        report, updated_at = await asyncio.to_thread(services.benchmark_reports.load)
    except BenchmarkReportNotFoundError as exc:
        logger.info("No benchmark report on disk (%s); serving baseline metrics", exc)
        report, updated_at = fallback_benchmark_report(), None
    try:
        return build_benchmark_summary(
            report, split=split, variant=variant, radar_metric=radar_metric, updated_at=updated_at
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
