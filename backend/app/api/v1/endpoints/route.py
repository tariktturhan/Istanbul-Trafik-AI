"""Anywhere-to-anywhere driving route and Istanbul place search."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from app.api.deps import InferenceDep
from app.schemas.route import PlaceSearchResponse, RoutePredictRequest, RoutePredictResponse
from app.services.routing_service import RoutingError, predict_driving_route, search_places

logger = logging.getLogger(__name__)
router = APIRouter(tags=["route"])


@router.post(
    "/predict",
    response_model=RoutePredictResponse,
    summary="Dynamic driving route with per-segment XGBoost speeds",
)
async def predict_route(payload: RoutePredictRequest, service: InferenceDep) -> RoutePredictResponse:
    """OSRM geometry scored cell by cell with the xgb_v003 traffic model."""
    try:
        return await predict_driving_route(
            service,
            payload.start.lat,
            payload.start.lon,
            payload.end.lat,
            payload.end.lon,
            payload.departure_time,
            payload.horizon_hours,
        )
    except RoutingError as exc:
        raise HTTPException(exc.status_code, detail=exc.detail) from exc
    except Exception as exc:  # noqa: BLE001 - OSRM/model stalls must not become HTTP 500
        logger.warning("Route predict failed: %s", exc)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Rota şu an hesaplanamadı.") from exc


@router.get(
    "/search",
    response_model=PlaceSearchResponse,
    summary="Search Istanbul places (OpenStreetMap Nominatim)",
)
async def search(
    q: Annotated[str, Query(max_length=120, description="Place name, e.g. Kadıköy or Ataşehir.")] = "",
) -> PlaceSearchResponse:
    """Proxies Nominatim and keeps hits inside the Istanbul bounding box."""
    try:
        return await search_places(q)
    except RoutingError as exc:
        if exc.status_code >= 500:
            logger.warning("Place search failed: %s", exc.detail)
            return PlaceSearchResponse(results=[])
        raise HTTPException(exc.status_code, detail=exc.detail) from exc
