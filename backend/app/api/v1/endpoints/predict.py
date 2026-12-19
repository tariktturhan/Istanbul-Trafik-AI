"""Prediction card and XAI factor endpoints."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from app.api.deps import InferenceDep
from app.schemas.traffic import (
    LocationExplainRequest,
    LocationPredictRequest,
    PredictionResponse,
    ServingModel,
    XAIExplainResponse,
)
from app.services.artifacts import ModelNotAvailableError

logger = logging.getLogger(__name__)
router = APIRouter(tags=["prediction"])
_EXPLAIN_TIMEOUT_SECONDS = 12.0


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Multi-horizon (+1h/+3h/+6h) speed and congestion forecast",
)
async def predict(
    payload: LocationPredictRequest,
    service: InferenceDep,
    model: Annotated[
        ServingModel | None,
        Query(
            description=(
                "'best' = validation-selected tree model, 'ensemble' = inverse-MAE weighted "
                "RF/XGBoost/LSTM blend. Defaults to the server's TRAFIK_SERVING_MODEL."
            )
        ),
    ] = None,
) -> PredictionResponse:
    """Runs the serving model for t+1 and recursively extends to +3h and +6h."""
    try:
        return await service.forecast(payload, model=model)
    except ModelNotAvailableError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc


@router.post(
    "/explain",
    response_model=XAIExplainResponse,
    summary="SHAP factor breakdown of the +1h prediction",
)
async def explain(
    payload: LocationExplainRequest,
    service: InferenceDep,
    top_k: Annotated[int, Query(ge=1, le=10, description="Number of factors to return.")] = 4,
) -> XAIExplainResponse:
    """TreeSHAP contributions of the best tree model, grouped into human-readable factors."""
    try:
        return await asyncio.wait_for(service.explain(payload, top_k=top_k), timeout=_EXPLAIN_TIMEOUT_SECONDS)
    except TimeoutError:
        logger.warning("Explain timed out for %s", payload.location_id)
        return _explain_fallback(payload, "Açıklama zaman aşımına uğradı; mevcut hız korundu.")
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - a slow explainer must not surface as HTTP 500
        logger.warning("Explain failed for %s: %s", payload.location_id, exc)
        return _explain_fallback(payload, "Açıklama şu an üretilemedi; mevcut hız korundu.")


def _explain_fallback(payload: LocationExplainRequest, summary: str) -> XAIExplainResponse:
    return XAIExplainResponse(
        location_id=payload.location_id,
        base_value=payload.current_speed,
        predicted_speed=payload.current_speed,
        top_factors=[],
        summary_text=summary,
        model_name="unavailable",
        traffic_only_fallback=True,
    )
