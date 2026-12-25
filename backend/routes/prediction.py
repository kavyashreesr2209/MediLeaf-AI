"""Single-model and three-model prediction routes."""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from starlette.concurrency import run_in_threadpool

from backend.config import MODEL_SPECS, resolve_model_name
from backend.schemas.response import PredictAllResponse, PredictionResponse
from backend.services.model_service import ModelNotAvailableError, ModelService
from backend.services.prediction_service import (
    predict_all_models,
    predict_single,
    validate_and_preprocess_upload,
)

logger = logging.getLogger("medileaf.routes.prediction")
router = APIRouter(tags=["Prediction"])


def _get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


@router.post("/predict", response_model=PredictionResponse, summary="Single Model Prediction")
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Mango leaf image file"),
    model_name: str = Form(..., description="Custom CNN, MobileNetV2, or EfficientNetB0"),
) -> PredictionResponse:
    """Classify an uploaded mango leaf image using one selected model."""
    canonical = resolve_model_name(model_name)
    if canonical is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unknown model '{model_name}'. "
                f"Available models: {', '.join(MODEL_SPECS.keys())}."
            ),
        )

    prep = await validate_and_preprocess_upload(file)
    service = _get_model_service(request)

    try:
        result = await run_in_threadpool(predict_single, service, canonical, prep)
    except ModelNotAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Prediction error for model '%s'", canonical)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc

    return PredictionResponse(**result)


@router.post(
    "/predict-all",
    response_model=PredictAllResponse,
    summary="Three-Model Comparison Prediction",
)
async def predict_all(
    request: Request,
    file: UploadFile = File(..., description="Mango leaf image file"),
) -> PredictAllResponse:
    """Run all three trained models on the same image and report honest agreement."""
    prep = await validate_and_preprocess_upload(file)
    service = _get_model_service(request)

    try:
        result = await run_in_threadpool(predict_all_models, service, prep)
    except ModelNotAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Three-model prediction error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Three-model prediction failed: {exc}",
        ) from exc

    return PredictAllResponse(**result)
