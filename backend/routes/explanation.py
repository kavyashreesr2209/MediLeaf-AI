"""Explainable AI routes for Grad-CAM and SHAP."""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from starlette.concurrency import run_in_threadpool

from backend.config import (
    DEFAULT_SHAP_BACKGROUND_SAMPLES,
    DEFAULT_SHAP_NSAMPLES,
    MODEL_SPECS,
    resolve_model_name,
)
from backend.schemas.response import GradCAMResponse, SHAPResponse
from backend.services.gradcam_service import GradCAMService
from backend.services.model_service import ModelNotAvailableError, ModelService
from backend.services.prediction_service import validate_and_preprocess_upload
from backend.services.shap_service import SHAPService

logger = logging.getLogger("medileaf.routes.explanation")
router = APIRouter(prefix="/explain", tags=["Explainable AI"])


def _get_services(request: Request) -> tuple[ModelService, GradCAMService, SHAPService]:
    return (
        request.app.state.model_service,
        request.app.state.gradcam_service,
        request.app.state.shap_service,
    )


@router.post("/gradcam", response_model=GradCAMResponse, summary="Grad-CAM Explanation")
async def explain_gradcam(
    request: Request,
    file: UploadFile = File(..., description="Mango leaf image file"),
    model_name: str = Form(..., description="Custom CNN, MobileNetV2, or EfficientNetB0"),
    class_index: Optional[int] = Form(
        default=None,
        description="Optional class index (0..7); defaults to the model's predicted class.",
    ),
    alpha: float = Form(
        default=0.45,
        description="Heatmap overlay opacity in [0.05, 0.95].",
    ),
) -> GradCAMResponse:
    """Generate Grad-CAM original, heatmap, and overlay PNG visualizations."""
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
    model_service, gradcam_service, _ = _get_services(request)

    try:
        result = await run_in_threadpool(
            gradcam_service.generate,
            model_service,
            canonical,
            prep,
            class_index,
            alpha,
        )
    except ModelNotAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Grad-CAM generation failed for model '%s'", canonical)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Grad-CAM generation failed: {exc}",
        ) from exc

    return GradCAMResponse(**result)


@router.post("/shap", response_model=SHAPResponse, summary="SHAP Explanation")
async def explain_shap(
    request: Request,
    file: UploadFile = File(..., description="Mango leaf image file"),
    model_name: str = Form(..., description="Custom CNN, MobileNetV2, or EfficientNetB0"),
    class_index: Optional[int] = Form(
        default=None,
        description="Optional class index (0..7); defaults to the model's predicted class.",
    ),
    nsamples: int = Form(
        default=DEFAULT_SHAP_NSAMPLES,
        description="Number of SHAP GradientExplainer samples (bounded for safety).",
    ),
    background_samples: int = Form(
        default=DEFAULT_SHAP_BACKGROUND_SAMPLES,
        description="Number of background reference images (bounded for safety).",
    ),
) -> SHAPResponse:
    """Generate SHAP GradientExplainer feature contribution visualization."""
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
    model_service, _, shap_service = _get_services(request)

    try:
        result = await run_in_threadpool(
            shap_service.generate,
            model_service,
            canonical,
            prep,
            class_index,
            nsamples,
            background_samples,
        )
    except ModelNotAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("SHAP generation failed for model '%s'", canonical)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"SHAP generation failed: {exc}",
        ) from exc

    return SHAPResponse(**result)
