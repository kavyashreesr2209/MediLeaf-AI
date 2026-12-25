"""Health, metadata, and evaluation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.config import (
    API_NAME,
    API_VERSION,
    CLASS_NAMES,
    IMAGE_SIZE,
    INPUT_CHANNELS,
    TEST_DATASET_SIZE,
)
from backend.schemas.response import (
    EvaluationDashboardResponse,
    HealthResponse,
    ModelsResponse,
    RootResponse,
)
from backend.services.model_service import ModelService

router = APIRouter(tags=["System & Models"])


def _get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


@router.get("/", response_model=RootResponse, summary="API Root")
def root() -> RootResponse:
    """Return API name, version, and running status."""
    return RootResponse(
        name=API_NAME,
        version=API_VERSION,
        status="running",
        docs_url="/docs",
    )


@router.get("/health", response_model=HealthResponse, summary="Health Check")
def health(request: Request) -> HealthResponse:
    """Return backend health, model loading status, and available model details."""
    service = _get_model_service(request)
    models = service.get_health_models()
    loaded_count = sum(1 for m in models if m["loaded"])
    total_count = len(models)
    all_loaded = loaded_count == total_count and total_count > 0

    return HealthResponse(
        status="healthy" if all_loaded else "degraded",
        backend_status="running",
        models_loaded=all_loaded,
        loaded_model_count=loaded_count,
        total_model_count=total_count,
        shap_background_available=service.has_shap_background(),
        models=models,
    )


@router.get("/models", response_model=ModelsResponse, summary="List Models")
def list_models(request: Request) -> ModelsResponse:
    """Return metadata and verified evaluation metrics for all three models."""
    service = _get_model_service(request)
    return ModelsResponse(
        models=service.get_model_details(),
        classes=list(CLASS_NAMES),
        input_shape=[IMAGE_SIZE[0], IMAGE_SIZE[1], INPUT_CHANNELS],
        test_dataset_size=TEST_DATASET_SIZE,
    )


@router.get(
    "/metrics",
    response_model=EvaluationDashboardResponse,
    summary="Authoritative Evaluation Metrics",
)
def get_metrics(request: Request) -> EvaluationDashboardResponse:
    """Return authoritative test metrics, reports, confusion matrices, and logs."""
    service = _get_model_service(request)
    return EvaluationDashboardResponse(**service.get_evaluation_dashboard_data())
