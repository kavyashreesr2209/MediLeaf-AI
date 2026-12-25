"""FastAPI entry point for MediLeaf AI backend."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import (
    API_DESCRIPTION,
    API_NAME,
    API_VERSION,
    CORS_ORIGINS,
    GRADCAM_DIR,
    PLOTS_DIR,
    SHAP_DIR,
)
from backend.routes import explanation, health, prediction
from backend.services.gradcam_service import GradCAMService
from backend.services.model_service import ModelService
from backend.services.shap_service import SHAPService

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("medileaf.main")


def create_app(
    load_models_on_startup: bool = True,
    model_service: Optional[ModelService] = None,
    gradcam_service: Optional[GradCAMService] = None,
    shap_service: Optional[SHAPService] = None,
) -> FastAPI:
    """Create and configure the MediLeaf AI FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        svc = model_service if model_service is not None else ModelService()
        app.state.model_service = svc
        app.state.gradcam_service = (
            gradcam_service if gradcam_service is not None else GradCAMService()
        )
        app.state.shap_service = (
            shap_service if shap_service is not None else SHAPService()
        )

        if load_models_on_startup and not svc.is_initialized:
            logger.info("Starting MediLeaf AI backend; loading ML models once...")
            svc.load_all()
        yield
        logger.info("Shutting down MediLeaf AI backend.")

    app = FastAPI(
        title=API_NAME,
        version=API_VERSION,
        description=API_DESCRIPTION,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # API routers
    app.include_router(health.router)
    app.include_router(prediction.router)
    app.include_router(explanation.router)

    # Read-only static mounts for existing evaluation plots & pre-generated XAI assets
    if PLOTS_DIR.exists():
        app.mount("/assets/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")
    if GRADCAM_DIR.exists():
        app.mount(
            "/assets/gradcam", StaticFiles(directory=str(GRADCAM_DIR)), name="gradcam"
        )
    if SHAP_DIR.exists():
        app.mount("/assets/shap", StaticFiles(directory=str(SHAP_DIR)), name="shap")

    return app


app = create_app()
