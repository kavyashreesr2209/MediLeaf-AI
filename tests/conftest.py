"""Shared fixtures separating fast mocked API tests from real Keras inference tests."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Iterator, List

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import CLASS_NAMES, MODEL_SPECS
from backend.main import create_app
from backend.services.model_service import ModelService


def make_png_bytes(width: int = 240, height: int = 240, color=(40, 140, 55)) -> bytes:
    """Create a valid synthetic RGB PNG image in memory."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeKerasModel:
    """Deterministic lightweight stub returning fixed class probabilities."""

    def __init__(self, target_index: int, prob: float = 0.92) -> None:
        self.target_index = target_index
        self.prob = prob
        self.last_input: np.ndarray | None = None
        self.trainable_weights: List[np.ndarray] = []

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        self.last_input = np.array(x, copy=True)
        rem = (1.0 - self.prob) / (len(CLASS_NAMES) - 1)
        out = np.full((1, len(CLASS_NAMES)), rem, dtype="float32")
        out[0, self.target_index] = self.prob
        return out

    def count_params(self) -> int:
        return 100


class FakeModelService(ModelService):
    """In-memory ModelService subclass for fast mocked endpoint validation tests."""

    def __init__(self, class_indices: dict[str, int] | None = None) -> None:
        super().__init__()
        indices = class_indices or {name: 0 for name in MODEL_SPECS}
        self._models = {
            name: FakeKerasModel(indices[name], prob=0.90) for name in MODEL_SPECS
        }
        self._model_stats = {
            name: {"total_params": 100, "trainable_params": 100, "size_bytes": 1024}
            for name in MODEL_SPECS
        }
        self._shap_background = np.zeros((2, 224, 224, 3), dtype="float32")
        self.is_initialized = True


@pytest.fixture
def sample_png_bytes() -> bytes:
    return make_png_bytes()


@pytest.fixture
def mock_client() -> Iterator[TestClient]:
    """FastAPI TestClient backed by deterministic FakeModelService (unanimous)."""
    app = create_app(load_models_on_startup=False, model_service=FakeModelService())
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="session")
def real_model_service() -> ModelService:
    """Load the three real preserved Keras models once for the entire test session."""
    svc = ModelService()
    svc.load_all()
    return svc


@pytest.fixture(scope="session")
def real_client(real_model_service: ModelService) -> Iterator[TestClient]:
    """FastAPI TestClient backed by the real preserved Keras models."""
    app = create_app(load_models_on_startup=False, model_service=real_model_service)
    with TestClient(app) as client:
        yield client
