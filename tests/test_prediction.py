"""Tests for preprocessing, upload validation, single prediction, and agreement logic."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import CLASS_NAMES, MAX_IMAGE_SIZE_BYTES
from backend.main import create_app
from backend.services.prediction_service import decode_and_preprocess_bytes
from tests.conftest import FakeModelService


def test_preprocessing_preserves_raw_float32_range(sample_png_bytes: bytes) -> None:
    prep = decode_and_preprocess_bytes(sample_png_bytes)
    assert prep.image_batch.shape == (1, 224, 224, 3)
    assert prep.image_batch.dtype == np.float32
    # synthetic image color is (40, 140, 55) — must NOT be divided by 255 externally
    assert prep.image_batch.max() > 100.0
    assert np.isclose(prep.image_batch[0, 0, 0, 0], 40.0)
    assert np.isclose(prep.image_batch[0, 0, 0, 1], 140.0)
    assert np.isclose(prep.image_batch[0, 0, 0, 2], 55.0)


def test_single_predict_mocked(mock_client: TestClient, sample_png_bytes: bytes) -> None:
    resp = mock_client.post(
        "/predict",
        files={"file": ("leaf.png", sample_png_bytes, "image/png")},
        data={"model_name": "MobileNetV2"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_name"] == "MobileNetV2"
    assert body["predicted_disease"] == CLASS_NAMES[0]
    assert set(body["probabilities"].keys()) == set(CLASS_NAMES)
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-4


def test_predict_unknown_model_returns_400(mock_client: TestClient, sample_png_bytes: bytes) -> None:
    resp = mock_client.post(
        "/predict",
        files={"file": ("leaf.png", sample_png_bytes, "image/png")},
        data={"model_name": "VGG19"},
    )
    assert resp.status_code == 400
    assert "Unknown model" in resp.json()["detail"]


def test_predict_empty_file_returns_400(mock_client: TestClient) -> None:
    resp = mock_client.post(
        "/predict",
        files={"file": ("empty.png", b"", "image/png")},
        data={"model_name": "Custom CNN"},
    )
    assert resp.status_code == 400


def test_predict_corrupted_image_returns_400(mock_client: TestClient) -> None:
    resp = mock_client.post(
        "/predict",
        files={"file": ("corrupt.png", b"not-a-valid-png-payload", "image/png")},
        data={"model_name": "Custom CNN"},
    )
    assert resp.status_code == 400
    assert "Invalid or corrupted" in resp.json()["detail"]


def test_predict_unsupported_format_returns_415(mock_client: TestClient) -> None:
    resp = mock_client.post(
        "/predict",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
        data={"model_name": "Custom CNN"},
    )
    assert resp.status_code == 415


def test_predict_oversized_upload_returns_413(mock_client: TestClient) -> None:
    oversized = b"\x00" * (MAX_IMAGE_SIZE_BYTES + 1024)
    resp = mock_client.post(
        "/predict",
        files={"file": ("huge.png", oversized, "image/png")},
        data={"model_name": "Custom CNN"},
    )
    assert resp.status_code == 413


def test_predict_all_unanimous_mocked(mock_client: TestClient, sample_png_bytes: bytes) -> None:
    resp = mock_client.post(
        "/predict-all",
        files={"file": ("leaf.png", sample_png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["models_agree"] is True
    assert body["agreement_status"] == "Unanimous"
    assert body["majority_prediction"] == CLASS_NAMES[0]
    assert body["agreement_count"] == 3
    assert body["agreement_percentage"] == 100.0


def test_predict_all_majority_mocked(sample_png_bytes: bytes) -> None:
    svc = FakeModelService(
        {"Custom CNN": 1, "MobileNetV2": 5, "EfficientNetB0": 5}
    )
    app = create_app(load_models_on_startup=False, model_service=svc)
    with TestClient(app) as client:
        resp = client.post(
            "/predict-all",
            files={"file": ("leaf.png", sample_png_bytes, "image/png")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["models_agree"] is False
    assert body["agreement_status"] == "Majority"
    assert body["majority_prediction"] == CLASS_NAMES[5]
    assert body["agreement_count"] == 2
    assert body["agreement_percentage"] == pytest.approx(66.67, abs=0.01)


def test_predict_all_disagreement_does_not_force_majority(sample_png_bytes: bytes) -> None:
    svc = FakeModelService(
        {"Custom CNN": 0, "MobileNetV2": 2, "EfficientNetB0": 7}
    )
    app = create_app(load_models_on_startup=False, model_service=svc)
    with TestClient(app) as client:
        resp = client.post(
            "/predict-all",
            files={"file": ("leaf.png", sample_png_bytes, "image/png")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["models_agree"] is False
    assert body["agreement_status"] == "Disagreement"
    assert body["majority_prediction"] is None
    assert body["agreement_count"] == 1
    assert body["agreement_percentage"] == pytest.approx(33.33, abs=0.01)


def test_xai_validation_bounds_mocked(mock_client: TestClient, sample_png_bytes: bytes) -> None:
    r_gcam = mock_client.post(
        "/explain/gradcam",
        files={"file": ("leaf.png", sample_png_bytes, "image/png")},
        data={"model_name": "Custom CNN", "alpha": "1.5"},
    )
    assert r_gcam.status_code == 400

    r_shap = mock_client.post(
        "/explain/shap",
        files={"file": ("leaf.png", sample_png_bytes, "image/png")},
        data={"model_name": "Custom CNN", "nsamples": "999"},
    )
    assert r_shap.status_code == 400

    r_bad_model = mock_client.post(
        "/explain/gradcam",
        files={"file": ("leaf.png", sample_png_bytes, "image/png")},
        data={"model_name": "ResNet50"},
    )
    assert r_bad_model.status_code == 400
