"""Tests for root, health, model metadata, and authoritative metrics endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.config import API_NAME, API_VERSION, CLASS_NAMES, MODEL_SPECS, TEST_DATASET_SIZE
from backend.main import create_app
from backend.services.model_service import ModelService


EXPECTED_AUTHORITATIVE_METRICS = {
    "Custom CNN": {
        "Accuracy": 0.994975,
        "Macro Precision": 0.995109,
        "Macro Recall": 0.995000,
        "Macro F1": 0.994999,
        "Weighted F1": 0.994974,
    },
    "MobileNetV2": {
        "Accuracy": 0.996650,
        "Macro Precision": 0.996711,
        "Macro Recall": 0.996621,
        "Macro F1": 0.996643,
        "Weighted F1": 0.996650,
    },
    "EfficientNetB0": {
        "Accuracy": 0.996650,
        "Macro Precision": 0.996667,
        "Macro Recall": 0.996667,
        "Macro F1": 0.996667,
        "Weighted F1": 0.996650,
    },
}


def test_root_endpoint_mocked(mock_client: TestClient) -> None:
    resp = mock_client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == API_NAME
    assert body["version"] == API_VERSION
    assert body["status"] == "running"


def test_health_endpoint_healthy_mocked(mock_client: TestClient) -> None:
    resp = mock_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["models_loaded"] is True
    assert body["loaded_model_count"] == 3
    assert body["total_model_count"] == 3
    assert body["shap_background_available"] is True


def test_health_endpoint_degraded_when_models_not_loaded() -> None:
    empty_svc = ModelService()
    empty_svc.is_initialized = True
    app = create_app(load_models_on_startup=False, model_service=empty_svc)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["models_loaded"] is False
        assert body["loaded_model_count"] == 0


def test_models_endpoint_returns_exact_specs_mocked(mock_client: TestClient) -> None:
    resp = mock_client.get("/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["classes"] == CLASS_NAMES
    assert body["input_shape"] == [224, 224, 3]
    assert body["test_dataset_size"] == TEST_DATASET_SIZE
    returned_names = [m["name"] for m in body["models"]]
    assert returned_names == list(MODEL_SPECS.keys())
    returned_files = {m["name"]: m["filename"] for m in body["models"]}
    assert returned_files == {k: v["filename"] for k, v in MODEL_SPECS.items()}


def test_metrics_endpoint_matches_authoritative_values(mock_client: TestClient) -> None:
    resp = mock_client.get("/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert body["test_dataset_size"] == 597
    assert body["total_leakage_free_images"] == 3979
    summary = {row["Model"]: row for row in body["summary_metrics"]}
    assert set(summary.keys()) == set(EXPECTED_AUTHORITATIVE_METRICS.keys())
    for model_name, expected in EXPECTED_AUTHORITATIVE_METRICS.items():
        for metric_key, expected_val in expected.items():
            assert round(summary[model_name][metric_key], 6) == pytest.approx(
                expected_val, abs=1e-6
            )
    # Confusion matrices must each sum to 597 test images
    for model_name, cm_obj in body["confusion_matrices"].items():
        total = sum(sum(row) for row in cm_obj["matrix"])
        assert total == 597, f"{model_name} CM sum was {total}, expected 597"
