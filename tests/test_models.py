"""Real Keras model loading, inference, Grad-CAM, SHAP, and live HTTP integration tests."""

from __future__ import annotations

import base64
import io
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import requests
import uvicorn
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import CLASS_NAMES, MODEL_SPECS, SHAP_DIR
from backend.main import create_app
from backend.services.model_service import ModelService


def _get_real_sample_bytes() -> bytes:
    """Use preserved shap_explain_images.npy[0] so tests stay self-contained without raw Dataset."""
    arr = np.load(str(SHAP_DIR / "shap_explain_images.npy"))
    img = Image.fromarray(np.uint8(np.clip(arr[0], 0, 255)), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_real_models_loaded_with_exact_shapes(real_model_service: ModelService) -> None:
    loaded = real_model_service.get_loaded_models()
    assert set(loaded.keys()) == set(MODEL_SPECS.keys())
    for name, model in loaded.items():
        assert tuple(model.input_shape) == (None, 224, 224, 3), name
        assert tuple(model.output_shape) == (None, 8), name
    assert real_model_service.has_shap_background() is True


def test_real_single_and_all_prediction(real_client: TestClient) -> None:
    img_bytes = _get_real_sample_bytes()
    for name in MODEL_SPECS:
        resp = real_client.post(
            "/predict",
            files={"file": ("explain_sample.png", img_bytes, "image/png")},
            data={"model_name": name},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["predicted_disease"] in CLASS_NAMES
        assert 0.0 <= data["confidence"] <= 1.0
        assert abs(sum(data["probabilities"].values()) - 1.0) < 1e-3

    resp_all = real_client.post(
        "/predict-all",
        files={"file": ("explain_sample.png", img_bytes, "image/png")},
    )
    assert resp_all.status_code == 200, resp_all.text
    all_data = resp_all.json()
    assert len(all_data["predictions"]) == 3
    assert all_data["agreement_status"] in {"Unanimous", "Majority", "Disagreement"}


@pytest.mark.parametrize("model_name", ["Custom CNN", "MobileNetV2", "EfficientNetB0"])
def test_real_gradcam_all_three_models(real_client: TestClient, model_name: str) -> None:
    img_bytes = _get_real_sample_bytes()
    resp = real_client.post(
        "/explain/gradcam",
        files={"file": ("explain_sample.png", img_bytes, "image/png")},
        data={"model_name": model_name, "alpha": "0.45"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["target_layer"] == MODEL_SPECS[model_name]["gradcam_target_layer"]
    for key in ("original_image_base64", "heatmap_image_base64", "overlay_image_base64"):
        img = Image.open(io.BytesIO(base64.b64decode(data[key])))
        assert img.size == (224, 224)


def test_real_shap_custom_cnn(real_client: TestClient) -> None:
    img_bytes = _get_real_sample_bytes()
    resp = real_client.post(
        "/explain/shap",
        files={"file": ("explain_sample.png", img_bytes, "image/png")},
        data={"model_name": "Custom CNN", "nsamples": "3", "background_samples": "2"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    plot_img = Image.open(io.BytesIO(base64.b64decode(data["shap_plot_base64"])))
    assert plot_img.width > 100 and plot_img.height > 100
    assert data["stats"]["mean_abs_attribution"] >= 0.0


def test_streamlit_to_fastapi_live_http_workflow(real_model_service: ModelService) -> None:
    """Start Uvicorn on an ephemeral localhost port and verify real HTTP calls (mirroring app.py)."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    live_app = create_app(load_models_on_startup=False, model_service=real_model_service)
    config = uvicorn.Config(live_app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    try:
        # Wait for server readiness
        for _ in range(30):
            try:
                r = requests.get(f"{base_url}/health", timeout=2)
                if r.status_code == 200:
                    break
            except requests.RequestException:
                time.sleep(0.15)
        else:
            pytest.fail("Live Uvicorn server did not become ready in time.")

        assert requests.get(f"{base_url}/health", timeout=5).json()["status"] == "healthy"
        assert len(requests.get(f"{base_url}/models", timeout=5).json()["models"]) == 3
        metrics = requests.get(f"{base_url}/metrics", timeout=5).json()
        assert metrics["test_dataset_size"] == 597

        # Verify static asset serving used by Streamlit XAI gallery & Performance Dashboard
        if metrics["available_plots"]:
            plot_name = metrics["available_plots"][0]
            asset_resp = requests.get(f"{base_url}/assets/plots/{plot_name}", timeout=5)
            assert asset_resp.status_code == 200
            assert asset_resp.headers.get("content-type", "").startswith("image/")

        img_bytes = _get_real_sample_bytes()
        pred_all = requests.post(
            f"{base_url}/predict-all",
            files={"file": ("leaf.png", img_bytes, "image/png")},
            timeout=60,
        )
        assert pred_all.status_code == 200
        assert len(pred_all.json()["predictions"]) == 3
    finally:
        server.should_exit = True
        thread.join(timeout=5)
