# MediLeaf AI — Automated Test Report

> **Executed:** 2026-12-25  
> **Environment:** Windows (CPU) • Python 3.12.2 • pytest 9.2.0 • TensorFlow 2.21.0 • Keras 3.16.0 • SHAP 0.54.1  
> **Result:** **23 / 23 PASSED** (`51.29s`, 19 non-blocking deprecation/library warnings)

---

## 1. Execution Summary

| Category | Count | Passed | Failed |
|---|---:|---:|---:|
| Mocked API & Validation Tests | 16 | 16 | 0 |
| Real Keras Model Inference & XAI Tests | 6 | 6 | 0 |
| Live Uvicorn HTTP Integration Test | 1 | 1 | 0 |
| **Total** | **23** | **23** | **0** |

> All tests below were **actually executed** via `pytest -v`. No unexecuted tests are marked as passed.

---

## 2. Detailed Test Results

### A. Mocked API, Schema, Metrics & Validation Tests (16 tests — `FakeModelService` / CSVs)

| Test Name | Description | Mode | Status |
|---|---|---|---|
| `test_root_endpoint_mocked` | Verifies `GET /` returns API name, version, and `"running"` | Mocked | PASS |
| `test_health_endpoint_healthy_mocked` | Verifies `GET /health` reports `healthy` and `3/3` loaded | Mocked | PASS |
| `test_health_endpoint_degraded_when_models_not_loaded` | Verifies `GET /health` reports `degraded` when `0/3` loaded | Mocked | PASS |
| `test_models_endpoint_returns_exact_specs_mocked` | Verifies `GET /models` returns exact class order, `[224,224,3]`, `597`, and exact `.keras` filenames | Mocked | PASS |
| `test_metrics_endpoint_matches_authoritative_values` | Verifies `GET /metrics` matches authoritative `n=597` metrics to 6 decimals and all 3 confusion matrices sum to `597` | Real CSVs | PASS |
| `test_preprocessing_preserves_raw_float32_range` | Verifies RGB image becomes `(1,224,224,3)` `float32` in `[0,255]` (no `/255`) | Unit | PASS |
| `test_single_predict_mocked` | Verifies `POST /predict` schema, probability keys, and sum ≈ 1.0 | Mocked | PASS |
| `test_predict_unknown_model_returns_400` | Verifies unknown model (`VGG19`) returns HTTP `400` | Mocked | PASS |
| `test_predict_empty_file_returns_400` | Verifies empty upload returns HTTP `400` | Mocked | PASS |
| `test_predict_corrupted_image_returns_400` | Verifies corrupted PNG bytes return HTTP `400` | Mocked | PASS |
| `test_predict_unsupported_format_returns_415` | Verifies `.txt` / `text/plain` upload returns HTTP `415` | Mocked | PASS |
| `test_predict_oversized_upload_returns_413` | Verifies > 10 MB upload returns HTTP `413` | Mocked | PASS |
| `test_predict_all_unanimous_mocked` | Verifies 3/3 agreement returns `Unanimous` & `100.0%` | Mocked | PASS |
| `test_predict_all_majority_mocked` | Verifies 2/3 agreement returns `Majority` & `66.67%` | Mocked | PASS |
| `test_predict_all_disagreement_does_not_force_majority` | Verifies 1/1/1 tie returns `Disagreement`, `majority_prediction=None`, `33.33%` | Mocked | PASS |
| `test_xai_validation_bounds_mocked` | Verifies invalid `alpha`, `nsamples`, and model name return HTTP `400` | Mocked | PASS |

### B. Real Preserved Keras Model, XAI & Live Server Tests (7 tests)

| Test Name | Description | Mode | Status |
|---|---|---|---|
| `test_real_models_loaded_with_exact_shapes` | Loads all 3 `.keras` files (`compile=False`), verifies `(None,224,224,3)` → `(None,8)` & SHAP background array | Real ML | PASS |
| `test_real_single_and_all_prediction` | Runs `/predict` (all 3 models) and `/predict-all` on preserved `shap_explain_images.npy[0]` | Real ML | PASS |
| `test_real_gradcam_all_three_models[Custom CNN]` | Generates Grad-CAM from `conv2d_3`, decodes 224×224 original/heatmap/overlay PNGs | Real ML | PASS |
| `test_real_gradcam_all_three_models[MobileNetV2]` | Generates Grad-CAM from `Conv_1`, decodes 224×224 original/heatmap/overlay PNGs | Real ML | PASS |
| `test_real_gradcam_all_three_models[EfficientNetB0]` | Generates Grad-CAM from `top_conv`, decodes 224×224 original/heatmap/overlay PNGs | Real ML | PASS |
| `test_real_shap_custom_cnn` | Runs `shap.GradientExplainer` (`nsamples=3`, `bg=2`), decodes PNG plot, verifies non-negative finite stats | Real ML | PASS |
| `test_streamlit_to_fastapi_live_http_workflow` | Launches real Uvicorn server on ephemeral localhost port; verifies HTTP `/health`, `/models`, `/metrics`, `/assets/plots/*`, and `/predict-all` | Live HTTP + Real ML | PASS |

### C. Additional Phase 2 Spot-Check (Outside Pytest)
- Ran live inference on **8 verified `splits_leakage_free/test.csv` images** (1 per class):
  - **Custom CNN:** 8/8 correct (99.40%–100.00%)
  - **MobileNetV2:** 8/8 correct (99.99%–100.00%)
  - **EfficientNetB0:** 8/8 correct (99.73%–100.00%)
- Verified full-dataset authoritative metrics remain untouched (`n = 597`).

---

## 3. Warnings Recorded (Non-Blocking)

1. `StarletteDeprecationWarning`: `httpx` with `starlette.testclient` recommends `httpx2` (from FastAPI/Starlette internals).
2. `DeprecationWarning`: Pillow `Image.fromarray(..., mode=...)` parameter deprecated in Pillow 13 (`gradcam_service.py` and `test_models.py`).
3. `StarletteDeprecationWarning`: `HTTP_413_REQUEST_ENTITY_TOO_LARGE` deprecated in favor of `HTTP_413_CONTENT_TOO_LARGE` (`prediction_service.py`).
4. `UserWarning` (Keras): Functional `input_layer` structure warning emitted internally by `shap.GradientExplainer`.

## 4. Errors & Known Limitations

- **Errors:** None (0 failed tests).
- **Not tested interactively in browser:** Visual UI layout clicking in Streamlit browser session (Streamlit syntax/imports verified via `py_compile`, HTTP backend endpoints verified live via `requests` against real Uvicorn).
- **SHAP live pytest coverage:** Tested on `Custom CNN` to keep CPU test runtime under 1 minute (`51.29s`); MobileNetV2 and EfficientNetB0 share the same `SHAPService` code path.
- **Colab execution:** `MediLeaf_AI_Master_Notebook.ipynb` is JSON + AST validated locally; full Colab Drive-mounted execution must be run in Google Colab.
