# MediLeaf AI — System Architecture

This document describes the architecture, data flow, model loading lifecycle, preprocessing guarantees, and explainability pipelines of **MediLeaf AI**.

## 1. High-Level Architecture

```mermaid
flowchart LR
    User(["User / Researcher"]) --> UI["Streamlit Frontend<br/>(app.py :8501)"]

    subgraph Backend["FastAPI Backend (backend/main.py :8000)"]
        direction TB
        R1["Health & Models Router<br/>(/, /health, /models, /metrics)"]
        R2["Prediction Router<br/>(/predict, /predict-all)"]
        R3["Explanation Router<br/>(/explain/gradcam, /explain/shap)"]
        Assets["Static Read-Only Mounts<br/>(/assets/plots, /assets/gradcam, /assets/shap)"]

        MS["ModelService<br/>(loaded once at startup)"]
        PS["PredictionService<br/>(validate + raw [0..255] RGB)"]
        GS["GradCAMService<br/>(cached sub-models)"]
        SS["SHAPService<br/>(GradientExplainer)"]
    end

    UI -- "HTTP / Multipart Upload" --> R1 & R2 & R3
    UI -- "HTTP GET PNG" --> Assets

    R1 --> MS
    R2 --> PS --> MS
    R3 --> GS --> MS
    R3 --> SS --> MS

    subgraph Artifacts["Preserved Read-Only Artifacts"]
        M1["custom_cnn_retrained_best.keras"]
        M2["mobilenetv2_retrained_final.keras"]
        M3["efficientnetb0_retrained_final.keras"]
        BG["shap_background_images.npy"]
        CSV["results/*.csv<br/>(n = 597 metrics & reports)"]
    end

    MS --> M1 & M2 & M3 & BG & CSV
```

## 2. Frontend Architecture (`app.py`)

- Built with **Streamlit** using the preserved green `DM Sans` visual theme.
- **Strictly decoupled:** Zero direct `tensorflow`, `keras`, or `shap` imports in `app.py`. Every inference, explanation, metric, and saved image is fetched from FastAPI over HTTP.
- **Pages:**
  1. `Home Dashboard` — System overview, live model metadata, 8 class descriptions.
  2. `Disease Detection` — Upload validation, single-model inference with probability chart, three-model comparison with honest agreement status.
  3. `Explainable AI` — Grad-CAM (Original / Heatmap / Overlay), SHAP attribution plot & stats, saved retrained XAI asset gallery.
  4. `Performance Dashboard` — Authoritative 597-image metrics, interactive confusion matrices, classification reports, saved comparison graphs, and available training curves.
  5. `About Project` — Architecture, dataset provenance, preserved models, and tech stack.
- **State management:** Uploaded image bytes and generated outputs (`single_result`, `all_result`, `gradcam_result`, `shap_result`) are cached in `st.session_state` and cleared automatically whenever a new image hash is uploaded.

## 3. Backend Architecture (`backend/`)

- **Entry point:** `backend/main.py` (`create_app()` factory for testability).
- **Lifecycle:** Uses FastAPI `lifespan` context manager to instantiate and initialize `ModelService`, `GradCAMService`, and `SHAPService` **once** on startup and store them on `app.state` (no mutable module-level globals).
- **Concurrency:** CPU/GPU TensorFlow predictions and gradient computations execute in Starlette's worker threadpool guarded by `ModelService.predict_lock` so requests do not race inside TF/Keras or Matplotlib.
- **Validation & HTTP Semantics:**
  - Rejects empty uploads (`400`), corrupted/unreadable images (`400`), unsupported extensions/MIME types (`415`), oversized uploads (`413`), unknown model names (`400`), out-of-range XAI parameters (`400`), and unavailable models (`503`).
- **Schemas:** Strict Pydantic v2 models in `backend/schemas/response.py`.

## 4. ML Inference Workflow & Preprocessing Guarantee

```mermaid
sequenceDiagram
    participant U as User (Browser)
    participant S as Streamlit (app.py)
    participant F as FastAPI (/predict-all)
    participant M as ModelService

    U->>S: Upload mango leaf image
    S->>S: Client check (size & Pillow decode)
    S->>F: POST /predict-all (multipart/form-data)
    F->>F: Validate ext, MIME, <=10MB, decode RGB, resize 224x224
    F->>F: Cast float32 [0, 255] (NO external /255)
    F->>M: Predict sequentially (Custom CNN, MobileNetV2, EfficientNetB0)
    M-->>F: 3x softmax probability vectors (len=8)
    F->>F: Compute honest agreement (Unanimous / Majority / Disagreement)
    F-->>S: JSON PredictAllResponse
    S-->>U: Result cards, agreement banner, table & bar chart
```

Each saved `.keras` model (Keras 3.13.2) **bakes its own distinct preprocessing layer internally**:

| Model | Internal Preprocessing Layer(s) | Required External Input |
|---|---|---|
| Custom CNN | `Rescaling(1/255)` | RGB `float32`, `[0, 255]`, `(1, 224, 224, 3)` |
| MobileNetV2 | `TrueDivide(127.5)` → `Subtract(1.0)` | RGB `float32`, `[0, 255]`, `(1, 224, 224, 3)` |
| EfficientNetB0 | `Rescaling(1/255)` → `Normalization` → `Rescaling(per-channel)` | RGB `float32`, `[0, 255]`, `(1, 224, 224, 3)` |

Applying `/255.0` externally would cause **double-preprocessing** and break predictions across all three models.

## 5. Grad-CAM Workflow (`backend/services/gradcam_service.py`)

- Target layers verified directly inside the saved `.keras` graphs:
  - **Custom CNN:** `conv2d_3` (flat Functional walk skipping `InputLayer`)
  - **MobileNetV2:** `mobilenetv2_1.00_224` → `Conv_1` (sub-model cached once per model instance)
  - **EfficientNetB0:** `efficientnetb0` → `top_conv` (sub-model cached once per model instance)
- Computes `ReLU(Σ w_k A_k)` normalized to `[0, 1]`, resizes with bilinear interpolation to `224 × 224`, applies Matplotlib's `jet` colormap (`matplotlib.colormaps["jet"]`), blends over the original image with configurable `alpha`, and returns base64-encoded PNGs for Original, Heatmap, and Overlay.

## 6. SHAP Workflow (`backend/services/shap_service.py`)

- Reuses `shap.GradientExplainer` with the preserved reference array `shap/shap_background_images.npy` (`(10, 224, 224, 3)`, `float32`, `[0, 254.83]`).
- Bounds `background_samples` (`1–5`, default `2`) and `nsamples` (`1–20`, default `5`) to keep CPU runtime predictable.
- Normalizes multi-version SHAP outputs via `select_shap_class()` to `(N, H, W, C)`.
- Passes raw `[0, 255]` `image_batch` to `GradientExplainer` for accurate attributions, and scales **only the display copy** to `[0, 1]` before calling `shap.image_plot(..., show=False)` to avoid Matplotlib RGB clipping warnings.
- Renders headlessly via `matplotlib.use("Agg")` and returns a base64 PNG plus min/max/mean-abs/positive/negative pixel statistics.
