# Deploying MediLeaf AI on Render

This guide deploys **MediLeaf AI** using the included [render.yaml](../render.yaml) Blueprint:

| Service | Runtime | Render Plan | RAM | Purpose |
|---|---|---|---:|---|
| `medileaf-ai-api` | Docker (`python:3.12-slim`) | **Standard** | 2 GB | FastAPI backend + `tensorflow-cpu` + 3 preserved Keras models + Grad-CAM + SHAP |
| `medileaf-ai-ui` | Python (`3.12.2`) | **Free** | 512 MB | Lightweight Streamlit HTTP client (`app.py`, zero ML imports) |

> **Why Standard (2 GB) for the backend?** TensorFlow + Python + all 3 loaded `.keras` models + Grad-CAM/SHAP gradients exceed Render's 512 MB Free/Starter limit and will be OOM-killed (`Exit 137`). The Streamlit frontend has zero ML imports and runs comfortably on the **Free** plan (or **Streamlit Community Cloud** for free).

---

## 1. Important Git Storage Note (`.keras` Models)

- Total size of all 3 preserved `.keras` models is **57.52 MB** (largest single file: `27.69 MB`), well under GitHub's 100 MB per-file limit.
- **Recommended for Render:** Commit `*.keras` and `*.npy` **directly via normal Git** (without Git LFS) so Render's standard clone always pulls the real model files with zero extra LFS configuration.

---

## 2. Deploy via Render Blueprint

1. Push this repository to GitHub.
2. Sign in to [Render](https://dashboard.render.com/).
3. Click **New → Blueprint**.
4. Connect your `MediLeaf-AI` GitHub repository.
5. Render detects `render.yaml` automatically and creates both services:
   - `medileaf-ai-api` (Docker, health check `/health`, single Uvicorn worker `--workers 1`)
   - `medileaf-ai-ui` (Python, Streamlit)
6. Click **Apply** and wait for the initial build (~4–7 minutes for Docker `tensorflow-cpu` install).

---

## 3. Post-Deploy Wiring Check

1. Confirm `medileaf-ai-api` is **Live** and check:
   - `https://<your-api-service>.onrender.com/health` → `"status": "healthy"`, `"loaded_model_count": 3`
   - `https://<your-api-service>.onrender.com/docs` → Swagger UI
2. Copy the exact public HTTPS URL of `medileaf-ai-api` and ensure `MEDILEAF_API_URL` on `medileaf-ai-ui` matches it (no trailing slash).
3. Copy the exact public HTTPS URL of `medileaf-ai-ui` and ensure `CORS_ORIGINS` on `medileaf-ai-api` includes it.
4. Open the Streamlit URL and verify the sidebar shows **● API Online • 3/3 Models**.

---

## 4. Operational Notes

- **Single Worker (`--workers 1`):** Keeps exactly one copy of all 3 Keras models in RAM.
- **SHAP Runtime:** On 1 CPU, SHAP `GradientExplainer` typically takes ~15–60 seconds; defaults are safely bounded (`background_samples=2`, `nsamples=5`).
- **Free Frontend Sleep:** If `medileaf-ai-ui` uses Render Free, it sleeps after 15 minutes of inactivity and wakes on the next visit (~20–30s).
- **Local Docker Test (Optional):**
  ```bash
  docker build -t medileaf-ai-api .
  docker run -p 8000:8000 medileaf-ai-api
  ```
