# 🌿 MediLeaf AI
**Explainable Deep Learning-Based Mango Leaf Disease Classification System**

MediLeaf AI is a full-stack, explainable AI application that classifies mango leaf images into **8 disease and health categories** using three preserved Keras deep learning models (**Custom CNN**, **MobileNetV2**, and **EfficientNetB0**), served through a **FastAPI** backend and visualized in an interactive **Streamlit** dashboard with **Grad-CAM** and **SHAP** explanations.

---

## Problem Statement & Objectives

Manual identification of mango leaf diseases in orchards is time-consuming, subjective, and error-prone. Black-box deep learning classifiers achieve high accuracy, but agricultural users and researchers need **transparent, inspectable explanations** alongside predictions.

**Objectives:**
1. Preserve and serve three high-accuracy deep learning models evaluated on a **leakage-free, hash-deduplicated dataset (3,979 images; 597 test images)**.
2. Provide **honest three-model comparison** in the UI without forcing agreement on ties (while the backend API also supports single-model inference via `POST /predict`).
3. Provide **complementary Explainable AI** via **Grad-CAM** (spatial activation maps) and **SHAP** (pixel-level attributions).
4. Deliver a clean, maintainable full-stack architecture (**FastAPI + Streamlit + pytest + Master Colab Notebook**).

---

## System Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed component documentation and Mermaid sequence/flowchart diagrams.

- **Frontend:** Streamlit (`app.py`) — communicates exclusively with FastAPI via HTTP (no direct ML imports), organized into 4 pages: **Home Dashboard**, **Disease Detection** (Compare All 3 Models with cards, agreement banner & bar chart), **Explainable AI** (2-panel Grad-CAM `Original` + `Overlay` and SHAP), and **About Project**.
- **Backend:** FastAPI (`backend/`) — loads all three `.keras` models once at startup via `lifespan`, validates uploads strictly, caches Grad-CAM sub-models, and exposes REST endpoints + static asset mounts.
- **ML Models:** Three preserved Keras 3.13.2 models (`compile=False`) expecting raw RGB `float32 [0, 255]` input (`224 × 224 × 3`), each containing its own baked-in preprocessing layer.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Deep Learning | Python 3.12, TensorFlow 2.21, Keras 3.16 |
| Explainable AI | SHAP (`GradientExplainer`), Grad-CAM (`tf.GradientTape`) |
| Backend API | FastAPI, Uvicorn, Pydantic v2, Python-Multipart |
| Frontend UI | Streamlit, Requests, Matplotlib, Pillow, Pandas |
| Testing | Pytest, FastAPI `TestClient`, HTTPX |
| Experimentation | Google Colab (`notebooks/MediLeaf_AI_Master_Notebook.ipynb`) |

---

## Disease Classification Classes (Exact Order)

| Index | Class Name | Leakage-Free Total | Test Split |
|---:|---|---:|---:|
| 0 | Anthracnose | 486 | 73 |
| 1 | Bacterial Canker | 500 | 75 |
| 2 | Cutting Weevil | 500 | 75 |
| 3 | Die Back | 493 | 74 |
| 4 | Gall Midge | 500 | 75 |
| 5 | Healthy | 500 | 75 |
| 6 | Powdery Mildew | 500 | 75 |
| 7 | Sooty Mould | 500 | 75 |
| **Total** | **8 classes** | **3,979** | **597** |

---

## Preserved Models

| Model | File | Size | Parameters | Grad-CAM Layer |
|---|---|---:|---:|---|
| Custom CNN | `models/custom_cnn_retrained_best.keras` | 5.33 MB | 458,184 | `conv2d_3` |
| MobileNetV2 | `models/mobilenetv2_retrained_final.keras` | 24.50 MB | 2,587,976 | `Conv_1` (inside `mobilenetv2_1.00_224`) |
| EfficientNetB0 | `models/efficientnetb0_retrained_final.keras` | 27.69 MB | 4,059,819 | `top_conv` (inside `efficientnetb0`) |

---

## Authoritative Test Performance (`n = 597` Leakage-Free Test Split)

Source: `results/three_model_test_metrics.csv` (verified verbatim; never modified or fabricated).

| Metric | Custom CNN | MobileNetV2 | EfficientNetB0 |
|---|---:|---:|---:|
| **Accuracy** | 0.994975 | 0.996650 | 0.996650 |
| **Macro Precision** | 0.995109 | 0.996711 | 0.996667 |
| **Macro Recall** | 0.995000 | 0.996621 | 0.996667 |
| **Macro F1** | 0.994999 | 0.996643 | 0.996667 |
| **Weighted F1** | 0.994974 | 0.996650 | 0.996650 |

---

## Installation & Setup (From Scratch)

### Prerequisites
- **Git** and **Python 3.12**

### 1. Clone the Repository
```cmd
git clone https://github.com/kavyashreesr2209/MediLeaf-AI.git
cd MediLeaf-AI
```

### 2. Create a Python 3.12 Virtual Environment
**Windows (Command Prompt / PowerShell):**
```cmd
py -3.12 -m venv .venv
```
**Linux / macOS:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
**Windows (Command Prompt / PowerShell — run one line at a time):**
```cmd
.venv\Scripts\python.exe -m pip install --upgrade pip
```
```cmd
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
**Linux / macOS:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running the Application Locally (2 Terminals)

### Terminal 1 — Start FastAPI Backend
**Windows:**
```cmd
.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```
**Linux / macOS:**
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Wait ~15–30 seconds until `Uvicorn running on http://127.0.0.1:8000` appears.
- Health check: `http://127.0.0.1:8000/health` (`"status": "healthy"`, `"loaded_model_count": 3`)
- Swagger UI docs: `http://127.0.0.1:8000/docs`

### Terminal 2 — Start Streamlit Frontend
Open a **second** terminal inside `MediLeaf-AI`:

**Windows:**
```cmd
.venv\Scripts\streamlit.exe run app.py --server.port 8501
```
**Linux / macOS:**
```bash
streamlit run app.py --server.port 8501
```
Open: `http://localhost:8501`

Press `Ctrl + C` in both terminals to stop the servers.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API name, version, and running status |
| `GET` | `/health` | Health status, model load count, SHAP background status |
| `GET` | `/models` | Model architectures, params, preprocessing, and evaluation metrics |
| `GET` | `/metrics` | Authoritative metrics, classification reports, confusion matrices, training logs |
| `POST` | `/predict` | Single-model inference (`file`, `model_name`) |
| `POST` | `/predict-all` | Three-model comparison with honest agreement & majority logic (`file`) |
| `POST` | `/explain/gradcam` | Grad-CAM original, heatmap, and overlay PNGs (`file`, `model_name`, `alpha`) |
| `POST` | `/explain/shap` | SHAP `GradientExplainer` plot & attribution stats (`file`, `model_name`, `nsamples`, `background_samples`) |

Static read-only assets: `/assets/plots/*`, `/assets/gradcam/*`, `/assets/shap/*`.

---

## Master Google Colab Notebook

Open [notebooks/MediLeaf_AI_Master_Notebook.ipynb](notebooks/MediLeaf_AI_Master_Notebook.ipynb) in Google Colab (with Google Drive mounted) or Jupyter to reproduce model loading, inference, evaluation reports, confusion matrices, Grad-CAM, SHAP, and API verification end-to-end across 22 structured sections.

---

## Testing

```bash
pytest -v
```
See `docs/TEST_REPORT.md` for executed test results distinguishing mocked API validation tests from real model inference tests.

---

## Repository Structure

```text
MediLeaf-AI/
├── app.py                        # Streamlit frontend (HTTP client to FastAPI)
├── requirements.txt              # Verified Python 3.12 dependencies
├── README.md
├── .gitignore
├── .env.example
├── backend/
│   ├── config.py
│   ├── main.py
│   ├── routes/                   # health.py, prediction.py, explanation.py
│   ├── services/                 # model, prediction, gradcam, shap services
│   └── schemas/                  # response.py (Pydantic v2)
├── models/                       # Three preserved .keras models (57.52 MB total)
├── notebooks/
│   └── MediLeaf_AI_Master_Notebook.ipynb
├── shap/                         # Background/explain .npy & retrained SHAP PNGs
├── gradcam/                      # Retrained Grad-CAM comparison PNG
├── plots/                        # Authoritative metric & confusion matrix PNGs
├── results/                      # Authoritative CSVs, training logs, leakage-free splits
├── docs/                         # PROJECT_AUDIT_REPORT.md, ARCHITECTURE.md, TEST_REPORT.md
└── tests/                        # Automated pytest suite
```

---

## Screenshots

Store UI demonstration screenshots in `docs/screenshots/` for final presentations and portfolio review.

---

## Cloud Deployment (Render)

See [docs/RENDER_DEPLOYMENT.md](docs/RENDER_DEPLOYMENT.md) for deploying via the included [render.yaml](render.yaml) Blueprint:
- **Backend (`medileaf-ai-api`):** Docker (`Dockerfile` + `requirements-backend.txt` using `tensorflow-cpu`), Render **Standard (2 GB RAM)**, `--workers 1`, health check `/health`.
- **Frontend (`medileaf-ai-ui`):** Python (`requirements-frontend.txt`), Render **Free (512 MB RAM)** or Streamlit Community Cloud.

---

## Project Limitations

- Training history CSVs for `EfficientNetB0` were not present in the original Drive folder and are omitted rather than fabricated.
- Native Windows TensorFlow >= 2.11 executes on CPU only; SHAP `GradientExplainer` is computationally intensive on CPU (bounded via `nsamples` and `background_samples`).
- Dataset images come from the curated MangoLeafBD benchmark (controlled background); real-world field images with occlusion, severe lighting variation, or non-mango leaves may produce overconfident out-of-distribution predictions.

## Future Enhancements

- Add out-of-distribution / non-leaf rejection classifier before disease classification.
- Add GPU-accelerated deployment (Docker + CUDA on Linux) and optional ONNX / TFLite export for mobile edge inference.
- Add multi-image batch inference and downloadable PDF diagnostic reports.
- Add automated CI workflow (GitHub Actions) running fast mocked API tests on every push.
