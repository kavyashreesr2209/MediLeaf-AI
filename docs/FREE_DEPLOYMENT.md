# 100% Free Deployment Guide (No Credit Card Required)

Deploy **MediLeaf AI** completely free with **zero OOM crashes**:

| Component | Platform | Free Spec | Credit Card |
|---|---|---|---:|
| **FastAPI Backend** (`backend/` + 3 Keras models + Grad-CAM + SHAP) | **Hugging Face Spaces** (Docker SDK) | **2 vCPU, 16 GB RAM**, 50 GB disk | **No** |
| **Streamlit Frontend** (`app.py`, HTTP-only) | **Streamlit Community Cloud** | Free GitHub-linked hosting | **No** |

> Render's free tier only provides **512 MB RAM**, which is too small for TensorFlow + 3 models + SHAP. Hugging Face Spaces gives **16 GB RAM free** — more than enough.

---

## Part 1 — Deploy FastAPI Backend on Hugging Face Spaces (Free 16 GB RAM)

### Step 1: Create a Free Space
1. Sign up / log in at [huggingface.co](https://huggingface.co/).
2. Click **New Space** (or visit [huggingface.co/new-space](https://huggingface.co/new-space)).
3. Fill in:
   - **Space name:** `medileaf-ai-api`
   - **License:** `mit` (or your choice)
   - **SDK:** **Docker** → choose **Blank**
   - **Hardware:** **CPU basic — 2 vCPU • 16 GB • Free**
   - **Visibility:** **Public**
4. Click **Create Space**.

### Step 2: Copy Your Existing Repo Files Into the Space
Your existing `Dockerfile` already runs `tensorflow-cpu` on port `8000` with `--workers 1`, so you only need to push these folders/files from `C:\Users\ADMIN\Desktop\MediLeaf-AI` into the Space repo:

- `Dockerfile`
- `.dockerignore`
- `requirements-backend.txt`
- `backend/`
- `models/`
- `shap/`
- `gradcam/`
- `plots/`
- `results/`

In **Command Prompt** (replace `<YOUR_HF_USERNAME>` with your Hugging Face username):

```cmd
git clone https://huggingface.co/spaces/<YOUR_HF_USERNAME>/medileaf-ai-api C:\Users\ADMIN\Desktop\hf-medileaf-api
robocopy C:\Users\ADMIN\Desktop\MediLeaf-AI\backend C:\Users\ADMIN\Desktop\hf-medileaf-api\backend /E
robocopy C:\Users\ADMIN\Desktop\MediLeaf-AI\models  C:\Users\ADMIN\Desktop\hf-medileaf-api\models /E
robocopy C:\Users\ADMIN\Desktop\MediLeaf-AI\shap    C:\Users\ADMIN\Desktop\hf-medileaf-api\shap /E
robocopy C:\Users\ADMIN\Desktop\MediLeaf-AI\gradcam C:\Users\ADMIN\Desktop\hf-medileaf-api\gradcam /E
robocopy C:\Users\ADMIN\Desktop\MediLeaf-AI\plots   C:\Users\ADMIN\Desktop\hf-medileaf-api\plots /E
robocopy C:\Users\ADMIN\Desktop\MediLeaf-AI\results C:\Users\ADMIN\Desktop\hf-medileaf-api\results /E
copy C:\Users\ADMIN\Desktop\MediLeaf-AI\Dockerfile C:\Users\ADMIN\Desktop\hf-medileaf-api\Dockerfile
copy C:\Users\ADMIN\Desktop\MediLeaf-AI\.dockerignore C:\Users\ADMIN\Desktop\hf-medileaf-api\.dockerignore
copy C:\Users\ADMIN\Desktop\MediLeaf-AI\requirements-backend.txt C:\Users\ADMIN\Desktop\hf-medileaf-api\requirements-backend.txt
```

### Step 3: Set `app_port: 8000` in the Space `README.md`
Open `C:\Users\ADMIN\Desktop\hf-medileaf-api\README.md` and make sure the YAML header at the very top includes `app_port: 8000`:

```yaml
---
title: MediLeaf AI API
emoji: 🌿
colorFrom: green
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
---
```

### Step 4: Push to Hugging Face Spaces
```cmd
cd /d C:\Users\ADMIN\Desktop\hf-medileaf-api
git add .
git commit -m "Deploy MediLeaf AI FastAPI backend"
git push
```
*(When asked for password, use a Hugging Face **Write** Access Token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) — never paste tokens into chat.)*

> **Large binary note:** Hugging Face Space repos automatically track `.keras` / `.npy` via Git LFS (`git lfs install`). If Git LFS is not yet initialized on that folder, run `git lfs install` and `git lfs track "*.keras" "*.npy"` before `git add .`.

### Step 5: Verify the Live API
Wait ~4–7 minutes for the Space status to turn **Running**, then open:
- Health check: `https://<YOUR_HF_USERNAME>-medileaf-ai-api.hf.space/health`
  - Should return `"status": "healthy"`, `"loaded_model_count": 3`
- Swagger docs: `https://<YOUR_HF_USERNAME>-medileaf-ai-api.hf.space/docs`

*(Optional: In Space **Settings → Variables and secrets**, set `CORS_ORIGINS` to your Streamlit URL once Part 2 is live.)*

---

## Part 2 — Deploy Streamlit Frontend on Streamlit Community Cloud (Free)

> **Important tip:** Streamlit Community Cloud automatically installs `requirements.txt`. Because `main`'s `requirements.txt` includes `tensorflow` and `shap` (for local full-stack development), create a tiny lightweight **`frontend`** branch (or use `requirements-frontend.txt` as `requirements.txt` on that branch) so Streamlit Cloud builds in ~30 seconds and uses very little RAM.

### Step 1: Create a Lightweight `streamlit-cloud` Branch (Optional but Recommended)
```cmd
cd /d C:\Users\ADMIN\Desktop\MediLeaf-AI
git checkout -b streamlit-cloud
copy /Y requirements-frontend.txt requirements.txt
git add requirements.txt
git commit -m "Use lightweight frontend-only requirements for Streamlit Cloud"
git push -u origin streamlit-cloud
git checkout main
```

### Step 2: Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub (`kavyashreesr2209`).
2. Click **Create app**.
3. Choose:
   - **Repository:** `kavyashreesr2209/MediLeaf-AI`
   - **Branch:** `streamlit-cloud` *(or `main` if you skipped Step 1)*
   - **Main file path:** `app.py`
4. Click **Advanced settings** → **Python version: `3.12`**.
5. Under **Secrets**, paste (replace `<YOUR_HF_USERNAME>`):
   ```toml
   MEDILEAF_API_URL = "https://<YOUR_HF_USERNAME>-medileaf-ai-api.hf.space"
   MEDILEAF_REQUEST_TIMEOUT = "60"
   MEDILEAF_XAI_TIMEOUT = "180"
   MAX_IMAGE_SIZE_MB = "10"
   ```
6. Click **Deploy!**

### Step 3: Verify End-to-End
1. Wait ~1 minute for Streamlit Cloud to start.
2. Confirm the sidebar badge shows **`● API Online • 3/3 Models`**.
3. Upload a mango leaf image and test **Predict**, **Compare All 3 Models**, **Grad-CAM**, **SHAP**, and **Performance Dashboard**.

---

## Troubleshooting

- **First request slow or API Offline:** Free Hugging Face Spaces sleep after 48 hours of inactivity — simply open the Space URL once to wake it up (~30–60s).
- **SHAP timeout:** Keep `nsamples=5`, `background_samples=2` (defaults).
- **Hugging Face push rejected (binary files >10 MB):** Ensure `git lfs install` and `git lfs track "*.keras" "*.npy"` are run inside the Space clone before committing.
