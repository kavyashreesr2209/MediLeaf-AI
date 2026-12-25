"""MediLeaf AI — Streamlit frontend communicating with the FastAPI backend via HTTP."""

from __future__ import annotations

import base64
import hashlib
import io
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError

load_dotenv()

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

def _get_setting(key: str, default: str) -> str:
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key)
        if secret_val is not None and str(secret_val).strip():
            return str(secret_val).strip()
    except Exception:
        pass
    return default


DEFAULT_API_URL = _get_setting("MEDILEAF_API_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = int(_get_setting("MEDILEAF_REQUEST_TIMEOUT", "60"))
XAI_TIMEOUT = int(_get_setting("MEDILEAF_XAI_TIMEOUT", "180"))
MAX_UPLOAD_MB = float(_get_setting("MAX_IMAGE_SIZE_MB", "10"))
ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png", "webp", "bmp"]

MODEL_OPTIONS = ["Custom CNN", "MobileNetV2", "EfficientNetB0"]

CLASS_DESCRIPTIONS: Dict[str, str] = {
    "Anthracnose": "Fungal infection causing dark, sunken lesions on leaves, stems, and fruits.",
    "Bacterial Canker": "Bacterial disease producing dark, water-soaked angular spots with yellow halos.",
    "Cutting Weevil": "Pest damage characterized by clean semicircular or straight cuts on young leaves.",
    "Die Back": "Fungal condition causing browning and drying from leaf tips and twigs inward.",
    "Gall Midge": "Insect pest causing small blisters or gall-like swellings on leaf surfaces.",
    "Healthy": "Normal mango leaf showing uniform green coloration with no visible disease symptoms.",
    "Powdery Mildew": "Fungal disease appearing as white to grayish powdery coating across leaf surfaces.",
    "Sooty Mould": "Black, velvety fungal coating growing on honeydew secretions across the leaf blade.",
}

st.set_page_config(
    page_title="MediLeaf AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# 2. CUSTOM CSS (preserved visual identity)
# --------------------------------------------------

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #f3faf3, #ffffff, #e8f5e9);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #063b27, #075b36);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stSidebar"] input {
    color: #063b27 !important;
    background-color: #f3faf3 !important;
}

.hero {
    background: linear-gradient(110deg, #063b27, #12834b);
    padding: 32px 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 22px;
    box-shadow: 0 8px 25px rgba(0,80,40,.13);
}

.hero h1 {
    font-size: 41px;
    font-weight: 800;
    margin-bottom: 6px;
}

.hero h3 {
    margin-top: 0;
    margin-bottom: 8px;
    color: #e9f9ef;
}

.hero p {
    font-size: 16px;
    color: #e0f4e7;
    margin-bottom: 4px;
}

.section-title {
    color: #075b36;
    font-size: 24px;
    font-weight: 800;
    margin-top: 14px;
    margin-bottom: 12px;
}

.info-card {
    background: white;
    border: 1px solid #d8eadc;
    border-radius: 16px;
    padding: 20px;
    min-height: 132px;
    box-shadow: 0 4px 15px rgba(0,70,30,.05);
    margin-bottom: 12px;
}

.info-card h3, .info-card h4 {
    color: #087443;
    margin-top: 0;
    margin-bottom: 6px;
}

.info-card p {
    color: #52665a;
    font-size: 14px;
    margin-bottom: 0;
}

.result-card {
    background: linear-gradient(120deg, #e3f8e9, #ffffff);
    border: 1px solid #b9e5c4;
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 12px;
}

.result-card h3 {
    color: #0b6e41;
    margin-top: 0;
    margin-bottom: 4px;
}

.result-card h2 {
    color: #063b27;
    margin-top: 0;
    margin-bottom: 6px;
}

.status-pill {
    display: inline-block;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 6px;
}

.status-ok { background: #16a05d; color: #ffffff !important; }
.status-warn { background: #d9822b; color: #ffffff !important; }
.status-err { background: #c0392b; color: #ffffff !important; }

.small-note {
    color: #64756a;
    font-size: 13px;
}

.stButton > button {
    background: linear-gradient(90deg, #087443, #16a05d);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 22px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background: #075b36;
    color: white;
    border: none;
}

.footer {
    background: #063b27;
    color: white;
    text-align: center;
    padding: 18px;
    border-radius: 15px;
    margin-top: 32px;
}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------
# 3. FASTAPI HTTP CLIENT HELPERS
# --------------------------------------------------

def api_get(base_url: str, path: str, timeout: int = 10) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        resp = requests.get(f"{base_url}{path}", timeout=timeout)
        if resp.status_code == 200:
            return resp.json(), None
        return None, _extract_error(resp)
    except requests.ConnectionError:
        return None, f"Cannot reach FastAPI backend at {base_url}. Start the backend server first."
    except requests.Timeout:
        return None, f"Request to {path} timed out after {timeout}s."
    except Exception as exc:
        return None, f"Unexpected request error: {exc}"


def api_post_image(
    base_url: str,
    path: str,
    file_bytes: bytes,
    filename: str,
    content_type: str,
    data: Optional[Dict[str, Any]] = None,
    timeout: int = REQUEST_TIMEOUT,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    files = {"file": (filename, file_bytes, content_type)}
    try:
        resp = requests.post(
            f"{base_url}{path}",
            files=files,
            data=data or {},
            timeout=timeout,
        )
        if resp.status_code == 200:
            return resp.json(), None
        return None, _extract_error(resp)
    except requests.ConnectionError:
        return None, f"Cannot reach FastAPI backend at {base_url}. Start the backend server first."
    except requests.Timeout:
        return None, f"Request to {path} timed out after {timeout}s."
    except Exception as exc:
        return None, f"Unexpected request error: {exc}"


def _extract_error(resp: requests.Response) -> str:
    try:
        payload = resp.json()
        detail = payload.get("detail", resp.text)
    except ValueError:
        detail = resp.text
    return f"HTTP {resp.status_code}: {detail}"


def decode_b64_image(b64_str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64_str)))


def validate_client_image(file_bytes: bytes, filename: str) -> Tuple[Optional[Image.Image], Optional[str]]:
    if not file_bytes:
        return None, "Uploaded file is empty."
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        return None, f"File size ({size_mb:.2f} MB) exceeds maximum limit of {MAX_UPLOAD_MB:.1f} MB."
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.load()
        return img, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"Unable to decode '{filename}' as a valid image: {exc}"


def show_hero() -> None:
    st.markdown(
        """
    <div class="hero">
        <h1>🌿 MediLeaf AI</h1>
        <h3>Explainable Deep Learning-Based Mango Leaf Disease Classification</h3>
        <p>Powered by Custom CNN, MobileNetV2, EfficientNetB0 &bull; FastAPI &bull; SHAP &bull; Grad-CAM</p>
        <p><b>Predict &nbsp; • &nbsp; Compare &nbsp; • &nbsp; Understand &nbsp; • &nbsp; Protect</b></p>
    </div>
    """,
        unsafe_allow_html=True,
    )


def plot_probabilities_bar(probabilities: Dict[str, float], title: str) -> plt.Figure:
    sorted_items = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=False)
    labels = [k for k, _ in sorted_items]
    values = [v * 100.0 for _, v in sorted_items]
    colors = ["#12834b" if i == len(labels) - 1 else "#8ecaa8" for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bars = ax.barh(labels, values, color=colors)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Probability (%)")
    ax.set_title(title, fontsize=11, fontweight="bold", color="#075b36")
    for bar, val in zip(bars, values):
        ax.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(labels: List[str], matrix: List[List[int]], model_name: str) -> plt.Figure:
    arr = np.asarray(matrix, dtype=int)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    im = ax.imshow(arr, cmap="Greens")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(f"{model_name} Confusion Matrix (n = {int(arr.sum())})", fontweight="bold", color="#075b36")
    thresh = arr.max() / 2.0 if arr.size else 0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "#143022",
                fontsize=8.5,
                fontweight="bold" if val > 0 else "normal",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


# --------------------------------------------------
# 4. SIDEBAR NAVIGATION & LIVE API STATUS
# --------------------------------------------------

with st.sidebar:
    st.markdown("<h1 style='text-align:center; margin-bottom:0;'>🌿</h1>", unsafe_allow_html=True)
    st.markdown("<h2 style='text-align:center; margin-top:0;'>MediLeaf AI</h2>", unsafe_allow_html=True)
    st.markdown(
        "<p style='text-align:center; font-size:13px;'>Smart Diagnosis.<br>Explainable AI. Healthier Harvest.</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    api_url = st.text_input(
        "FastAPI Backend URL",
        value=DEFAULT_API_URL,
        help="Address of the running MediLeaf AI FastAPI backend.",
    ).rstrip("/")

    health_data, health_err = api_get(api_url, "/health", timeout=4)
    if health_data and health_data.get("status") == "healthy":
        st.markdown(
            f"<span class='status-pill status-ok'>● API Online &bull; {health_data['loaded_model_count']}/{health_data['total_model_count']} Models</span>",
            unsafe_allow_html=True,
        )
    elif health_data:
        st.markdown(
            f"<span class='status-pill status-warn'>● API Degraded &bull; {health_data['loaded_model_count']}/{health_data['total_model_count']} Models</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<span class='status-pill status-err'>● API Offline</span>",
            unsafe_allow_html=True,
        )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home Dashboard",
            "Disease Detection",
            "Explainable AI",
            "Performance Dashboard",
            "About Project",
        ],
    )

    st.divider()
    st.markdown(
        "<p style='text-align:center; font-size:12px;'>🌱 Healthy Leaves,<br>Healthy Future</p>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# 5. HOME DASHBOARD
# --------------------------------------------------

if page == "Home Dashboard":
    show_hero()

    if health_err:
        st.warning(
            f"Backend connection notice: {health_err}\n\n"
            "Start the backend with: `uvicorn backend.main:app --host 127.0.0.1 --port 8000`"
        )

    st.markdown('<div class="section-title">System Overview</div>', unsafe_allow_html=True)
    st.write(
        "MediLeaf AI is a full-stack deep learning application for automated mango leaf disease "
        "classification. It pairs a **FastAPI** inference backend hosting three preserved Keras models "
        "with an interactive **Streamlit** frontend and **Grad-CAM / SHAP** explainability."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Deep Learning Models", "3")
    c2.metric("Disease Classes", "8")
    c3.metric("Leakage-Free Dataset", "3,979")
    c4.metric("Test Split Size", "597")

    st.markdown('<div class="section-title">Supported Models</div>', unsafe_allow_html=True)
    models_resp, models_err = api_get(api_url, "/models", timeout=5)
    if models_resp and models_resp.get("models"):
        mcols = st.columns(3)
        for col, m in zip(mcols, models_resp["models"]):
            ev = m.get("evaluation_metrics") or {}
            acc_txt = f"{ev['accuracy'] * 100:.2f}%" if "accuracy" in ev else "N/A"
            params_txt = f"{m['total_params']:,}" if m.get("total_params") else "N/A"
            with col:
                st.markdown(
                    f"""
                    <div class="info-card">
                        <h3>{m['name']}</h3>
                        <p><b>Architecture:</b> {m['architecture']}</p>
                        <p><b>Parameters:</b> {params_txt}</p>
                        <p><b>Test Accuracy:</b> {acc_txt}</p>
                        <p><b>Grad-CAM Layer:</b> <code>{m.get('gradcam_target_layer') or 'N/A'}</code></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    elif models_err:
        st.info("Connect the FastAPI backend to inspect live model metadata and loading status.")

    st.markdown('<div class="section-title">Disease Classification Classes</div>', unsafe_allow_html=True)
    cls_items = list(CLASS_DESCRIPTIONS.items())
    for row_start in range(0, len(cls_items), 4):
        cols = st.columns(4)
        for col, (cls_name, desc) in zip(cols, cls_items[row_start : row_start + 4]):
            with col:
                st.markdown(
                    f"""
                    <div class="info-card">
                        <h4>{cls_name}</h4>
                        <p>{desc}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# --------------------------------------------------
# 6. DISEASE DETECTION (Single + 3-Model Comparison)
# --------------------------------------------------

elif page == "Disease Detection":
    show_hero()
    st.markdown('<div class="section-title">🍃 Upload & Analyze Mango Leaf</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload a mango leaf image (JPG, JPEG, PNG, WEBP, BMP — max 10 MB)",
        type=ALLOWED_EXTENSIONS,
    )

    if uploaded_file is None:
        st.info(
            "Upload a mango leaf image above to run single-model classification or "
            "compare all three trained models side by side."
        )
    else:
        file_bytes = uploaded_file.getvalue()
        img_hash = hashlib.md5(file_bytes).hexdigest()
        pil_img, validation_err = validate_client_image(file_bytes, uploaded_file.name)

        if validation_err:
            st.error(validation_err)
        else:
            content_type = uploaded_file.type or "application/octet-stream"
            col_img, col_info = st.columns([1, 1])

            with col_img:
                st.image(pil_img, caption=f"Uploaded: {uploaded_file.name}", width="stretch")

            with col_info:
                st.markdown("### Image Metadata")
                st.write(f"**Filename:** `{uploaded_file.name}`")
                st.write(f"**Format:** {pil_img.format or 'Unknown'}")
                st.write(f"**Original Size:** {pil_img.width} × {pil_img.height} px")
                st.write(f"**Model Input:** 224 × 224 × 3 (RGB)")
                st.write(f"**File Size:** {len(file_bytes) / 1024:.1f} KB")
                st.markdown(
                    '<p class="small-note">Preprocessing is applied safely inside each saved Keras model '
                    '(raw float32 [0, 255] RGB is forwarded to the backend).</p>',
                    unsafe_allow_html=True,
                )

                selected_model = st.selectbox("Select Model (for Individual Prediction)", MODEL_OPTIONS)

            # Reset cached image results when a different image is uploaded
            if st.session_state.get("image_hash") != img_hash:
                st.session_state["image_hash"] = img_hash
                st.session_state["image_bytes"] = file_bytes
                st.session_state["image_name"] = uploaded_file.name
                st.session_state["image_mime"] = content_type
                for key in ("single_result", "all_result", "gradcam_result", "shap_result"):
                    st.session_state.pop(key, None)

            btn_col1, btn_col2 = st.columns(2)

            with btn_col1:
                if st.button(f"🔍 Predict with {selected_model}", width="stretch"):
                    with st.spinner(f"Running {selected_model} via FastAPI..."):
                        res, err = api_post_image(
                            api_url,
                            "/predict",
                            file_bytes,
                            uploaded_file.name,
                            content_type,
                            data={"model_name": selected_model},
                        )
                    if err:
                        st.error(err)
                    else:
                        st.session_state["single_result"] = res
                        st.success(f"{selected_model} prediction completed.")

            with btn_col2:
                if st.button("⚖️ Compare All 3 Models", width="stretch"):
                    with st.spinner("Running Custom CNN, MobileNetV2, and EfficientNetB0..."):
                        res, err = api_post_image(
                            api_url,
                            "/predict-all",
                            file_bytes,
                            uploaded_file.name,
                            content_type,
                        )
                    if err:
                        st.error(err)
                    else:
                        st.session_state["all_result"] = res
                        st.success("Three-model comparison completed.")

            # --- Display Single Prediction ---
            if "single_result" in st.session_state:
                sr = st.session_state["single_result"]
                st.markdown('<div class="section-title">Individual Prediction</div>', unsafe_allow_html=True)
                sc1, sc2 = st.columns([1, 1.3])
                with sc1:
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <h3>{sr['model_name']}</h3>
                            <h2>{sr['predicted_disease']}</h2>
                            <p><b>Confidence:</b> {sr['confidence_percent']:.2f}%</p>
                            <p><b>Class Index:</b> {sr['class_index']}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    prob_df = pd.DataFrame(
                        [
                            {"Class": k, "Probability (%)": round(v * 100.0, 2)}
                            for k, v in sorted(sr["probabilities"].items(), key=lambda kv: kv[1], reverse=True)
                        ]
                    )
                    st.dataframe(prob_df, width="stretch", hide_index=True)

                with sc2:
                    fig = plot_probabilities_bar(
                        sr["probabilities"],
                        f"Class Probabilities — {sr['model_name']}",
                    )
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

            # --- Display Three-Model Comparison ---
            if "all_result" in st.session_state:
                ar = st.session_state["all_result"]
                st.markdown('<div class="section-title">Three-Model Comparison</div>', unsafe_allow_html=True)

                mcols = st.columns(3)
                for col, pred in zip(mcols, ar["predictions"]):
                    with col:
                        st.markdown(
                            f"""
                            <div class="result-card">
                                <h3>{pred['model_name']}</h3>
                                <h2>{pred['predicted_disease']}</h2>
                                <p><b>Confidence:</b> {pred['confidence_percent']:.2f}%</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                status_label = ar["agreement_status"]
                if status_label == "Unanimous":
                    st.success(
                        f"Unanimous agreement (100.0%): All 3 models predicted **{ar['majority_prediction']}**."
                    )
                elif status_label == "Majority":
                    st.warning(
                        f"Majority agreement ({ar['agreement_percentage']:.2f}% — {ar['agreement_count']}/3): "
                        f"**{ar['majority_prediction']}**. Inspect XAI explanations to understand the disagreement."
                    )
                else:
                    st.error(
                        "Disagreement: All 3 models predicted different classes. "
                        "No majority prediction is forced — review each model and XAI visualization carefully."
                    )

                comp_df = pd.DataFrame(
                    [
                        {
                            "Model": p["model_name"],
                            "Predicted Disease": p["predicted_disease"],
                            "Confidence (%)": p["confidence_percent"],
                        }
                        for p in ar["predictions"]
                    ]
                )
                tbl_col, chart_col = st.columns([1, 1.2])
                with tbl_col:
                    st.dataframe(comp_df, width="stretch", hide_index=True)
                with chart_col:
                    fig, ax = plt.subplots(figsize=(6.2, 3.0))
                    bars = ax.bar(
                        comp_df["Model"],
                        comp_df["Confidence (%)"],
                        color=["#0f766e", "#12834b", "#065f46"],
                    )
                    ax.set_ylim(0, 112)
                    ax.set_ylabel("Confidence (%)")
                    ax.set_title("Model Confidence Comparison", fontweight="bold", color="#075b36")
                    for bar, val in zip(bars, comp_df["Confidence (%)"]):
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            val + 1.5,
                            f"{val:.2f}%",
                            ha="center",
                            fontsize=9,
                            fontweight="bold",
                        )
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    fig.tight_layout()
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

                st.info(
                    "Confidence represents the model's softmax probability for its predicted class. "
                    "High confidence does not guarantee correctness on out-of-distribution images."
                )


# --------------------------------------------------
# 7. EXPLAINABLE AI
# --------------------------------------------------

elif page == "Explainable AI":
    show_hero()
    st.markdown('<div class="section-title">✨ Explainable AI Insights</div>', unsafe_allow_html=True)

    tab_gcam, tab_shap, tab_gallery = st.tabs(
        ["🔥 Grad-CAM Visualization", "🔍 SHAP Explanation", "🖼️ Saved XAI Assets"]
    )

    has_image = "image_bytes" in st.session_state

    with tab_gcam:
        if not has_image:
            st.warning("Upload a mango leaf image on the **Disease Detection** page first.")
        else:
            col_sel, col_alpha = st.columns([1.2, 1])
            with col_sel:
                gcam_model = st.selectbox("Select Model for Grad-CAM", MODEL_OPTIONS, key="gcam_model")
            with col_alpha:
                alpha = st.slider("Overlay Opacity (alpha)", 0.15, 0.85, 0.45, 0.05)

            if st.button("🔥 Generate Grad-CAM", key="btn_gradcam"):
                with st.spinner(f"Generating Grad-CAM heatmap for {gcam_model}..."):
                    res, err = api_post_image(
                        api_url,
                        "/explain/gradcam",
                        st.session_state["image_bytes"],
                        st.session_state["image_name"],
                        st.session_state["image_mime"],
                        data={"model_name": gcam_model, "alpha": str(alpha)},
                        timeout=XAI_TIMEOUT,
                    )
                if err:
                    st.error(err)
                else:
                    st.session_state["gradcam_result"] = res
                    st.success("Grad-CAM generated successfully.")

            if "gradcam_result" in st.session_state:
                gr = st.session_state["gradcam_result"]
                st.markdown(
                    f"**Model:** {gr['model_name']} &nbsp;|&nbsp; **Predicted:** {gr['predicted_disease']} "
                    f"({gr['confidence_percent']:.2f}%) &nbsp;|&nbsp; **Conv Layer:** `{gr['target_layer']}`"
                )
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.image(decode_b64_image(gr["original_image_base64"]), caption="Original (224×224)", width="stretch")
                with c2:
                    st.image(decode_b64_image(gr["heatmap_image_base64"]), caption="Grad-CAM Heatmap", width="stretch")
                with c3:
                    st.image(decode_b64_image(gr["overlay_image_base64"]), caption="Overlay Visualization", width="stretch")
                st.info(gr["description"])

    with tab_shap:
        if not has_image:
            st.warning("Upload a mango leaf image on the **Disease Detection** page first.")
        else:
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                shap_model = st.selectbox("Select Model for SHAP", MODEL_OPTIONS, key="shap_model")
            with sc2:
                nsamples = st.slider("SHAP nsamples", 1, 15, 5, 1)
            with sc3:
                bg_samples = st.slider("Background samples", 1, 5, 2, 1)

            st.caption("SHAP GradientExplainer computes pixel-level attributions on CPU and may take 10–60 seconds.")

            if st.button("🔍 Generate SHAP Explanation", key="btn_shap"):
                with st.spinner(f"Computing SHAP attributions for {shap_model}..."):
                    res, err = api_post_image(
                        api_url,
                        "/explain/shap",
                        st.session_state["image_bytes"],
                        st.session_state["image_name"],
                        st.session_state["image_mime"],
                        data={
                            "model_name": shap_model,
                            "nsamples": str(nsamples),
                            "background_samples": str(bg_samples),
                        },
                        timeout=XAI_TIMEOUT,
                    )
                if err:
                    st.error(err)
                else:
                    st.session_state["shap_result"] = res
                    st.success("SHAP explanation generated successfully.")

            if "shap_result" in st.session_state:
                shr = st.session_state["shap_result"]
                st.markdown(
                    f"**Model:** {shr['model_name']} &nbsp;|&nbsp; **Predicted:** {shr['predicted_disease']} "
                    f"({shr['confidence_percent']:.2f}%) &nbsp;|&nbsp; **nsamples:** `{shr['nsamples']}` "
                    f"&nbsp;|&nbsp; **background:** `{shr['background_samples']}`"
                )
                st.image(decode_b64_image(shr["shap_plot_base64"]), caption="SHAP Attribution Plot", width="stretch")
                stats = shr["stats"]
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Min Attribution", f"{stats['min_attribution']:.5f}")
                mc2.metric("Max Attribution", f"{stats['max_attribution']:.5f}")
                mc3.metric("Positive Pixels", f"{stats['positive_pixel_fraction'] * 100:.1f}%")
                mc4.metric("Negative Pixels", f"{stats['negative_pixel_fraction'] * 100:.1f}%")
                st.info(shr["description"])

    with tab_gallery:
        st.markdown("### Pre-Generated Retrained XAI Assets")
        metrics_data, metrics_err = api_get(api_url, "/metrics", timeout=10)
        if metrics_err:
            st.error(metrics_err)
        else:
            assets = metrics_data.get("available_xai_assets", {})
            gcam_files = assets.get("gradcam", [])
            shap_files = assets.get("shap", [])
            if gcam_files:
                st.markdown("#### Saved Grad-CAM Comparisons")
                for fname in gcam_files:
                    st.image(f"{api_url}/assets/gradcam/{fname}", caption=fname, width="stretch")
            if shap_files:
                st.markdown("#### Saved SHAP Visualizations")
                cols = st.columns(2)
                for idx, fname in enumerate(shap_files):
                    with cols[idx % 2]:
                        st.image(f"{api_url}/assets/shap/{fname}", caption=fname, width="stretch")
            if not gcam_files and not shap_files:
                st.info("No saved XAI asset images found.")


# --------------------------------------------------
# 8. PERFORMANCE DASHBOARD
# --------------------------------------------------

elif page == "Performance Dashboard":
    show_hero()
    st.markdown('<div class="section-title">📊 Model Performance Dashboard</div>', unsafe_allow_html=True)

    data, err = api_get(api_url, "/metrics", timeout=10)
    if err:
        st.error(err)
    else:
        summary = data.get("summary_metrics", [])
        if summary:
            st.markdown(
                f"Authoritative evaluation metrics on the **{data['test_dataset_size']}-image** "
                f"leakage-free test split ({data['total_leakage_free_images']:,} total unique images)."
            )
            df_sum = pd.DataFrame(summary)
            st.dataframe(
                df_sum.style.format(
                    {
                        "Accuracy": "{:.6f}",
                        "Macro Precision": "{:.6f}",
                        "Macro Recall": "{:.6f}",
                        "Macro F1": "{:.6f}",
                        "Weighted F1": "{:.6f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

            # Grouped comparison chart
            metric_cols = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"]
            fig, ax = plt.subplots(figsize=(9.5, 4.2))
            x = np.arange(len(metric_cols))
            width = 0.25
            palette = ["#0e7490", "#16a05d", "#064e3b"]
            for idx, row in enumerate(summary):
                vals = [row[m] * 100.0 for m in metric_cols]
                ax.bar(x + (idx - 1) * width, vals, width, label=row["Model"], color=palette[idx % len(palette)])
            ax.set_xticks(x)
            ax.set_xticklabels(metric_cols, fontsize=9)
            ax.set_ylim(99.0, 100.0)
            ax.set_ylabel("Score (%)")
            ax.set_title("Test Evaluation Metric Comparison (Zoomed 99%–100%)", fontweight="bold", color="#075b36")
            ax.legend(loc="lower right")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        # Confusion matrices rendered directly from authoritative CSVs
        cms = data.get("confusion_matrices", {})
        if cms:
            st.markdown('<div class="section-title">Confusion Matrices (597 Test Images)</div>', unsafe_allow_html=True)
            cm_model = st.selectbox("Select Model Confusion Matrix", list(cms.keys()))
            cm_info = cms[cm_model]
            c_left, c_right = st.columns([1.2, 1])
            with c_left:
                fig_cm = plot_confusion_matrix(cm_info["labels"], cm_info["matrix"], cm_model)
                st.pyplot(fig_cm, width="stretch")
                plt.close(fig_cm)
            with c_right:
                reports = data.get("classification_reports", {})
                if cm_model in reports:
                    st.markdown(f"#### Classification Report — {cm_model}")
                    st.dataframe(pd.DataFrame(reports[cm_model]), width="stretch", hide_index=True)

        # Existing saved evaluation PNG graphs
        plots = data.get("available_plots", [])
        if plots:
            st.markdown('<div class="section-title">Saved Evaluation Graphs</div>', unsafe_allow_html=True)
            cols = st.columns(2)
            for idx, fname in enumerate(plots):
                with cols[idx % 2]:
                    st.image(f"{api_url}/assets/plots/{fname}", caption=fname, width="stretch")

        # Available training histories
        histories = data.get("training_histories", {})
        if histories:
            st.markdown('<div class="section-title">Training Curves (Available Logs)</div>', unsafe_allow_html=True)
            hist_name = st.selectbox("Select Training Log", list(histories.keys()))
            df_hist = pd.DataFrame(histories[hist_name])
            tc1, tc2 = st.columns(2)
            with tc1:
                fig, ax = plt.subplots(figsize=(6, 3.6))
                ax.plot(df_hist["epoch"], df_hist["accuracy"], label="Train Acc", color="#12834b")
                ax.plot(df_hist["epoch"], df_hist["val_accuracy"], label="Val Acc", color="#0e7490")
                ax.set_xlabel("Epoch")
                ax.set_ylabel("Accuracy")
                ax.set_title(f"{hist_name} — Accuracy", fontweight="bold", color="#075b36")
                ax.legend()
                ax.grid(alpha=0.3)
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)
            with tc2:
                fig, ax = plt.subplots(figsize=(6, 3.6))
                ax.plot(df_hist["epoch"], df_hist["loss"], label="Train Loss", color="#d97706")
                ax.plot(df_hist["epoch"], df_hist["val_loss"], label="Val Loss", color="#b91c1c")
                ax.set_xlabel("Epoch")
                ax.set_ylabel("Loss")
                ax.set_title(f"{hist_name} — Loss", fontweight="bold", color="#075b36")
                ax.legend()
                ax.grid(alpha=0.3)
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        for note in data.get("notes", []):
            st.caption(f"ℹ️ {note}")


# --------------------------------------------------
# 9. ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":
    show_hero()
    st.markdown('<div class="section-title">About MediLeaf AI</div>', unsafe_allow_html=True)
    st.write(
        "MediLeaf AI combines deep learning and Explainable Artificial Intelligence to classify "
        "mango leaf images across eight disease and health categories, providing transparent "
        "visual and feature-contribution explanations."
    )
    st.markdown("### Architecture")
    st.write(
        "- **Backend:** FastAPI serving the three preserved Keras models (`compile=False`) with Pydantic schemas.\n"
        "- **Frontend:** Streamlit communicating with FastAPI exclusively over HTTP.\n"
        "- **Explainable AI:** Grad-CAM (cached sub-model gradients) and SHAP (`GradientExplainer`)."
    )
    st.markdown("### Dataset")
    st.write(
        "MangoLeafBD dataset deduplicated to **3,979 unique images** across 8 classes "
        "(Train: 2,785 | Validation: 597 | Test: 597, zero path or hash overlap)."
    )
    st.markdown("### Preserved Models")
    st.write(
        "- `custom_cnn_retrained_best.keras` — Custom 4-block CNN (458,184 params)\n"
        "- `mobilenetv2_retrained_final.keras` — Fine-tuned MobileNetV2 (2,587,976 params)\n"
        "- `efficientnetb0_retrained_final.keras` — Fine-tuned EfficientNetB0 (4,059,819 params)"
    )
    st.markdown("### Technologies Used")
    st.write(
        "Python • TensorFlow • Keras • FastAPI • Uvicorn • Pydantic • Streamlit • "
        "SHAP • Grad-CAM • NumPy • Pandas • Matplotlib • Pillow • Pytest"
    )


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.markdown(
    """
<div class="footer">
    🌿 <b>MediLeaf AI</b>
    &nbsp; | &nbsp; Powered by Deep Learning &amp; FastAPI
    &nbsp; • &nbsp; Explained by Grad-CAM &amp; SHAP
    <br><br>
    <i>Smarter Agriculture. A Greener Tomorrow.</i>
</div>
""",
    unsafe_allow_html=True,
)
