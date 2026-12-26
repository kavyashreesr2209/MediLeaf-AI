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
    padding: 18px 20px;
    min-height: 148px;
    margin-bottom: 12px;
}

.result-card h3 {
    color: #0b6e41;
    font-size: 16px;
    font-weight: 700;
    margin-top: 0;
    margin-bottom: 6px;
    padding-top: 0;
}

.result-card h2 {
    color: #063b27;
    font-size: 22px;
    font-weight: 800;
    line-height: 1.25;
    margin-top: 0;
    margin-bottom: 8px;
    padding-top: 0;
    overflow-wrap: normal;
}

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


# --------------------------------------------------
# 4. SIDEBAR NAVIGATION
# --------------------------------------------------

api_url = DEFAULT_API_URL

with st.sidebar:
    st.markdown("<h1 style='text-align:center; margin-bottom:0;'>🌿</h1>", unsafe_allow_html=True)
    st.markdown("<h2 style='text-align:center; margin-top:0;'>MediLeaf AI</h2>", unsafe_allow_html=True)
    st.markdown(
        "<p style='text-align:center; font-size:13px;'>Smart Diagnosis.<br>Explainable AI. Healthier Harvest.</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home Dashboard",
            "Disease Detection",
            "Explainable AI",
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
# 6. DISEASE DETECTION (Three-Model Comparison)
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
            "Upload a mango leaf image above to compare all three trained models side by side."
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

            # Reset cached image results when a different image is uploaded
            if st.session_state.get("image_hash") != img_hash:
                st.session_state["image_hash"] = img_hash
                st.session_state["image_bytes"] = file_bytes
                st.session_state["image_name"] = uploaded_file.name
                st.session_state["image_mime"] = content_type
                for key in ("all_result", "gradcam_result", "shap_result"):
                    st.session_state.pop(key, None)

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

                model_labels = [p["model_name"] for p in ar["predictions"]]
                conf_values = [p["confidence_percent"] for p in ar["predictions"]]

                fig, ax = plt.subplots(figsize=(7.5, 3.0))
                bars = ax.bar(
                    model_labels,
                    conf_values,
                    color=["#0f766e", "#12834b", "#065f46"],
                    width=0.5,
                )
                ax.set_ylim(0, 112)
                ax.set_ylabel("Confidence (%)")
                ax.set_title("Model Confidence Comparison", fontweight="bold", color="#075b36")
                for bar, val in zip(bars, conf_values):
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


# --------------------------------------------------
# 7. EXPLAINABLE AI
# --------------------------------------------------

elif page == "Explainable AI":
    show_hero()
    st.markdown('<div class="section-title">✨ Explainable AI Insights</div>', unsafe_allow_html=True)

    tab_gcam, tab_shap = st.tabs(
        ["🔥 Grad-CAM Visualization", "🔍 SHAP Explanation"]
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
                c1, c2 = st.columns(2)
                with c1:
                    st.image(decode_b64_image(gr["original_image_base64"]), caption="Original (224×224)", width="stretch")
                with c2:
                    st.image(decode_b64_image(gr["overlay_image_base64"]), caption="Grad-CAM Overlay", width="stretch")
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

# --------------------------------------------------
# 8. ABOUT PROJECT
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
