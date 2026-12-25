"""Configuration settings for the MediLeaf AI backend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

API_NAME = "MediLeaf AI API"
API_VERSION = "1.0.0"
API_DESCRIPTION = (
    "Explainable Deep Learning-Based Mango Leaf Disease Classification API "
    "serving Custom CNN, MobileNetV2, and EfficientNetB0 with Grad-CAM and SHAP."
)

# Resolve project root dynamically (never hardcode Colab paths)
BASE_DIR = Path(os.getenv("MEDILEAF_BASE_DIR", Path(__file__).resolve().parent.parent))
MODELS_DIR = Path(os.getenv("MEDILEAF_MODELS_DIR", BASE_DIR / "models"))
SHAP_DIR = Path(os.getenv("MEDILEAF_SHAP_DIR", BASE_DIR / "shap"))
GRADCAM_DIR = Path(os.getenv("MEDILEAF_GRADCAM_DIR", BASE_DIR / "gradcam"))
RESULTS_DIR = Path(os.getenv("MEDILEAF_RESULTS_DIR", BASE_DIR / "results"))
PLOTS_DIR = Path(os.getenv("MEDILEAF_PLOTS_DIR", BASE_DIR / "plots"))

# Authoritative input dimensions and exact class ordering (indices 0..7)
IMAGE_SIZE = (224, 224)
INPUT_CHANNELS = 3

CLASS_NAMES: List[str] = [
    "Anthracnose",
    "Bacterial Canker",
    "Cutting Weevil",
    "Die Back",
    "Gall Midge",
    "Healthy",
    "Powdery Mildew",
    "Sooty Mould",
]

# Exact preserved model filenames and verified Grad-CAM target layers
MODEL_SPECS: Dict[str, Dict[str, Optional[str]]] = {
    "Custom CNN": {
        "filename": "custom_cnn_retrained_best.keras",
        "architecture": "4-block Custom Convolutional Neural Network",
        "internal_preprocessing": "Built-in Rescaling(1/255) layer; expects raw RGB float32 [0, 255].",
        "gradcam_base_layer": None,
        "gradcam_target_layer": "conv2d_3",
    },
    "MobileNetV2": {
        "filename": "mobilenetv2_retrained_final.keras",
        "architecture": "MobileNetV2 transfer learning (fine-tuned)",
        "internal_preprocessing": "Built-in TrueDivide(127.5) -> Subtract(1.0) layers; expects raw RGB float32 [0, 255].",
        "gradcam_base_layer": "mobilenetv2_1.00_224",
        "gradcam_target_layer": "Conv_1",
    },
    "EfficientNetB0": {
        "filename": "efficientnetb0_retrained_final.keras",
        "architecture": "EfficientNetB0 transfer learning (fine-tuned)",
        "internal_preprocessing": "Built-in Rescaling(1/255) -> Normalization -> Rescaling layers; expects raw RGB float32 [0, 255].",
        "gradcam_base_layer": "efficientnetb0",
        "gradcam_target_layer": "top_conv",
    },
}

MODEL_ALIASES: Dict[str, str] = {
    "custom cnn": "Custom CNN",
    "custom_cnn": "Custom CNN",
    "customcnn": "Custom CNN",
    "mobilenetv2": "MobileNetV2",
    "mobilenet v2": "MobileNetV2",
    "mobilenet_v2": "MobileNetV2",
    "efficientnetb0": "EfficientNetB0",
    "efficientnet b0": "EfficientNetB0",
    "efficientnet_b0": "EfficientNetB0",
}

SHAP_BACKGROUND_FILENAME = "shap_background_images.npy"

# Authoritative test evaluation dataset metadata
TEST_DATASET_SIZE = 597
TOTAL_LEAKAGE_FREE_IMAGES = 3979

# Upload validation defaults
MAX_IMAGE_SIZE_MB = float(os.getenv("MAX_IMAGE_SIZE_MB", "10"))
MAX_IMAGE_SIZE_BYTES = int(MAX_IMAGE_SIZE_MB * 1024 * 1024)
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "application/octet-stream",  # Some HTTP clients omit specific image MIME type
}

# SHAP runtime safety bounds
DEFAULT_SHAP_BACKGROUND_SAMPLES = int(os.getenv("DEFAULT_SHAP_BACKGROUND_SAMPLES", "2"))
MAX_SHAP_BACKGROUND_SAMPLES = int(os.getenv("MAX_SHAP_BACKGROUND_SAMPLES", "5"))
DEFAULT_SHAP_NSAMPLES = int(os.getenv("DEFAULT_SHAP_NSAMPLES", "5"))
MAX_SHAP_NSAMPLES = int(os.getenv("MAX_SHAP_NSAMPLES", "20"))

# CORS configuration
_cors_raw = os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501")
CORS_ORIGINS: List[str] = [o.strip() for o in _cors_raw.split(",") if o.strip()]


def resolve_model_name(name: str) -> Optional[str]:
    """Normalize a user-supplied model name to its canonical display name."""
    if not name:
        return None
    stripped = name.strip()
    if stripped in MODEL_SPECS:
        return stripped
    return MODEL_ALIASES.get(stripped.lower())
