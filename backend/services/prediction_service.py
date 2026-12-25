"""Image validation, exact preprocessing, and prediction service for MediLeaf AI."""

from __future__ import annotations

import io
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import HTTPException, UploadFile, status
from PIL import Image, UnidentifiedImageError

from backend.config import (
    ALLOWED_CONTENT_TYPES,
    ALLOWED_IMAGE_EXTENSIONS,
    CLASS_NAMES,
    IMAGE_SIZE,
    MAX_IMAGE_SIZE_BYTES,
    MAX_IMAGE_SIZE_MB,
    MODEL_SPECS,
)
from backend.services.model_service import ModelService


class PreprocessedImage:
    """Container holding decoded metadata and exact model input batch."""

    def __init__(
        self,
        pil_image: Image.Image,
        image_batch: np.ndarray,
        original_width: int,
        original_height: int,
        original_format: Optional[str],
    ) -> None:
        self.pil_image = pil_image
        self.image_batch = image_batch  # float32 [0, 255], shape (1, 224, 224, 3)
        self.original_width = original_width
        self.original_height = original_height
        self.original_format = original_format


async def validate_and_preprocess_upload(file: UploadFile) -> PreprocessedImage:
    """Validate uploaded file type, size, and decodability; return raw [0, 255] float32 batch.

    IMPORTANT: All three preserved Keras models contain their own distinct preprocessing
    layers inside the saved model graph:
      - Custom CNN: Rescaling(1/255)
      - MobileNetV2: TrueDivide(127.5) -> Subtract(1.0)
      - EfficientNetB0: Rescaling(1/255) -> Normalization -> Rescaling(per-channel)
    Therefore external preprocessing MUST pass raw RGB float32 values in [0, 255]
    to avoid double-preprocessing.
    """
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower().split(";")[0].strip()

    if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported image extension '{ext}'. "
                f"Allowed formats: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}."
            ),
        )

    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported content type '{content_type}'. "
                "Please upload a JPEG, PNG, WEBP, or BMP image."
            ),
        )

    # Read up to limit + 1 bytes to reject oversized uploads safely
    raw_bytes = await file.read(MAX_IMAGE_SIZE_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(raw_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds maximum allowed size of {MAX_IMAGE_SIZE_MB:.1f} MB.",
        )

    return decode_and_preprocess_bytes(raw_bytes)


def decode_and_preprocess_bytes(raw_bytes: bytes) -> PreprocessedImage:
    """Decode raw bytes via Pillow and preprocess into (1, 224, 224, 3) float32 [0, 255]."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            original_format = img.format
            original_width, original_height = img.size
            rgb = img.convert("RGB")
            resized = rgb.resize(IMAGE_SIZE)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid or corrupted image file: {exc}",
        ) from exc

    image_array = np.array(resized, dtype="float32")
    image_batch = np.expand_dims(image_array, axis=0)
    return PreprocessedImage(
        pil_image=resized,
        image_batch=image_batch,
        original_width=original_width,
        original_height=original_height,
        original_format=original_format,
    )


def _format_probabilities(probs: np.ndarray) -> Tuple[int, str, float, Dict[str, float]]:
    if probs.shape[-1] != len(CLASS_NAMES):
        raise ValueError(
            f"Unexpected output classes {probs.shape[-1]}; expected {len(CLASS_NAMES)}."
        )
    idx = int(np.argmax(probs))
    predicted_class = CLASS_NAMES[idx]
    confidence = float(probs[idx])
    prob_map = {
        class_name: round(float(probs[i]), 6)
        for i, class_name in enumerate(CLASS_NAMES)
    }
    return idx, predicted_class, confidence, prob_map


def predict_single(
    model_service: ModelService,
    model_name: str,
    prep: PreprocessedImage,
) -> Dict[str, Any]:
    """Run inference with one selected model."""
    model = model_service.get_model(model_name)
    with model_service.predict_lock:
        probs = np.asarray(model.predict(prep.image_batch, verbose=0)[0], dtype="float64")

    idx, predicted_class, confidence, prob_map = _format_probabilities(probs)
    return {
        "model_name": model_name,
        "predicted_disease": predicted_class,
        "class_index": idx,
        "confidence": round(confidence, 6),
        "confidence_percent": round(confidence * 100.0, 2),
        "probabilities": prob_map,
        "image_width": prep.original_width,
        "image_height": prep.original_height,
        "original_format": prep.original_format,
    }


def predict_all_models(
    model_service: ModelService,
    prep: PreprocessedImage,
) -> Dict[str, Any]:
    """Run all three models on the same preprocessed image and compute honest agreement."""
    predictions: List[Dict[str, Any]] = []
    for model_name in MODEL_SPECS:
        model = model_service.get_model(model_name)
        with model_service.predict_lock:
            probs = np.asarray(
                model.predict(prep.image_batch, verbose=0)[0], dtype="float64"
            )
        idx, predicted_class, confidence, prob_map = _format_probabilities(probs)
        predictions.append(
            {
                "model_name": model_name,
                "predicted_disease": predicted_class,
                "class_index": idx,
                "confidence": round(confidence, 6),
                "confidence_percent": round(confidence * 100.0, 2),
                "probabilities": prob_map,
            }
        )

    labels = [p["predicted_disease"] for p in predictions]
    total = len(labels)
    counts = Counter(labels)
    top_label, top_count = counts.most_common(1)[0]

    # Do NOT force agreement or majority when all models disagree
    if top_count == total:
        models_agree = True
        agreement_status = "Unanimous"
        majority_prediction: Optional[str] = top_label
        agreement_percentage = 100.0
    elif top_count > 1:
        models_agree = False
        agreement_status = "Majority"
        majority_prediction = top_label
        agreement_percentage = round((top_count / total) * 100.0, 2)
    else:
        models_agree = False
        agreement_status = "Disagreement"
        majority_prediction = None
        agreement_percentage = round((1 / total) * 100.0, 2)

    return {
        "predictions": predictions,
        "models_agree": models_agree,
        "agreement_status": agreement_status,
        "majority_prediction": majority_prediction,
        "agreement_count": top_count,
        "agreement_percentage": agreement_percentage,
        "image_width": prep.original_width,
        "image_height": prep.original_height,
        "original_format": prep.original_format,
    }
