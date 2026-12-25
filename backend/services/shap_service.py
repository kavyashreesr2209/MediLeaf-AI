"""SHAP explainability service reusing the project's GradientExplainer workflow."""

from __future__ import annotations

import base64
import io
import logging
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from backend.config import (
    CLASS_NAMES,
    DEFAULT_SHAP_BACKGROUND_SAMPLES,
    DEFAULT_SHAP_NSAMPLES,
    MAX_SHAP_BACKGROUND_SAMPLES,
    MAX_SHAP_NSAMPLES,
)
from backend.services.model_service import ModelService
from backend.services.prediction_service import PreprocessedImage

logger = logging.getLogger("medileaf.shap_service")


def select_shap_class(shap_values: Any, class_index: int) -> np.ndarray:
    """Normalize SHAP output across SHAP/TF versions to shape (N, H, W, C).

    Preserves the exact logic from the existing MediLeaf AI app.py.
    """
    if isinstance(shap_values, list):
        selected = (
            shap_values[class_index]
            if len(shap_values) > class_index
            else shap_values[0]
        )
    else:
        selected = shap_values

    selected = np.asarray(selected)

    # Handle multi-output array format: (N, H, W, C, classes) or (classes, N, H, W, C)
    if selected.ndim == 5:
        if selected.shape[-1] == len(CLASS_NAMES):
            selected = selected[..., class_index]
        elif selected.shape[0] == len(CLASS_NAMES):
            selected = selected[class_index]

    if selected.ndim == 5 and selected.shape[-1] == 1:
        selected = selected[..., 0]

    if selected.ndim != 4:
        raise ValueError(f"Unexpected SHAP output shape: {selected.shape}")

    return selected


class SHAPService:
    """Generates bounded, thread-safe SHAP explanations using GradientExplainer."""

    def generate(
        self,
        model_service: ModelService,
        model_name: str,
        prep: PreprocessedImage,
        class_index: Optional[int] = None,
        nsamples: int = DEFAULT_SHAP_NSAMPLES,
        background_samples: int = DEFAULT_SHAP_BACKGROUND_SAMPLES,
    ) -> Dict[str, Any]:
        import shap

        if not (1 <= nsamples <= MAX_SHAP_NSAMPLES):
            raise ValueError(
                f"nsamples must be between 1 and {MAX_SHAP_NSAMPLES}."
            )
        if not (1 <= background_samples <= MAX_SHAP_BACKGROUND_SAMPLES):
            raise ValueError(
                f"background_samples must be between 1 and {MAX_SHAP_BACKGROUND_SAMPLES}."
            )

        background_all = model_service.get_shap_background()
        if background_all is None or len(background_all) == 0:
            raise RuntimeError(
                "SHAP background array (shap_background_images.npy) is unavailable."
            )

        bg_count = min(int(background_samples), len(background_all))
        background = background_all[:bg_count]
        model = model_service.get_model(model_name)

        with model_service.predict_lock:
            probs = np.asarray(
                model.predict(prep.image_batch, verbose=0)[0], dtype="float64"
            )
            pred_index = int(np.argmax(probs))
            explained_index = pred_index if class_index is None else int(class_index)
            if not (0 <= explained_index < len(CLASS_NAMES)):
                raise ValueError(
                    f"class_index must be between 0 and {len(CLASS_NAMES) - 1}."
                )

            explainer = shap.GradientExplainer(model, background)
            raw_shap_values = explainer.shap_values(
                prep.image_batch,
                nsamples=int(nsamples),
            )
            selected_values = select_shap_class(raw_shap_values, explained_index)

            # Summary attribution metrics
            vals_f = np.asarray(selected_values, dtype="float64")
            min_attr = float(np.min(vals_f))
            max_attr = float(np.max(vals_f))
            mean_abs = float(np.mean(np.abs(vals_f)))
            total_elements = max(int(vals_f.size), 1)
            pos_frac = float(np.sum(vals_f > 0) / total_elements)
            neg_frac = float(np.sum(vals_f < 0) / total_elements)

            # Normalize ONLY the display copy to [0, 1] to prevent matplotlib clipping warnings.
            # Model inference and SHAP gradients above still used raw [0, 255] float32.
            display_image = np.clip(prep.image_batch / 255.0, 0.0, 1.0)

            plt.close("all")
            shap.image_plot(
                [selected_values],
                display_image,
                show=False,
            )
            fig = plt.gcf()
            buf = io.BytesIO()
            fig.savefig(buf, format="PNG", bbox_inches="tight", dpi=130)
            plt.close("all")

        plot_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        pred_class = CLASS_NAMES[pred_index]
        explained_class = CLASS_NAMES[explained_index]
        confidence = float(probs[pred_index])

        return {
            "model_name": model_name,
            "predicted_disease": pred_class,
            "explained_class": explained_class,
            "explained_class_index": explained_index,
            "confidence": round(confidence, 6),
            "confidence_percent": round(confidence * 100.0, 2),
            "nsamples": int(nsamples),
            "background_samples": bg_count,
            "stats": {
                "min_attribution": round(min_attr, 8),
                "max_attribution": round(max_attr, 8),
                "mean_abs_attribution": round(mean_abs, 8),
                "positive_pixel_fraction": round(pos_frac, 4),
                "negative_pixel_fraction": round(neg_frac, 4),
            },
            "shap_plot_base64": plot_b64,
            "description": (
                f"SHAP GradientExplainer attribution for {model_name} predicting '{explained_class}' "
                f"(background={bg_count}, nsamples={nsamples}). Red pixels indicate positive "
                "contribution supporting the class score; blue pixels indicate negative contribution."
            ),
        }
