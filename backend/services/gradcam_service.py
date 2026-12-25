"""Grad-CAM visual explanation service reusing exact verified target layers."""

from __future__ import annotations

import base64
import io
import logging
from typing import Any, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image

from backend.config import CLASS_NAMES, MODEL_SPECS
from backend.services.model_service import ModelService
from backend.services.prediction_service import PreprocessedImage

logger = logging.getLogger("medileaf.gradcam_service")


def _pil_to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class GradCAMService:
    """Computes Grad-CAM heatmaps while caching sub-models to prevent retracing."""

    def __init__(self) -> None:
        self._submodel_cache: Dict[str, Any] = {}

    def _get_submodel(self, model_name: str, model: Any, base_name: str, target_layer: str) -> Any:
        import tensorflow as tf

        cache_key = f"{id(model)}:{base_name}:{target_layer}"
        if cache_key not in self._submodel_cache:
            base = model.get_layer(base_name)
            self._submodel_cache[cache_key] = tf.keras.Model(
                inputs=base.input,
                outputs=[base.get_layer(target_layer).output, base.output],
            )
            logger.info("Cached Grad-CAM submodel for %s (%s -> %s)", model_name, base_name, target_layer)
        return self._submodel_cache[cache_key]

    def _compute_heatmap(
        self,
        model: Any,
        model_name: str,
        image_batch: np.ndarray,
        class_index: int,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        import tensorflow as tf

        spec = MODEL_SPECS.get(model_name)
        if not spec or not spec.get("gradcam_target_layer"):
            raise ValueError(f"Grad-CAM is not configured for model '{model_name}'.")

        base_name = spec.get("gradcam_base_layer")
        target_layer = str(spec["gradcam_target_layer"])

        if base_name is None:
            # Flat Functional model (Custom CNN -> conv2d_3)
            with tf.GradientTape() as tape:
                x = tf.convert_to_tensor(image_batch, dtype=tf.float32)
                conv_outputs = None
                for layer in model.layers:
                    if isinstance(layer, tf.keras.layers.InputLayer):
                        continue
                    x = layer(x, training=False)
                    if layer.name == target_layer:
                        conv_outputs = x
                if conv_outputs is None:
                    raise ValueError(
                        f"Target convolutional layer '{target_layer}' not found in '{model_name}'."
                    )
                predictions = x
                score = predictions[:, class_index]
        else:
            # Nested backbone model (MobileNetV2 -> Conv_1, EfficientNetB0 -> top_conv)
            base_index = next(
                (i for i, layer in enumerate(model.layers) if layer.name == base_name),
                None,
            )
            if base_index is None:
                raise ValueError(
                    f"Backbone layer '{base_name}' not found in '{model_name}'."
                )
            grad_model = self._get_submodel(model_name, model, base_name, target_layer)

            with tf.GradientTape() as tape:
                x = tf.convert_to_tensor(image_batch, dtype=tf.float32)
                for layer in model.layers[:base_index]:
                    if isinstance(layer, tf.keras.layers.InputLayer):
                        continue
                    x = layer(x, training=False)
                conv_outputs, x = grad_model(x, training=False)
                for layer in model.layers[base_index + 1 :]:
                    x = layer(x, training=False)
                predictions = x
                score = predictions[:, class_index]

        gradients = tape.gradient(score, conv_outputs)
        if gradients is None:
            raise ValueError(f"Gradients could not be computed for '{model_name}'.")

        weights = tf.reduce_mean(gradients, axis=(1, 2))
        cam = tf.reduce_sum(
            conv_outputs * weights[:, tf.newaxis, tf.newaxis, :],
            axis=-1,
        )
        cam = tf.nn.relu(cam)[0].numpy()
        cam = cam - float(np.min(cam))
        max_val = float(np.max(cam))
        if max_val > 0.0:
            cam = cam / max_val

        return cam, predictions[0].numpy(), target_layer

    def generate(
        self,
        model_service: ModelService,
        model_name: str,
        prep: PreprocessedImage,
        class_index: Optional[int] = None,
        alpha: float = 0.45,
    ) -> Dict[str, Any]:
        """Generate original, heatmap, and overlay PNGs encoded as base64."""
        if not (0.05 <= alpha <= 0.95):
            raise ValueError("alpha must be between 0.05 and 0.95.")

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

            heatmap, _, target_layer = self._compute_heatmap(
                model=model,
                model_name=model_name,
                image_batch=prep.image_batch,
                class_index=explained_index,
            )

        # Resize heatmap cleanly to 224x224 and colorize with jet (matching original app.py)
        original_rgb = prep.pil_image.convert("RGB")
        h_size = original_rgb.size  # (W, H)
        heatmap_uint8 = np.uint8(np.clip(heatmap * 255.0, 0, 255))
        heatmap_resized = Image.fromarray(heatmap_uint8, mode="L").resize(
            h_size, resample=Image.BILINEAR
        )
        heatmap_norm = np.asarray(heatmap_resized, dtype="float32") / 255.0

        colormap = matplotlib.colormaps["jet"]
        heatmap_rgba = colormap(heatmap_norm)
        heatmap_rgb = np.uint8(np.clip(heatmap_rgba[:, :, :3] * 255.0, 0, 255))
        heatmap_img = Image.fromarray(heatmap_rgb, mode="RGB")

        orig_arr = np.asarray(original_rgb, dtype="float32")
        heat_arr = np.asarray(heatmap_rgb, dtype="float32")
        overlay_arr = (1.0 - alpha) * orig_arr + alpha * heat_arr
        overlay_img = Image.fromarray(
            np.uint8(np.clip(overlay_arr, 0, 255)), mode="RGB"
        )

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
            "target_layer": target_layer,
            "alpha": float(alpha),
            "original_image_base64": _pil_to_base64_png(original_rgb),
            "heatmap_image_base64": _pil_to_base64_png(heatmap_img),
            "overlay_image_base64": _pil_to_base64_png(overlay_img),
            "description": (
                f"Grad-CAM computed from convolutional layer '{target_layer}' of {model_name} "
                f"for class '{explained_class}'. Warm (red/yellow) regions indicate stronger "
                "activation influencing the class score; cool (blue) regions indicate weaker activation."
            ),
        }
