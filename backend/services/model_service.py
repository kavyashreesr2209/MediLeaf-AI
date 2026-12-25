"""Reusable model registry and lifecycle service for MediLeaf AI."""

from __future__ import annotations

import csv
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from backend.config import (
    CLASS_NAMES,
    GRADCAM_DIR,
    IMAGE_SIZE,
    INPUT_CHANNELS,
    MODEL_SPECS,
    MODELS_DIR,
    PLOTS_DIR,
    RESULTS_DIR,
    SHAP_BACKGROUND_FILENAME,
    SHAP_DIR,
    TEST_DATASET_SIZE,
    TOTAL_LEAKAGE_FREE_IMAGES,
)

logger = logging.getLogger("medileaf.model_service")


class ModelNotAvailableError(RuntimeError):
    """Raised when a requested model is not loaded or unavailable."""


class ModelService:
    """Loads and manages the three preserved Keras models and static artifacts."""

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        shap_dir: Path = SHAP_DIR,
        results_dir: Path = RESULTS_DIR,
        plots_dir: Path = PLOTS_DIR,
        gradcam_dir: Path = GRADCAM_DIR,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.shap_dir = Path(shap_dir)
        self.results_dir = Path(results_dir)
        self.plots_dir = Path(plots_dir)
        self.gradcam_dir = Path(gradcam_dir)

        self._models: Dict[str, Any] = {}
        self._load_errors: Dict[str, str] = {}
        self._model_stats: Dict[str, Dict[str, int]] = {}
        self._shap_background: Optional[np.ndarray] = None
        self._eval_metrics_cache: Optional[Dict[str, Dict[str, float]]] = None
        self._predict_lock = threading.Lock()
        self.is_initialized = False

    def load_all(self) -> None:
        """Load all three Keras models once during application startup."""
        import tensorflow as tf

        logger.info("Loading MediLeaf AI models from %s", self.models_dir)
        self._models.clear()
        self._load_errors.clear()
        self._model_stats.clear()

        for name, spec in MODEL_SPECS.items():
            filename = spec["filename"]
            model_path = self.models_dir / str(filename)
            if not model_path.exists():
                msg = f"Model file not found: {model_path.name}"
                logger.error("Failed to load %s: %s", name, msg)
                self._load_errors[name] = msg
                continue

            try:
                model = tf.keras.models.load_model(str(model_path), compile=False)
                total_params = int(model.count_params())
                trainable_params = int(
                    sum(int(np.prod(w.shape)) for w in model.trainable_weights)
                )
                self._models[name] = model
                self._model_stats[name] = {
                    "total_params": total_params,
                    "trainable_params": trainable_params,
                    "size_bytes": int(model_path.stat().st_size),
                }
                logger.info(
                    "Loaded model '%s' (%s, %d params, %.2f MB)",
                    name,
                    filename,
                    total_params,
                    model_path.stat().st_size / (1024 * 1024),
                )
            except Exception as exc:  # pragma: no cover - defensive runtime logging
                logger.exception("Error loading model '%s'", name)
                self._load_errors[name] = f"{type(exc).__name__}: {exc}"

        self._load_shap_background()
        self.is_initialized = True

    def _load_shap_background(self) -> None:
        bg_path = self.shap_dir / SHAP_BACKGROUND_FILENAME
        if not bg_path.exists():
            logger.warning("SHAP background array not found at %s", bg_path.name)
            self._shap_background = None
            return
        try:
            self._shap_background = np.load(str(bg_path)).astype("float32")
            logger.info(
                "Loaded SHAP background array: shape=%s dtype=%s",
                self._shap_background.shape,
                self._shap_background.dtype,
            )
        except Exception as exc:  # pragma: no cover - defensive runtime logging
            logger.exception("Failed to load SHAP background array: %s", exc)
            self._shap_background = None

    @property
    def predict_lock(self) -> threading.Lock:
        return self._predict_lock

    def get_model(self, name: str) -> Any:
        if name not in self._models:
            reason = self._load_errors.get(name, "Model has not been loaded.")
            raise ModelNotAvailableError(f"Model '{name}' is unavailable: {reason}")
        return self._models[name]

    def get_loaded_models(self) -> Dict[str, Any]:
        return dict(self._models)

    def get_shap_background(self) -> Optional[np.ndarray]:
        return self._shap_background

    def has_shap_background(self) -> bool:
        return self._shap_background is not None and len(self._shap_background) > 0

    def get_health_models(self) -> List[Dict[str, Any]]:
        statuses: List[Dict[str, Any]] = []
        for name, spec in MODEL_SPECS.items():
            filename = str(spec["filename"])
            model_path = self.models_dir / filename
            exists = model_path.exists()
            statuses.append(
                {
                    "name": name,
                    "filename": filename,
                    "loaded": name in self._models,
                    "exists": exists,
                    "size_bytes": int(model_path.stat().st_size) if exists else None,
                    "error": self._load_errors.get(name),
                }
            )
        return statuses

    def get_evaluation_metrics(self) -> Dict[str, Dict[str, float]]:
        """Read authoritative test evaluation metrics from CSV (never fabricated)."""
        if self._eval_metrics_cache is not None:
            return self._eval_metrics_cache

        metrics_path = self.results_dir / "three_model_test_metrics.csv"
        parsed: Dict[str, Dict[str, float]] = {}
        if metrics_path.exists():
            with metrics_path.open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    model_name = row.get("Model", "").strip()
                    if not model_name:
                        continue
                    parsed[model_name] = {
                        "accuracy": float(row["Accuracy"]),
                        "macro_precision": float(row["Macro Precision"]),
                        "macro_recall": float(row["Macro Recall"]),
                        "macro_f1": float(row["Macro F1"]),
                        "weighted_f1": float(row["Weighted F1"]),
                        "test_dataset_size": TEST_DATASET_SIZE,
                    }
        self._eval_metrics_cache = parsed
        return parsed

    def get_model_details(self) -> List[Dict[str, Any]]:
        eval_metrics = self.get_evaluation_metrics()
        details: List[Dict[str, Any]] = []
        for name, spec in MODEL_SPECS.items():
            filename = str(spec["filename"])
            model_path = self.models_dir / filename
            stats = self._model_stats.get(name, {})
            size_bytes = stats.get("size_bytes")
            if size_bytes is None and model_path.exists():
                size_bytes = int(model_path.stat().st_size)

            details.append(
                {
                    "name": name,
                    "filename": filename,
                    "architecture": str(spec["architecture"]),
                    "input_shape": [IMAGE_SIZE[0], IMAGE_SIZE[1], INPUT_CHANNELS],
                    "num_classes": len(CLASS_NAMES),
                    "classes": list(CLASS_NAMES),
                    "internal_preprocessing": str(spec["internal_preprocessing"]),
                    "gradcam_supported": bool(spec["gradcam_target_layer"]),
                    "gradcam_target_layer": spec["gradcam_target_layer"],
                    "loaded": name in self._models,
                    "total_params": stats.get("total_params"),
                    "trainable_params": stats.get("trainable_params"),
                    "size_bytes": size_bytes,
                    "evaluation_metrics": eval_metrics.get(name),
                }
            )
        return details

    def get_evaluation_dashboard_data(self) -> Dict[str, Any]:
        """Return authoritative evaluation metrics, reports, matrices, and training logs."""
        summary_metrics: List[Dict[str, Any]] = []
        metrics_path = self.results_dir / "three_model_test_metrics.csv"
        if metrics_path.exists():
            with metrics_path.open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    summary_metrics.append(
                        {
                            "Model": row["Model"],
                            "Accuracy": float(row["Accuracy"]),
                            "Macro Precision": float(row["Macro Precision"]),
                            "Macro Recall": float(row["Macro Recall"]),
                            "Macro F1": float(row["Macro F1"]),
                            "Weighted F1": float(row["Weighted F1"]),
                        }
                    )

        report_files = {
            "Custom CNN": "custom_cnn_classification_report.csv",
            "MobileNetV2": "mobilenetv2_classification_report.csv",
            "EfficientNetB0": "efficientnetb0_classification_report.csv",
        }
        classification_reports: Dict[str, List[Dict[str, Any]]] = {}
        for name, fname in report_files.items():
            fpath = self.results_dir / fname
            if fpath.exists():
                rows: List[Dict[str, Any]] = []
                with fpath.open(encoding="utf-8") as fh:
                    reader = csv.DictReader(fh)
                    for row in reader:
                        label = row.get("", "").strip()
                        if not label:
                            continue
                        rows.append(
                            {
                                "class_or_avg": label,
                                "precision": float(row["precision"]),
                                "recall": float(row["recall"]),
                                "f1_score": float(row["f1-score"]),
                                "support": float(row["support"]),
                            }
                        )
                classification_reports[name] = rows

        cm_files = {
            "Custom CNN": "custom_cnn_confusion_matrix.csv",
            "MobileNetV2": "mobilenetv2_confusion_matrix.csv",
            "EfficientNetB0": "efficientnetb0_confusion_matrix.csv",
        }
        confusion_matrices: Dict[str, Dict[str, Any]] = {}
        for name, fname in cm_files.items():
            fpath = self.results_dir / fname
            if fpath.exists():
                with fpath.open(encoding="utf-8") as fh:
                    reader = csv.reader(fh)
                    header = next(reader, [])
                    labels = header[1:]
                    matrix: List[List[int]] = []
                    for row in reader:
                        if row:
                            matrix.append([int(x) for x in row[1:]])
                confusion_matrices[name] = {"labels": labels, "matrix": matrix}

        training_files = {
            "Custom CNN": "training_logs/custom_cnn_training.csv",
            "MobileNetV2 (Stage 1)": "training_logs/mobilenetv2_training.csv",
            "MobileNetV2 (Fine-Tune)": "training_logs/mobilenetv2_finetune_training.csv",
        }
        training_histories: Dict[str, List[Dict[str, Any]]] = {}
        for label, rel in training_files.items():
            fpath = self.results_dir / rel
            if fpath.exists():
                with fpath.open(encoding="utf-8") as fh:
                    training_histories[label] = [
                        {k: float(v) for k, v in row.items()}
                        for row in csv.DictReader(fh)
                    ]

        available_plots = (
            sorted(p.name for p in self.plots_dir.glob("*.png"))
            if self.plots_dir.exists()
            else []
        )
        available_xai_assets = {
            "gradcam": (
                sorted(p.name for p in self.gradcam_dir.glob("*.png"))
                if self.gradcam_dir.exists()
                else []
            ),
            "shap": (
                sorted(p.name for p in self.shap_dir.glob("*.png"))
                if self.shap_dir.exists()
                else []
            ),
        }

        notes = [
            "All evaluation metrics come verbatim from final_test_evaluation/three_model_test_metrics.csv (597-image leakage-free test split).",
            "Training history CSVs for EfficientNetB0 were not present in the original Drive folder and are not fabricated.",
        ]

        return {
            "test_dataset_size": TEST_DATASET_SIZE,
            "total_leakage_free_images": TOTAL_LEAKAGE_FREE_IMAGES,
            "classes": list(CLASS_NAMES),
            "summary_metrics": summary_metrics,
            "classification_reports": classification_reports,
            "confusion_matrices": confusion_matrices,
            "training_histories": training_histories,
            "available_plots": available_plots,
            "available_xai_assets": available_xai_assets,
            "notes": notes,
        }
