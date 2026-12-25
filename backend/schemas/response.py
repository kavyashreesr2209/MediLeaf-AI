"""Pydantic schemas for MediLeaf AI API responses."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RootResponse(BaseModel):
    name: str
    version: str
    status: str
    docs_url: str = "/docs"


class ModelLoadStatus(BaseModel):
    name: str
    filename: str
    loaded: bool
    exists: bool
    size_bytes: Optional[int] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str = Field(..., description="healthy | degraded")
    backend_status: str
    models_loaded: bool
    loaded_model_count: int
    total_model_count: int
    shap_background_available: bool
    models: List[ModelLoadStatus]


class ModelEvaluationMetrics(BaseModel):
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    test_dataset_size: int = 597


class ModelDetail(BaseModel):
    name: str
    filename: str
    architecture: str
    input_shape: List[int]
    num_classes: int
    classes: List[str]
    internal_preprocessing: str
    gradcam_supported: bool
    gradcam_target_layer: Optional[str] = None
    loaded: bool
    total_params: Optional[int] = None
    trainable_params: Optional[int] = None
    size_bytes: Optional[int] = None
    evaluation_metrics: Optional[ModelEvaluationMetrics] = None


class ModelsResponse(BaseModel):
    models: List[ModelDetail]
    classes: List[str]
    input_shape: List[int]
    test_dataset_size: int


class PredictionResponse(BaseModel):
    model_name: str
    predicted_disease: str
    class_index: int
    confidence: float = Field(..., description="Confidence probability in [0, 1]")
    confidence_percent: float = Field(..., description="Confidence percentage in [0, 100]")
    probabilities: Dict[str, float] = Field(..., description="Class probability map in [0, 1]")
    image_width: int
    image_height: int
    original_format: Optional[str] = None


class IndividualModelPrediction(BaseModel):
    model_name: str
    predicted_disease: str
    class_index: int
    confidence: float
    confidence_percent: float
    probabilities: Dict[str, float]


class PredictAllResponse(BaseModel):
    predictions: List[IndividualModelPrediction]
    models_agree: bool
    agreement_status: str = Field(..., description="Unanimous | Majority | Disagreement")
    majority_prediction: Optional[str] = Field(
        None, description="Predicted class if at least 2 of 3 models agree; null on 3-way disagreement."
    )
    agreement_count: int
    agreement_percentage: float
    image_width: int
    image_height: int
    original_format: Optional[str] = None


class GradCAMResponse(BaseModel):
    model_name: str
    predicted_disease: str
    explained_class: str
    explained_class_index: int
    confidence: float
    confidence_percent: float
    target_layer: str
    alpha: float
    original_image_base64: str
    heatmap_image_base64: str
    overlay_image_base64: str
    description: str


class SHAPStats(BaseModel):
    min_attribution: float
    max_attribution: float
    mean_abs_attribution: float
    positive_pixel_fraction: float
    negative_pixel_fraction: float


class SHAPResponse(BaseModel):
    model_name: str
    predicted_disease: str
    explained_class: str
    explained_class_index: int
    confidence: float
    confidence_percent: float
    nsamples: int
    background_samples: int
    stats: SHAPStats
    shap_plot_base64: str
    description: str


class EvaluationDashboardResponse(BaseModel):
    test_dataset_size: int
    total_leakage_free_images: int
    classes: List[str]
    summary_metrics: List[Dict[str, Any]]
    classification_reports: Dict[str, List[Dict[str, Any]]]
    confusion_matrices: Dict[str, Dict[str, Any]]
    training_histories: Dict[str, List[Dict[str, Any]]]
    available_plots: List[str]
    available_xai_assets: Dict[str, List[str]]
    notes: List[str]
