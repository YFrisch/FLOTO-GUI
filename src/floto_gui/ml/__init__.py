"""Replaceable machine-learning adapters used by the GUI and explainability tools."""

from .backend import FlotoBackend, PredictionBackend
from .classifiers import (
    CrossAttentionMultiModalClassifier,
    MultiModalClassifier,
    SimpleMultiModalClassifier,
)
from .dataset import TAVIPMDataset, create_modality_stratified_split
from .feature_extractors import (
    CTFeatureExtractor,
    ECGDiagnosticClassifier,
    ECGFeatureExtractor,
)
from .fusion import MultiModalCrossAttention, MultiModalFusion, SimpleMissingTokenFusion
from .loading import TrainingMode, load_model
from .prosthesis import ProsthesisEncoder, TransformerProsthesisEncoder

__all__ = [
    "CTFeatureExtractor",
    "CrossAttentionMultiModalClassifier",
    "ECGDiagnosticClassifier",
    "ECGFeatureExtractor",
    "FlotoBackend",
    "MultiModalClassifier",
    "MultiModalCrossAttention",
    "MultiModalFusion",
    "PredictionBackend",
    "ProsthesisEncoder",
    "SimpleMissingTokenFusion",
    "SimpleMultiModalClassifier",
    "TAVIPMDataset",
    "TrainingMode",
    "TransformerProsthesisEncoder",
    "create_modality_stratified_split",
    "load_model",
]
