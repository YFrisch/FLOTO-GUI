"""Backward-compatible exports for the split FLOTO model implementation.

New code should import from the focused modules in :mod:`floto_gui.ml`.
"""

from .classifiers import (
    CrossAttentionMultiModalClassifier,
    MultiModalClassifier,
    SimpleMultiModalClassifier,
)
from .feature_extractors import CTFeatureExtractor, ECGFeatureExtractor
from .fusion import (
    ModalityImputer,
    MultiModalCrossAttention,
    MultiModalFusion,
    ReconstructionLoss,
    SimpleMissingTokenFusion,
    standardize,
)
from .loading import TrainingMode, load_model

__all__ = [
    "CTFeatureExtractor",
    "CrossAttentionMultiModalClassifier",
    "ECGFeatureExtractor",
    "ModalityImputer",
    "MultiModalClassifier",
    "MultiModalCrossAttention",
    "MultiModalFusion",
    "ReconstructionLoss",
    "SimpleMissingTokenFusion",
    "SimpleMultiModalClassifier",
    "TrainingMode",
    "load_model",
    "standardize",
]
