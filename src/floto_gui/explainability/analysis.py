"""Backward-compatible imports for explainability workflows.

New code should import from the focused modules in this package. This facade keeps
existing integrations working while avoiding a monolithic implementation module.
"""

from .cli import cli
from .common import background_for_shap, result_interpreter
from .evaluation import (
    evaluate_by_missing_modalities,
    evaluate_single_patient,
    evaluate_standard_test_split,
)
from .integrated_gradients import integrated_gradients_single_patient
from .runtime import load_config, prepare_environment
from .shap_values import (
    shap_demo_test_train_data,
    shap_missing_modality,
    shap_modality_importance_single_patient,
    shap_modality_importance_testset,
    shap_patient,
)
from .wrappers import Encoder, FusionEncoder, FusionModelWrapper, ModelWrapper

__all__ = [
    "Encoder",
    "FusionEncoder",
    "FusionModelWrapper",
    "ModelWrapper",
    "background_for_shap",
    "cli",
    "evaluate_by_missing_modalities",
    "evaluate_single_patient",
    "evaluate_standard_test_split",
    "integrated_gradients_single_patient",
    "load_config",
    "prepare_environment",
    "result_interpreter",
    "shap_demo_test_train_data",
    "shap_missing_modality",
    "shap_modality_importance_single_patient",
    "shap_modality_importance_testset",
    "shap_patient",
]
