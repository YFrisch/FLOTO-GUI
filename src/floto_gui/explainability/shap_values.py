"""SHAP attribution workflows."""

import numpy as np
import shap
import torch
from torch.utils.data import Subset

from .common import (
    MODALITY_NAMES,
    background_for_shap,
    group_dataset_indices,
    modality_patient_groups,
    model_inputs,
    patient_index,
)
from .wrappers import Encoder, FusionEncoder, FusionModelWrapper, ModelWrapper


class EncodedFusionModel(torch.nn.Module):
    """Classify already encoded modality features."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ct, ecg, demographics, prosthesis_and_location):
        fused_features, _auxiliary = self.model.fusion_module(
            ct, ecg, demographics, prosthesis_and_location
        )
        return self.model.classifier(fused_features)


def _sample_features(encoder, sample, device):
    return encoder(*model_inputs(sample, device))


def _importance(shap_values) -> dict[str, float]:
    return {
        name: float(np.sum(np.abs(values)))
        for name, values in zip(MODALITY_NAMES, shap_values, strict=True)
    }


def shap_demo_test_train_data(model, device, config, test_dataset, training_dataset):
    """Compute per-feature demographic SHAP values for every test patient."""
    encoder = Encoder(model).eval().to(device)
    classifier = EncodedFusionModel(model.eval()).to(device)
    background = background_for_shap(training_dataset, device, encoder)
    explainer = shap.DeepExplainer(classifier, list(background))

    feature_names = config["demographics"]
    rows = []
    for index, sample in enumerate(test_dataset):
        features = _sample_features(encoder, sample, device)
        shap_values = explainer.shap_values(list(features), check_additivity=False)
        demographic_values = np.asarray(shap_values[2]).reshape(-1)
        row = {
            "PatientID": test_dataset.patient_ids.iloc[index],
            "label": int(sample[1]),
        }
        row.update(
            {
                feature_name: float(value)
                for feature_name, value in zip(
                    feature_names, demographic_values, strict=True
                )
            }
        )
        rows.append(row)
    return rows


def shap_modality_importance_testset(model, device, test_dataset, training_dataset):
    """Compute mean absolute modality importance across the test set."""
    encoder = FusionEncoder(model).eval().to(device)
    classifier = FusionModelWrapper(model).eval().to(device)
    background = background_for_shap(training_dataset, device, encoder)
    explainer = shap.DeepExplainer(classifier, list(background))

    importance: dict[str, list[float]] = {name: [] for name in MODALITY_NAMES}
    for sample in test_dataset:
        shap_values = explainer.shap_values(_sample_features(encoder, sample, device))
        for name, value in _importance(shap_values).items():
            importance[name].append(value)
    return {name: float(np.mean(values)) for name, values in importance.items()}


def shap_patient(patient_id, model, _unused_index, dataset, device, training_dataset):
    """Compute raw-input SHAP arrays for one patient.

    ``_unused_index`` is retained for compatibility with the former public API.
    """
    sample = dataset[patient_index(patient_id, dataset)]
    wrapped_model = ModelWrapper(model).eval().to(device)
    background = background_for_shap(training_dataset, device)
    explainer = shap.DeepExplainer(wrapped_model, list(background))
    return tuple(
        np.asarray(values).squeeze()
        for values in explainer.shap_values(list(model_inputs(sample, device)))
    )


def shap_modality_importance_single_patient(
    model, patient_id, dataset, device, training_dataset
):
    """Compute modality-level SHAP arrays and importance for one patient."""
    sample = dataset[patient_index(patient_id, dataset)]
    encoder = FusionEncoder(model).eval().to(device)
    classifier = FusionModelWrapper(model).eval().to(device)
    background = background_for_shap(training_dataset, device, encoder)
    explainer = shap.DeepExplainer(classifier, list(background))
    shap_values = explainer.shap_values(list(_sample_features(encoder, sample, device)))
    return shap_values, _importance(shap_values)


def shap_missing_modality(model, demographics, dataset, dataset_path, device):
    """Compute modality importance grouped by available CT and ECG inputs."""
    indices_by_group = group_dataset_indices(
        dataset, modality_patient_groups(demographics, dataset_path)
    )
    background_indices = indices_by_group["ct_ecg"]
    if not background_indices:
        raise ValueError("SHAP requires a patient with both CT and ECG as background.")

    encoder = FusionEncoder(model).eval().to(device)
    classifier = FusionModelWrapper(model).eval().to(device)
    background = background_for_shap(
        Subset(dataset, background_indices), device, encoder
    )
    explainer = shap.DeepExplainer(classifier, list(background))

    results = []
    for indices in indices_by_group.values():
        group_importance: dict[str, list[float]] = {name: [] for name in MODALITY_NAMES}
        for index in indices:
            shap_values = explainer.shap_values(
                _sample_features(encoder, dataset[index], device)
            )
            for name, value in _importance(shap_values).items():
                group_importance[name].append(value)
        results.append(group_importance)
    return results


# Compatibility alias retained for code that patched the former private wrapper.
_Model = EncodedFusionModel
