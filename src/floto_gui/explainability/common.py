"""Shared helpers for model evaluation and attribution workflows."""

from pathlib import Path
from typing import Protocol

import numpy as np
import torch

MODALITY_NAMES = ("CT", "ECG", "Demographics", "Prosthesis")


class IndexableDataset(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int): ...


def patient_index(patient_id: str, dataset) -> int:
    """Return the position of ``patient_id`` in a FLOTO dataset."""
    positions = np.flatnonzero(dataset.patient_ids.to_numpy() == patient_id)
    if positions.size == 0:
        raise ValueError(f"Patient ID '{patient_id}' not found in dataset.")
    return int(positions[0])


def binary_prediction(logits: torch.Tensor, threshold: float = 0.5) -> int:
    """Convert one binary-classification logit to a class label."""
    if logits.numel() != 1:
        raise ValueError("Expected exactly one binary-classification logit.")
    probability = torch.sigmoid(logits).item()
    return int(probability >= threshold)


def prediction_with_confidence(logits: torch.Tensor) -> tuple[float, int]:
    """Return confidence percentage and class for one binary logit."""
    if logits.numel() != 1:
        raise ValueError("Expected exactly one binary-classification logit.")
    probability = torch.sigmoid(logits).item()
    predicted_class = int(probability >= 0.5)
    confidence = abs(probability - 0.5) * 200
    return round(confidence, 2), predicted_class


def model_inputs(sample, device) -> tuple[torch.Tensor, ...]:
    """Create a batched tuple of model inputs from one dataset sample."""
    (data, demographics), _target = sample
    return (
        data["ct"].unsqueeze(0).to(device),
        data["ecg"].unsqueeze(0).to(device),
        demographics.unsqueeze(0).to(device),
        data["prosthesis_and_location"].unsqueeze(0).to(device),
    )


def patient_model_inputs(
    patient_id: str, dataset, device, *, prosthesis_input: torch.Tensor | None = None
) -> tuple[torch.Tensor, ...]:
    """Create model inputs for one patient, optionally overriding the prosthesis."""
    inputs = list(model_inputs(dataset[patient_index(patient_id, dataset)], device))
    if prosthesis_input is not None:
        prosthesis = prosthesis_input.to(device)
        if prosthesis.ndim == inputs[3].ndim - 1:
            prosthesis = prosthesis.unsqueeze(0)
        if prosthesis.shape != inputs[3].shape:
            raise ValueError(
                "The prosthesis override shape does not match the model input: "
                f"{prosthesis.shape} != {inputs[3].shape}."
            )
        inputs[3] = prosthesis
    return tuple(inputs)


def modality_patient_groups(demographics, dataset_path) -> dict[str, set[str]]:
    """Group patient IDs by available CT and ECG inputs."""
    dataset_path = Path(dataset_path)
    has_ecg = demographics.PatientID.apply(
        lambda patient_id: (dataset_path / patient_id / "pre_ecg").exists()
    )
    has_ct = demographics.PatientID.apply(
        lambda patient_id: (dataset_path / patient_id / "aortic_root_roi").exists()
    )
    return {
        "ct_ecg": set(demographics.loc[has_ct & has_ecg, "PatientID"].astype(str)),
        "ct_only": set(demographics.loc[has_ct & ~has_ecg, "PatientID"].astype(str)),
        "ecg_only": set(demographics.loc[~has_ct & has_ecg, "PatientID"].astype(str)),
        "neither": set(demographics.loc[~has_ct & ~has_ecg, "PatientID"].astype(str)),
    }


def group_dataset_indices(dataset, groups) -> dict[str, list[int]]:
    """Map modality-availability groups to dataset positions."""
    patient_ids = dataset.patient_ids.astype(str).tolist()
    return {
        name: [
            index for index, patient_id in enumerate(patient_ids) if patient_id in ids
        ]
        for name, ids in groups.items()
    }


def background_for_shap(dataset: IndexableDataset, device, encoder=None):
    """Build a background batch, optionally encoded for modality-level SHAP."""
    samples = [model_inputs(dataset[index], device) for index in range(len(dataset))]
    if not samples:
        raise ValueError("SHAP requires at least one background sample.")

    modalities = tuple(
        torch.cat(values, dim=0) for values in zip(*samples, strict=True)
    )
    return encoder(*modalities) if encoder is not None else modalities


# Compatibility aliases for integrations that imported the original helpers.
_index_from_patient_id = patient_index
result_interpreter = binary_prediction
