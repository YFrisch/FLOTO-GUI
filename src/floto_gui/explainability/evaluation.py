"""Prediction evaluation workflows."""

from typing import NamedTuple

import torch

from .common import (
    binary_prediction,
    group_dataset_indices,
    modality_patient_groups,
    model_inputs,
    patient_index,
    prediction_with_confidence,
)


class ConfusionCounts(NamedTuple):
    """Binary confusion-matrix counts."""

    true_positive: int
    true_negative: int
    false_positive: int
    false_negative: int


def _predict(model, sample, device) -> int:
    ct, ecg, demographics, prosthesis = model_inputs(sample, device)
    with torch.no_grad():
        logits, _auxiliary = model(
            ct=ct,
            ecg=ecg,
            demographics=demographics,
            prosthesis_and_location=prosthesis,
        )
    return binary_prediction(logits)


def _confusion_counts(model, samples, device) -> ConfusionCounts:
    counts = [0, 0, 0, 0]
    for sample in samples:
        prediction = _predict(model, sample, device)
        target = int(sample[1])
        if prediction == 1 and target == 1:
            counts[0] += 1
        elif prediction == 0 and target == 0:
            counts[1] += 1
        elif prediction == 1 and target == 0:
            counts[2] += 1
        else:
            counts[3] += 1
    return ConfusionCounts(*counts)


def _metrics(counts: ConfusionCounts) -> dict[str, float]:
    tp, tn, fp, fn = counts
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1_score = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "precision": round(precision, 4),
        "f1_score": round(f1_score, 4),
    }


def evaluate_by_missing_modalities(model, demographics, dataset, dataset_path, device):
    """Evaluate performance grouped by available CT and ECG modalities."""
    group_ids = modality_patient_groups(demographics, dataset_path)
    indices_by_group = group_dataset_indices(dataset, group_ids)

    results = []
    for group_name, indices in indices_by_group.items():
        counts = _confusion_counts(model, (dataset[index] for index in indices), device)
        tp, tn, fp, fn = counts
        results.append(
            {
                "group": group_name,
                "n_patients": len(indices),
                "TP": tp,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                **_metrics(counts),
            }
        )
    return results


def evaluate_standard_test_split(model, dataset, device) -> ConfusionCounts:
    """Evaluate the model on the standard test split."""
    return _confusion_counts(model, dataset, device)


def evaluate_single_patient(model, dataset, device, patient_id):
    """Return confidence, predicted class, and target for one patient."""
    sample = dataset[patient_index(patient_id, dataset)]
    ct, ecg, demographics, prosthesis = model_inputs(sample, device)
    with torch.no_grad():
        logits, _auxiliary = model(
            ct=ct,
            ecg=ecg,
            demographics=demographics,
            prosthesis_and_location=prosthesis,
        )

    confidence, predicted_class = prediction_with_confidence(logits)
    return confidence, predicted_class, int(sample[1])
