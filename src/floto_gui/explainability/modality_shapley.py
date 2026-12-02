"""Exact patient-level Shapley values over the four FLOTO modalities."""

import math
from typing import NamedTuple

import numpy as np
import torch

from floto_gui.device import handle_cuda_out_of_memory

from .common import MODALITY_NAMES, patient_model_inputs


class ModalityShapleyResult(NamedTuple):
    """Exact modality contributions and coalition endpoint logits."""

    contributions: np.ndarray
    baseline_logit: float
    patient_logit: float
    efficiency_residual: float
    coalition_logits: np.ndarray


def _single_logit(logits: torch.Tensor) -> float:
    if logits.numel() != 1:
        raise ValueError(f"Expected one classification logit, got {logits.numel()}.")
    return float(logits.detach().item())


def modality_shapley_single_patient(
    patient_id,
    model,
    dataset,
    device,
    *,
    prosthesis_input: torch.Tensor | None = None,
) -> ModalityShapleyResult:
    """Compute exact Shapley values over all 16 present/missing coalitions."""
    selected_device = torch.device(device)
    with handle_cuda_out_of_memory(
        selected_device, "computing modality Shapley values"
    ):
        ct, ecg, demographics, prosthesis = patient_model_inputs(
            patient_id,
            dataset,
            selected_device,
            prosthesis_input=prosthesis_input,
        )
        model.eval().to(selected_device)
        with torch.no_grad():
            ct_features = model.ct_feature_extractor(ct)
            ecg_features = model.ecg_feature_extractor(ecg)
            enabled = set(getattr(model, "modalities", ("ct", "ecg", "demographics")))
            if "ct" not in enabled:
                ct_features = torch.full_like(ct_features, float("nan"))
            if "ecg" not in enabled:
                ecg_features = torch.full_like(ecg_features, float("nan"))
            if "demographics" not in enabled:
                demographics = torch.full_like(demographics, float("nan"))
            fusion = model.fusion_module
            present = fusion.encode_modalities(
                ct_features, ecg_features, demographics, prosthesis
            )
            missing = fusion.encode_modalities(
                torch.full_like(ct_features, float("nan")),
                torch.full_like(ecg_features, float("nan")),
                torch.full_like(demographics, float("nan")),
                torch.full_like(prosthesis, float("nan")),
            )

            coalition_logits = np.empty(1 << len(MODALITY_NAMES), dtype=np.float64)
            for mask in range(len(coalition_logits)):
                encoded = tuple(
                    present[index] if mask & (1 << index) else missing[index]
                    for index in range(len(MODALITY_NAMES))
                )
                fused, _auxiliary = fusion.fuse_encoded_modalities(*encoded)
                coalition_logits[mask] = _single_logit(model.classifier(fused))

    modality_count = len(MODALITY_NAMES)
    factorial = math.factorial
    denominator = factorial(modality_count)
    contributions = np.zeros(modality_count, dtype=np.float64)
    for modality_index in range(modality_count):
        modality_bit = 1 << modality_index
        for mask in range(1 << modality_count):
            if mask & modality_bit:
                continue
            coalition_size = mask.bit_count()
            weight = (
                factorial(coalition_size)
                * factorial(modality_count - coalition_size - 1)
                / denominator
            )
            contributions[modality_index] += weight * (
                coalition_logits[mask | modality_bit] - coalition_logits[mask]
            )

    baseline_logit = float(coalition_logits[0])
    patient_logit = float(coalition_logits[-1])
    efficiency_residual = float(contributions.sum() - (patient_logit - baseline_logit))
    return ModalityShapleyResult(
        contributions=contributions,
        baseline_logit=baseline_logit,
        patient_logit=patient_logit,
        efficiency_residual=efficiency_residual,
        coalition_logits=coalition_logits,
    )
