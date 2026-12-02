"""Patient-level perturbation explanations for detailed GUI views."""

from collections.abc import Iterable, Sequence
from typing import NamedTuple

import numpy as np
import torch
import torchvision.transforms.functional as functional

from floto_gui.device import handle_cuda_out_of_memory

from .common import patient_model_inputs
from .settings import (
    CTOcclusionSettings,
    DemographicOcclusionSettings,
    ECGOcclusionSettings,
)


class OcclusionResult(NamedTuple):
    """Signed occlusion effects and the unperturbed patient values."""

    attribution: np.ndarray
    values: np.ndarray
    patient_logit: float


def complete_window_starts(length: int, window: int, stride: int) -> tuple[int, ...]:
    """Return regularly spaced starts while always covering the final element."""
    if length <= 0 or window <= 0 or stride <= 0:
        raise ValueError("Length, window, and stride must be positive integers.")
    if window >= length:
        return (0,)
    starts = list(range(0, length - window + 1, stride))
    final_start = length - window
    if starts[-1] != final_start:
        starts.append(final_start)
    return tuple(starts)


def _batches(values: Sequence, batch_size: int) -> Iterable[Sequence]:
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


def _numpy_patient(tensor: torch.Tensor) -> np.ndarray:
    value = tensor[0].detach().cpu().numpy()
    if value.ndim > 1 and value.shape[0] == 1:
        value = value[0]
    return value


def _feature_logits(
    model,
    ct_features: torch.Tensor,
    ecg_features: torch.Tensor,
    demographics: torch.Tensor,
    prosthesis: torch.Tensor,
) -> torch.Tensor:
    fusion = model.fusion_module
    encoded = fusion.encode_modalities(
        ct_features, ecg_features, demographics, prosthesis
    )
    fused, _auxiliary = fusion.fuse_encoded_modalities(*encoded)
    logits = model.classifier(fused)
    batch_size = ct_features.shape[0]
    if logits.numel() != batch_size:
        raise ValueError(
            "Expected one binary-classification logit per occlusion perturbation."
        )
    return logits.reshape(batch_size)


def _repeat(tensor: torch.Tensor, batch_size: int) -> torch.Tensor:
    return tensor.expand(batch_size, *tensor.shape[1:])


def _respect_disabled_modalities(model, ct_features, ecg_features, demographics):
    modalities = set(getattr(model, "modalities", ("ct", "ecg", "demographics")))
    if "ct" not in modalities:
        ct_features = torch.full_like(ct_features, float("nan"))
    if "ecg" not in modalities:
        ecg_features = torch.full_like(ecg_features, float("nan"))
    if "demographics" not in modalities:
        demographics = torch.full_like(demographics, float("nan"))
    return ct_features, ecg_features, demographics


def _ct_blurred_baseline(ct: torch.Tensor, settings: CTOcclusionSettings):
    batch, channels, depth, height, width = ct.shape
    slices = ct.reshape(batch * channels * depth, 1, height, width)
    blurred = functional.gaussian_blur(
        slices,
        kernel_size=list(settings.blur_kernel_size),
        sigma=list(settings.blur_sigma),
    )
    return blurred.reshape(batch, channels, depth, height, width)


def ct_occlusion_single_patient(
    patient_id,
    model,
    dataset,
    device,
    *,
    settings: CTOcclusionSettings,
    prosthesis_input: torch.Tensor | None = None,
) -> OcclusionResult:
    """Compute an overlap-averaged signed CT patch occlusion map."""
    selected_device = torch.device(device)
    with handle_cuda_out_of_memory(selected_device, "computing CT occlusion"):
        ct, ecg, demographics, prosthesis = patient_model_inputs(
            patient_id,
            dataset,
            selected_device,
            prosthesis_input=prosthesis_input,
        )
        if ct.ndim != 5:
            raise ValueError(
                f"Expected batched 3D CT input, received shape {ct.shape}."
            )
        model.eval().to(selected_device)
        with torch.no_grad():
            fixed_ecg = model.ecg_feature_extractor(ecg)
            full_ct = model.ct_feature_extractor(ct)
            full_ct, fixed_ecg, demographics = _respect_disabled_modalities(
                model, full_ct, fixed_ecg, demographics
            )
            patient_logit = float(
                _feature_logits(
                    model, full_ct, fixed_ecg, demographics, prosthesis
                ).item()
            )
            if torch.isnan(ct).all() or "ct" not in set(
                getattr(model, "modalities", ("ct", "ecg", "demographics"))
            ):
                return OcclusionResult(
                    np.zeros(tuple(ct.shape[-3:]), dtype=np.float64),
                    _numpy_patient(ct),
                    patient_logit,
                )
            baseline = _ct_blurred_baseline(ct, settings)

            spatial_shape = ct.shape[-3:]
            starts = [
                complete_window_starts(length, window, stride)
                for length, window, stride in zip(
                    spatial_shape,
                    settings.patch_size,
                    settings.stride,
                    strict=True,
                )
            ]
            regions = [
                (depth, height, width)
                for depth in starts[0]
                for height in starts[1]
                for width in starts[2]
            ]
            effect_sum = torch.zeros(spatial_shape, dtype=torch.float64)
            coverage = torch.zeros(spatial_shape, dtype=torch.int64)
            for region_batch in _batches(regions, settings.encoder_batch_size):
                batch_size = len(region_batch)
                perturbed = _repeat(ct, batch_size).clone()
                for batch_index, (depth, height, width) in enumerate(region_batch):
                    depth_end = min(depth + settings.patch_size[0], spatial_shape[0])
                    height_end = min(height + settings.patch_size[1], spatial_shape[1])
                    width_end = min(width + settings.patch_size[2], spatial_shape[2])
                    perturbed[
                        batch_index,
                        :,
                        depth:depth_end,
                        height:height_end,
                        width:width_end,
                    ] = baseline[
                        0,
                        :,
                        depth:depth_end,
                        height:height_end,
                        width:width_end,
                    ]
                encoded = model.ct_feature_extractor(perturbed)
                encoded, batch_ecg, batch_demo = _respect_disabled_modalities(
                    model,
                    encoded,
                    _repeat(fixed_ecg, batch_size),
                    _repeat(demographics, batch_size),
                )
                effects = patient_logit - _feature_logits(
                    model,
                    encoded,
                    batch_ecg,
                    batch_demo,
                    _repeat(prosthesis, batch_size),
                )
                for effect, (depth, height, width) in zip(
                    effects.detach().cpu(), region_batch, strict=True
                ):
                    depth_end = min(depth + settings.patch_size[0], spatial_shape[0])
                    height_end = min(height + settings.patch_size[1], spatial_shape[1])
                    width_end = min(width + settings.patch_size[2], spatial_shape[2])
                    region = np.s_[depth:depth_end, height:height_end, width:width_end]
                    effect_sum[region] += effect.to(torch.float64)
                    coverage[region] += 1

        if torch.any(coverage == 0):
            raise RuntimeError("CT occlusion did not cover every voxel.")
        attribution = (effect_sum / coverage).numpy()
    return OcclusionResult(attribution, _numpy_patient(ct), patient_logit)


def ecg_occlusion_single_patient(
    patient_id,
    model,
    dataset,
    device,
    *,
    settings: ECGOcclusionSettings,
    prosthesis_input: torch.Tensor | None = None,
) -> OcclusionResult:
    """Compute overlap-averaged per-lead ECG window occlusion effects."""
    selected_device = torch.device(device)
    with handle_cuda_out_of_memory(selected_device, "computing ECG occlusion"):
        ct, ecg, demographics, prosthesis = patient_model_inputs(
            patient_id,
            dataset,
            selected_device,
            prosthesis_input=prosthesis_input,
        )
        if ecg.ndim != 3:
            raise ValueError(f"Expected batched ECG input, received shape {ecg.shape}.")
        model.eval().to(selected_device)
        with torch.no_grad():
            fixed_ct = model.ct_feature_extractor(ct)
            full_ecg = model.ecg_feature_extractor(ecg)
            fixed_ct, full_ecg, demographics = _respect_disabled_modalities(
                model, fixed_ct, full_ecg, demographics
            )
            patient_logit = float(
                _feature_logits(
                    model, fixed_ct, full_ecg, demographics, prosthesis
                ).item()
            )
            lead_count, sample_count = ecg.shape[-2:]
            if torch.isnan(ecg).all() or "ecg" not in set(
                getattr(model, "modalities", ("ct", "ecg", "demographics"))
            ):
                return OcclusionResult(
                    np.zeros((lead_count, sample_count), dtype=np.float64),
                    _numpy_patient(ecg),
                    patient_logit,
                )
            starts = complete_window_starts(
                sample_count, settings.window_samples, settings.stride_samples
            )
            regions = [(lead, start) for lead in range(lead_count) for start in starts]
            effect_sum = torch.zeros((lead_count, sample_count), dtype=torch.float64)
            coverage = torch.zeros((lead_count, sample_count), dtype=torch.int64)
            for region_batch in _batches(regions, settings.encoder_batch_size):
                batch_size = len(region_batch)
                perturbed = _repeat(ecg, batch_size).clone()
                for batch_index, (lead, start) in enumerate(region_batch):
                    end = min(start + settings.window_samples, sample_count)
                    perturbed[batch_index, lead, start:end] = 0
                encoded = model.ecg_feature_extractor(perturbed)
                batch_ct, encoded, batch_demo = _respect_disabled_modalities(
                    model,
                    _repeat(fixed_ct, batch_size),
                    encoded,
                    _repeat(demographics, batch_size),
                )
                effects = patient_logit - _feature_logits(
                    model,
                    batch_ct,
                    encoded,
                    batch_demo,
                    _repeat(prosthesis, batch_size),
                )
                for effect, (lead, start) in zip(
                    effects.detach().cpu(), region_batch, strict=True
                ):
                    end = min(start + settings.window_samples, sample_count)
                    effect_sum[lead, start:end] += effect.to(torch.float64)
                    coverage[lead, start:end] += 1

        if torch.any(coverage == 0):
            raise RuntimeError("ECG occlusion did not cover every lead and sample.")
        attribution = (effect_sum / coverage).numpy()
    return OcclusionResult(attribution, _numpy_patient(ecg), patient_logit)


def demographic_occlusion_single_patient(
    patient_id,
    model,
    dataset,
    device,
    *,
    settings: DemographicOcclusionSettings,
    prosthesis_input: torch.Tensor | None = None,
) -> OcclusionResult:
    """Compute signed effects of replacing each normalized feature with zero."""
    selected_device = torch.device(device)
    with handle_cuda_out_of_memory(selected_device, "computing demographic occlusion"):
        ct, ecg, demographics, prosthesis = patient_model_inputs(
            patient_id,
            dataset,
            selected_device,
            prosthesis_input=prosthesis_input,
        )
        if demographics.ndim != 2:
            raise ValueError(
                "Expected batched demographic input, "
                f"received shape {demographics.shape}."
            )
        patient_demographics = demographics
        model.eval().to(selected_device)
        with torch.no_grad():
            fixed_ct = model.ct_feature_extractor(ct)
            fixed_ecg = model.ecg_feature_extractor(ecg)
            fixed_ct, fixed_ecg, demographics = _respect_disabled_modalities(
                model, fixed_ct, fixed_ecg, demographics
            )
            patient_logit = float(
                _feature_logits(
                    model, fixed_ct, fixed_ecg, demographics, prosthesis
                ).item()
            )
            feature_indices = list(range(demographics.shape[1]))
            if torch.isnan(demographics).all() or "demographics" not in set(
                getattr(model, "modalities", ("ct", "ecg", "demographics"))
            ):
                return OcclusionResult(
                    np.zeros(len(feature_indices), dtype=np.float64),
                    _numpy_patient(patient_demographics),
                    patient_logit,
                )
            effects = torch.empty(len(feature_indices), dtype=torch.float64)
            for index_batch in _batches(feature_indices, settings.encoder_batch_size):
                batch_size = len(index_batch)
                perturbed = _repeat(demographics, batch_size).clone()
                for batch_index, feature_index in enumerate(index_batch):
                    perturbed[batch_index, feature_index] = 0
                batch_ct, batch_ecg, perturbed = _respect_disabled_modalities(
                    model,
                    _repeat(fixed_ct, batch_size),
                    _repeat(fixed_ecg, batch_size),
                    perturbed,
                )
                batch_effects = patient_logit - _feature_logits(
                    model,
                    batch_ct,
                    batch_ecg,
                    perturbed,
                    _repeat(prosthesis, batch_size),
                )
                effects[index_batch] = batch_effects.detach().cpu().to(torch.float64)

    return OcclusionResult(
        effects.numpy(), _numpy_patient(patient_demographics), patient_logit
    )
