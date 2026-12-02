"""Integrated Gradients attribution workflows."""

from typing import Literal, NamedTuple

import numpy as np
import torch
import torchvision.transforms.functional as functional
from captum.attr import IntegratedGradients

from floto_gui.device import handle_cuda_out_of_memory

from .common import patient_index
from .wrappers import ModalityModelWrapper, ModelWrapper

DEFAULT_INTEGRATED_GRADIENTS_STEPS = 50


class IntegratedGradientsResult(NamedTuple):
    """Attributions and source values for all four model inputs."""

    ct_attribution: np.ndarray
    ecg_attribution: np.ndarray
    demographics_attribution: np.ndarray
    prosthesis_attribution: np.ndarray
    ct: np.ndarray
    ecg: np.ndarray
    demographics: np.ndarray
    prosthesis: np.ndarray


class ModalityIntegratedGradientsResult(NamedTuple):
    """Attribution and source values for one requested modality."""

    attribution: np.ndarray
    values: np.ndarray


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.squeeze().detach().cpu().numpy()


def integrated_gradients_single_patient(
    patient_id,
    model,
    dataset,
    device,
    *,
    steps: int = DEFAULT_INTEGRATED_GRADIENTS_STEPS,
) -> IntegratedGradientsResult:
    """Compute Integrated Gradients for all modalities of one patient."""
    selected_device = torch.device(device)
    with handle_cuda_out_of_memory(selected_device, "computing Integrated Gradients"):
        (data, demographics), _target = dataset[patient_index(patient_id, dataset)]
        ct = data["ct"].unsqueeze(0).to(selected_device).detach().requires_grad_(True)
        ecg = data["ecg"].unsqueeze(0).to(selected_device).detach().requires_grad_(True)
        demo = (
            demographics.unsqueeze(0).to(selected_device).detach().requires_grad_(True)
        )
        prosthesis = (
            data["prosthesis_and_location"]
            .unsqueeze(0)
            .to(selected_device)
            .detach()
            .requires_grad_(True)
        )

        model.eval().to(selected_device)
        wrapped_model = ModelWrapper(model).eval()
        integrated_gradients = IntegratedGradients(wrapped_model)

        batch, channels, depth, height, width = ct.shape
        ct_slices = ct.reshape(batch * channels * depth, 1, height, width)
        blurred_slices = functional.gaussian_blur(
            ct_slices, kernel_size=[11, 11], sigma=[3.0, 3.0]
        )
        ct_baseline = blurred_slices.reshape(batch, channels, depth, height, width)

        attributions, _delta = integrated_gradients.attribute(
            inputs=(ct, ecg, demo, prosthesis),
            baselines=(
                ct_baseline,
                torch.zeros_like(ecg),
                torch.zeros_like(demo),
                torch.zeros_like(prosthesis),
            ),
            n_steps=steps,
            return_convergence_delta=True,
            internal_batch_size=1,
        )
    ct_attr, ecg_attr, demo_attr, prosthesis_attr = attributions
    return IntegratedGradientsResult(
        _numpy(ct_attr),
        _numpy(ecg_attr),
        _numpy(demo_attr),
        _numpy(prosthesis_attr),
        _numpy(ct),
        _numpy(ecg),
        _numpy(demo),
        _numpy(prosthesis),
    )


def integrated_gradients_modality_single_patient(
    patient_id,
    model,
    dataset,
    device,
    modality: Literal["ct", "ecg"],
    *,
    prosthesis_input: torch.Tensor | None = None,
    steps: int = DEFAULT_INTEGRATED_GRADIENTS_STEPS,
) -> ModalityIntegratedGradientsResult:
    """Compute Integrated Gradients only for the requested imaging modality.

    The non-requested encoder is evaluated once without gradient tracking. Its
    encoded features, demographics, and prosthesis embedding are fixed Captum
    additional inputs while only the requested raw modality is interpolated.
    """
    if modality not in {"ct", "ecg"}:
        raise ValueError(f"Unsupported Integrated Gradients modality: {modality}")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise ValueError("Integrated Gradients steps must be a positive integer.")

    selected_device = torch.device(device)
    with handle_cuda_out_of_memory(selected_device, "computing Integrated Gradients"):
        (data, demographics), _target = dataset[patient_index(patient_id, dataset)]
        ct = data["ct"].unsqueeze(0).to(selected_device).detach()
        ecg = data["ecg"].unsqueeze(0).to(selected_device).detach()
        demo = demographics.unsqueeze(0).to(selected_device).detach()
        source_prosthesis = (
            data["prosthesis_and_location"]
            if prosthesis_input is None
            else prosthesis_input
        )
        prosthesis = source_prosthesis.unsqueeze(0).to(selected_device).detach()

        model.eval().to(selected_device)
        wrapped_model = ModalityModelWrapper(model, modality).eval()
        with torch.no_grad():
            fixed_features = (
                model.ecg_feature_extractor(ecg)
                if modality == "ct"
                else model.ct_feature_extractor(ct)
            ).detach()

        requested_input = ct if modality == "ct" else ecg
        if modality == "ct":
            batch, channels, depth, height, width = requested_input.shape
            slices = requested_input.reshape(batch * channels * depth, 1, height, width)
            blurred_slices = functional.gaussian_blur(
                slices, kernel_size=[11, 11], sigma=[3.0, 3.0]
            )
            baseline = blurred_slices.reshape(
                batch, channels, depth, height, width
            ).detach()
        else:
            baseline = torch.zeros_like(requested_input)
        requested_input.requires_grad_(True)

        attribution, _delta = IntegratedGradients(wrapped_model).attribute(
            inputs=requested_input,
            baselines=baseline,
            additional_forward_args=(fixed_features, demo, prosthesis),
            n_steps=steps,
            return_convergence_delta=True,
            internal_batch_size=1,
        )

    return ModalityIntegratedGradientsResult(
        attribution=_numpy(attribution),
        values=_numpy(requested_input),
    )
