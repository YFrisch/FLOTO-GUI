"""Central application compute-device policy and CUDA OOM handling."""

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from typing import Any

import torch

DEVICE_ENV_VAR = "FLOTO_GUI_DEVICE"
VALID_DEVICE_POLICIES = {"auto", "cpu", "cuda"}


class DeviceConfigurationError(ValueError):
    """Raised when the configured compute-device policy is invalid."""


class CudaOutOfMemoryError(RuntimeError):
    """An actionable application-level CUDA memory error."""


def select_application_device(
    config: Mapping[str, Any] | None = None,
) -> torch.device:
    """Select one device for model inference and Integrated Gradients.

    ``FLOTO_GUI_DEVICE`` takes precedence over the top-level ``device`` config
    value. ``auto`` uses CUDA when available, while ``cpu`` is the supported
    low-memory override.
    """
    configured = os.environ.get(DEVICE_ENV_VAR)
    if configured is None:
        configured = (config or {}).get("device", "auto")
    if not isinstance(configured, str):
        raise DeviceConfigurationError("Device policy must be one of: auto, cpu, cuda.")

    policy = configured.strip().lower()
    if policy not in VALID_DEVICE_POLICIES:
        raise DeviceConfigurationError(
            f"Unsupported device policy {configured!r}; expected auto, cpu, or cuda."
        )
    if policy == "cpu":
        return torch.device("cpu")
    if policy == "cuda":
        if not torch.cuda.is_available():
            raise DeviceConfigurationError(
                "CUDA was requested but is unavailable. Set FLOTO_GUI_DEVICE=cpu "
                "or configure 'device: cpu'."
            )
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _is_cuda_oom(error: RuntimeError, device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    message = str(error).lower()
    return "cuda" in message and "out of memory" in message


@contextmanager
def handle_cuda_out_of_memory(
    device: str | torch.device, operation: str
) -> Iterator[None]:
    """Convert CUDA allocation failures into an actionable application error."""
    selected_device = torch.device(device)
    try:
        yield
    except RuntimeError as error:
        if not _is_cuda_oom(error, selected_device):
            raise
        with suppress(RuntimeError):
            torch.cuda.empty_cache()
        raise CudaOutOfMemoryError(
            f"CUDA ran out of memory while {operation}. Close other GPU workloads "
            f"or restart with {DEVICE_ENV_VAR}=cpu."
        ) from error
