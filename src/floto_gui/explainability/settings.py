"""Validated settings for background-free GUI explanations."""

import math
from dataclasses import asdict, dataclass
from typing import Any, cast


@dataclass(frozen=True)
class ModalityShapleySettings:
    """Configuration of exact four-player modality Shapley values."""

    missing_reference: str = "learned_tokens"


@dataclass(frozen=True)
class CTOcclusionSettings:
    """Configuration of overlapping 3D CT patch occlusion."""

    patch_size: tuple[int, int, int] = (16, 16, 16)
    stride: tuple[int, int, int] = (8, 8, 8)
    baseline: str = "gaussian_blur"
    blur_kernel_size: tuple[int, int] = (11, 11)
    blur_sigma: tuple[float, float] = (3.0, 3.0)
    encoder_batch_size: int = 2


@dataclass(frozen=True)
class ECGOcclusionSettings:
    """Configuration of per-lead ECG window occlusion."""

    sample_rate_hz: int = 500
    window_ms: int = 200
    stride_ms: int = 100
    baseline: str = "zeros"
    encoder_batch_size: int = 32

    @property
    def window_samples(self) -> int:
        return self.sample_rate_hz * self.window_ms // 1000

    @property
    def stride_samples(self) -> int:
        return self.sample_rate_hz * self.stride_ms // 1000


@dataclass(frozen=True)
class DemographicOcclusionSettings:
    """Configuration of normalized demographic feature occlusion."""

    baseline: str = "normalized_zero"
    encoder_batch_size: int = 32


@dataclass(frozen=True)
class ExplainabilitySettings:
    """Complete settings used by the GUI explainability service."""

    modality_shapley: ModalityShapleySettings
    ct: CTOcclusionSettings
    ecg: ECGOcclusionSettings
    demographics: DemographicOcclusionSettings

    def cache_payload(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation for cache keys."""
        return asdict(self)


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a mapping.")
    return value


def _positive_integer(value: Any, path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{path} must be a positive integer.")
    return value


def _integer_tuple(value: Any, length: int, path: str) -> tuple[int, ...]:
    if isinstance(value, int) and not isinstance(value, bool):
        values = (value,) * length
    elif isinstance(value, (list, tuple)) and len(value) == length:
        values = tuple(value)
    else:
        raise ValueError(f"{path} must contain {length} positive integers.")
    return tuple(_positive_integer(item, path) for item in values)


def _positive_float_tuple(value: Any, length: int, path: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{path} must contain {length} positive numbers.")
    values = tuple(float(item) for item in value)
    if any(not math.isfinite(item) or item <= 0 for item in values):
        raise ValueError(f"{path} must contain {length} positive numbers.")
    return values


def _choice(value: Any, expected: str, path: str) -> str:
    if value != expected:
        raise ValueError(f"{path} must be '{expected}'.")
    return value


def load_explainability_settings(config: dict[str, Any]) -> ExplainabilitySettings:
    """Load and validate GUI Shapley and occlusion settings from configuration."""
    root = _mapping(config.get("explainability"), "explainability")
    shapley = _mapping(root.get("modality_shapley"), "explainability.modality_shapley")
    occlusion = _mapping(root.get("occlusion"), "explainability.occlusion")
    ct = _mapping(occlusion.get("ct"), "explainability.occlusion.ct")
    ecg = _mapping(occlusion.get("ecg"), "explainability.occlusion.ecg")
    demographics = _mapping(
        occlusion.get("demographics"), "explainability.occlusion.demographics"
    )

    shapley_settings = ModalityShapleySettings(
        missing_reference=_choice(
            shapley.get("missing_reference", "learned_tokens"),
            "learned_tokens",
            "explainability.modality_shapley.missing_reference",
        )
    )
    ct_settings = CTOcclusionSettings(
        patch_size=cast(
            tuple[int, int, int],
            _integer_tuple(
                ct.get("patch_size", [16, 16, 16]),
                3,
                "explainability.occlusion.ct.patch_size",
            ),
        ),
        stride=cast(
            tuple[int, int, int],
            _integer_tuple(
                ct.get("stride", [8, 8, 8]),
                3,
                "explainability.occlusion.ct.stride",
            ),
        ),
        baseline=_choice(
            ct.get("baseline", "gaussian_blur"),
            "gaussian_blur",
            "explainability.occlusion.ct.baseline",
        ),
        blur_kernel_size=cast(
            tuple[int, int],
            _integer_tuple(
                ct.get("blur_kernel_size", [11, 11]),
                2,
                "explainability.occlusion.ct.blur_kernel_size",
            ),
        ),
        blur_sigma=cast(
            tuple[float, float],
            _positive_float_tuple(
                ct.get("blur_sigma", [3.0, 3.0]),
                2,
                "explainability.occlusion.ct.blur_sigma",
            ),
        ),
        encoder_batch_size=_positive_integer(
            ct.get("encoder_batch_size", 2),
            "explainability.occlusion.ct.encoder_batch_size",
        ),
    )
    if any(size % 2 == 0 for size in ct_settings.blur_kernel_size):
        raise ValueError(
            "explainability.occlusion.ct.blur_kernel_size values must be odd."
        )
    if any(
        stride > patch
        for stride, patch in zip(
            ct_settings.stride, ct_settings.patch_size, strict=True
        )
    ):
        raise ValueError(
            "explainability.occlusion.ct.stride must not exceed patch_size."
        )

    ecg_settings = ECGOcclusionSettings(
        sample_rate_hz=_positive_integer(
            ecg.get("sample_rate_hz", 500),
            "explainability.occlusion.ecg.sample_rate_hz",
        ),
        window_ms=_positive_integer(
            ecg.get("window_ms", 200), "explainability.occlusion.ecg.window_ms"
        ),
        stride_ms=_positive_integer(
            ecg.get("stride_ms", 100), "explainability.occlusion.ecg.stride_ms"
        ),
        baseline=_choice(
            ecg.get("baseline", "zeros"),
            "zeros",
            "explainability.occlusion.ecg.baseline",
        ),
        encoder_batch_size=_positive_integer(
            ecg.get("encoder_batch_size", 32),
            "explainability.occlusion.ecg.encoder_batch_size",
        ),
    )
    for milliseconds, path in (
        (ecg_settings.window_ms, "window_ms"),
        (ecg_settings.stride_ms, "stride_ms"),
    ):
        if ecg_settings.sample_rate_hz * milliseconds % 1000:
            raise ValueError(
                f"explainability.occlusion.ecg.{path} must resolve to a whole "
                "number of samples."
            )
    if ecg_settings.stride_samples > ecg_settings.window_samples:
        raise ValueError(
            "explainability.occlusion.ecg.stride_ms must not exceed window_ms."
        )

    demographic_settings = DemographicOcclusionSettings(
        baseline=_choice(
            demographics.get("baseline", "normalized_zero"),
            "normalized_zero",
            "explainability.occlusion.demographics.baseline",
        ),
        encoder_batch_size=_positive_integer(
            demographics.get("encoder_batch_size", 32),
            "explainability.occlusion.demographics.encoder_batch_size",
        ),
    )
    return ExplainabilitySettings(
        modality_shapley=shapley_settings,
        ct=ct_settings,
        ecg=ecg_settings,
        demographics=demographic_settings,
    )
