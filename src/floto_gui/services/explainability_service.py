"""Application-facing explainability service with local result caching."""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from floto_gui.explainability.common import MODALITY_NAMES
from floto_gui.explainability.modality_shapley import (
    ModalityShapleyResult,
    modality_shapley_single_patient,
)
from floto_gui.explainability.occlusion import (
    OcclusionResult,
    ct_occlusion_single_patient,
    demographic_occlusion_single_patient,
    ecg_occlusion_single_patient,
)
from floto_gui.explainability.settings import load_explainability_settings
from floto_gui.services.model_operation_coordinator import ModelOperationCoordinator

DEFAULT_CACHE_DIR = (
    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    / "floto_gui"
    / "explanations"
)


class StaleExplanationError(RuntimeError):
    """Raised when the selected patient or model changes during attribution."""


@dataclass(frozen=True)
class _ExplanationRequest:
    patient_id: str
    model_type: object
    prosthesis: object
    size: object
    cache_key: str


class ExplainabilityService:
    """Provide cached explanations using resources owned by ``ModelService``."""

    def __init__(self, current_data, model_service, cache_dir=None):
        self.current_data = current_data
        self.model_service = model_service
        self.device = torch.device(getattr(model_service, "device", "cpu"))
        self.cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)
        coordinator = getattr(model_service, "operation_coordinator", None)
        if coordinator is None:
            coordinator = ModelOperationCoordinator()
            # Compatibility for small integrations and test doubles: installing
            # the coordinator here still gives every consumer of this model
            # service one shared synchronization point.
            model_service.operation_coordinator = coordinator
        self.operation_coordinator = coordinator
        loader = model_service.model_loader
        self.dataset = loader.dataset
        config = getattr(loader, "config", None) or getattr(
            model_service, "config", None
        )
        config = config or {}
        self.demographic_names = list(
            config.get("demographics", getattr(self.dataset, "features", ()))
        )
        self.settings = load_explainability_settings(config)
        self._patient_id = None
        self._modality_contributions: tuple[str, ModalityShapleyResult] | None = None
        self._occlusion_results: dict[str, tuple[str, OcclusionResult]] = {}

    @property
    def model(self):
        return self.model_service.get_active_model()

    def on_patient_loaded(self, patient):
        patient_id = patient.get_patient_id()
        if patient_id != self._patient_id:
            self._patient_id = patient_id
            self._modality_contributions = None
            self._occlusion_results.clear()

    def _current_patient_id(self):
        patient = self.current_data.get_patient()
        if patient is None:
            raise ValueError("Load a patient before requesting an explanation.")
        return patient.get_patient_id()

    @staticmethod
    def _identity_value(value):
        return getattr(value, "value", value)

    def _checkpoint_identity(self, model_type):
        identity = getattr(self.model_service.model_loader, "checkpoint_identity", None)
        if callable(identity):
            return identity(model_type)
        return {"path": "unknown", "size": None, "mtime_ns": None}

    def _explanation_settings(self, modality):
        settings = self.settings.cache_payload()
        if modality == "modality_shapley":
            return {
                "algorithm": "exact_modality_shapley",
                "implementation_version": 1,
                **settings["modality_shapley"],
            }
        return {
            "algorithm": "occlusion",
            "implementation_version": 1,
            **settings[modality],
        }

    def _request(self, modality) -> _ExplanationRequest:
        patient_id = self._current_patient_id()
        model_type = self.current_data.get_type()
        prosthesis = self.current_data.get_prosthesis()
        size = self.current_data.get_size()
        payload = {
            "modality": modality,
            "model_type": self._identity_value(model_type),
            "patient": patient_id,
            "prosthesis": self._identity_value(prosthesis),
            "size": self._identity_value(size),
            "demographic_features": self.demographic_names,
            "settings": self._explanation_settings(modality),
            "checkpoint": self._checkpoint_identity(model_type),
        }
        serialized = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), default=str
        )
        return _ExplanationRequest(
            patient_id=patient_id,
            model_type=model_type,
            prosthesis=prosthesis,
            size=size,
            cache_key=hashlib.sha256(serialized.encode()).hexdigest(),
        )

    def _request_is_current(self, modality, request):
        try:
            return self._request(modality).cache_key == request.cache_key
        except ValueError:
            return False

    def _ensure_request_is_current(self, modality, request):
        if not self._request_is_current(modality, request):
            raise StaleExplanationError(
                "The patient or model selection changed while the explanation "
                "was being calculated."
            )

    def _prosthesis_input(self, prosthesis, size):
        if prosthesis is None or size is None:
            return None
        encoder = self.model_service.model_loader.get_prosthesis_encoder()
        return encoder(prosthesis, size)

    def _model_for_request(self, request, device=None):
        get_model = getattr(self.model_service, "get_model_for_operation", None)
        if callable(get_model):
            return get_model(request.model_type, device=device)
        return self.model_service.get_active_model(device=device)

    @staticmethod
    def _load_occlusion(cache_path):
        with np.load(cache_path, allow_pickle=False) as cached:
            return OcclusionResult(
                attribution=cached["attribution"],
                values=cached["values"],
                patient_logit=float(cached["patient_logit"].item()),
            )

    @staticmethod
    def _publish_cache_atomically(cache_path, values):
        """Write an NPZ beside its destination and atomically publish it."""
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{cache_path.name}.", suffix=".tmp", dir=cache_path.parent
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as temporary_file:
                np.savez_compressed(temporary_file, **values)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, cache_path)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise

    def _occlusion(
        self, modality: Literal["ct", "ecg", "demographics"]
    ) -> OcclusionResult:
        with self.operation_coordinator.operation():
            request = self._request(modality)
            in_memory = self._occlusion_results.get(modality)
            if in_memory is not None and in_memory[0] == request.cache_key:
                return in_memory[1]

            cache_path = (
                self.cache_dir / f"occlusion_{modality}_{request.cache_key}.npz"
            )
            if cache_path.exists():
                result = self._load_occlusion(cache_path)
            else:
                arguments = (
                    request.patient_id,
                    self._model_for_request(request),
                    self.dataset,
                    self.device,
                )
                keywords = {
                    "prosthesis_input": self._prosthesis_input(
                        request.prosthesis, request.size
                    )
                }
                if modality == "ct":
                    result = ct_occlusion_single_patient(
                        *arguments, settings=self.settings.ct, **keywords
                    )
                elif modality == "ecg":
                    result = ecg_occlusion_single_patient(
                        *arguments, settings=self.settings.ecg, **keywords
                    )
                else:
                    result = demographic_occlusion_single_patient(
                        *arguments, settings=self.settings.demographics, **keywords
                    )
                if not all(
                    np.all(np.isfinite(value))
                    for value in (
                        result.attribution,
                        result.patient_logit,
                    )
                ):
                    raise ValueError(
                        f"{modality.title()} occlusion returned NaN or Inf."
                    )
                self._ensure_request_is_current(modality, request)
                self._publish_cache_atomically(cache_path, result._asdict())

            self._ensure_request_is_current(modality, request)
            self._occlusion_results[modality] = (request.cache_key, result)
            return result

    def _modality_shapley(self) -> ModalityShapleyResult:
        modality = "modality_shapley"
        with self.operation_coordinator.operation():
            request = self._request(modality)
            if self._modality_contributions is not None:
                cache_key, result = self._modality_contributions
                if cache_key == request.cache_key:
                    return result

            cache_path = self.cache_dir / f"{modality}_{request.cache_key}.npz"
            if cache_path.exists():
                with np.load(cache_path, allow_pickle=False) as cached:
                    result = ModalityShapleyResult(
                        contributions=cached["contributions"],
                        baseline_logit=float(cached["baseline_logit"].item()),
                        patient_logit=float(cached["patient_logit"].item()),
                        efficiency_residual=float(cached["efficiency_residual"].item()),
                        coalition_logits=cached["coalition_logits"],
                    )
            else:
                result = modality_shapley_single_patient(
                    request.patient_id,
                    self._model_for_request(request),
                    self.dataset,
                    self.device,
                    prosthesis_input=self._prosthesis_input(
                        request.prosthesis, request.size
                    ),
                )
                if not all(np.all(np.isfinite(value)) for value in result):
                    raise ValueError("Modality Shapley returned NaN or Inf.")
                self._ensure_request_is_current(modality, request)
                self._publish_cache_atomically(cache_path, result._asdict())

            self._ensure_request_is_current(modality, request)
            self._modality_contributions = (request.cache_key, result)
            return result

    def get_modality_contributions(self):
        """Return exact signed modality Shapley values on the logit scale."""
        output = self._modality_shapley()
        contributions = dict(
            zip(MODALITY_NAMES, map(float, output.contributions), strict=True)
        )
        return {
            "contributions": contributions,
            "baseline_logit": output.baseline_logit,
            "patient_logit": output.patient_logit,
            "efficiency_residual": output.efficiency_residual,
        }

    def get_ct_explanation(self):
        """Return the CT volume and signed patch-occlusion effects."""
        result = self._occlusion("ct")
        return {"ct": result.values, "attr": result.attribution}

    def get_ecg_explanation(self):
        """Return the ECG signal and signed window-occlusion effects."""
        result = self._occlusion("ecg")
        return {"ecg": result.values, "attr": result.attribution}

    def get_demo_explanation(self):
        """Return demographic values and signed feature-occlusion effects."""
        result = self._occlusion("demographics")
        return {
            "values": result.values,
            "attr": result.attribution,
            "names": self.demographic_names,
        }
