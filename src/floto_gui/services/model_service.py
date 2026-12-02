import gc
from contextlib import contextmanager, suppress

import torch

from floto_gui.console_progress import ProgressCallback
from floto_gui.device import handle_cuda_out_of_memory, select_application_device
from floto_gui.services.load_model import ModelLoader
from floto_gui.services.model_operation_coordinator import ModelOperationCoordinator


class ModelService:
    """Manages all available FLOTO models."""

    def __init__(self, current_data, *, config=None, device=None):
        self.current_data = current_data
        self.config = config
        self.device = (
            torch.device(device)
            if device is not None
            else select_application_device(config)
        )
        self.models = {}
        self.model_loader = None
        self.ecg_fm = None
        self.operation_coordinator = ModelOperationCoordinator()
        self._report_progress = lambda _message: None

    def load_models(self, progress: ProgressCallback | None = None):
        """Load shared resources without eagerly loading prediction checkpoints."""
        self._report_progress = progress or (lambda _message: None)
        self._report_progress("Loading shared datasets and encoders")
        self.model_loader = (
            ModelLoader(progress=progress, prepare_evaluation_splits=False)
            if self.config is None
            else ModelLoader(
                config=self.config,
                progress=progress,
                prepare_evaluation_splits=False,
            )
        )
        self.models = {}
        self._report_progress("Finalizing loaded models")
        self.ecg_fm = self.model_loader.get_ecg_fm()

    @staticmethod
    def _supports_device_transfer(model):
        return callable(getattr(model, "to", None))

    def _move_model(self, model, device, operation):
        target = torch.device(device)
        if self._supports_device_transfer(model):
            with handle_cuda_out_of_memory(target, operation):
                model.to(target)
        return model

    def _deactivate_prediction_models(self):
        for model in self.models.values():
            self._move_model(model, torch.device("cpu"), "releasing the active model")

    def _release_prediction_models(self):
        self._deactivate_prediction_models()
        self.models.clear()
        gc.collect()
        if self.device.type == "cuda":
            with suppress(RuntimeError):
                torch.cuda.empty_cache()

    def _get_active_model(self, model_type, device=None):
        if self.model_loader is None:
            raise RuntimeError("Model resources were not initialized.")

        if model_type not in self.models:
            # Keeping only the selected model allows the previous checkpoint and its
            # CT/ECG encoders to be reclaimed before another checkpoint is loaded.
            self._release_prediction_models()
            self._report_progress(f"Loading FLOTO model: {model_type.value}")
            self.models[model_type] = self.model_loader.load_model(model_type)
        if self.ecg_fm is not None:
            self._move_model(
                self.ecg_fm,
                torch.device("cpu"),
                "releasing the ECG diagnostic model",
            )
        target = torch.device(device) if device is not None else self.device
        return self._move_model(
            self.models[model_type],
            target,
            "moving the active FLOTO model to the selected device",
        )

    def get_active_model(self, device=None):
        """Return the selected model, replacing the previous checkpoint on demand.

        Callers that continue using the returned model should prefer
        :meth:`use_active_model`, which retains coordination for the complete
        inference operation rather than only the device transition.
        """
        with self.operation_coordinator.operation():
            return self._get_active_model(self.current_data.get_type(), device)

    def get_model_for_operation(self, model_type, device=None):
        """Get a specific snapshotted checkpoint while an operation is in flight."""
        with self.operation_coordinator.operation():
            return self._get_active_model(model_type, device)

    @contextmanager
    def use_active_model(self, device=None, model_type=None):
        """Yield a prediction model without allowing concurrent device changes."""
        with self.operation_coordinator.operation():
            selected_type = (
                self.current_data.get_type() if model_type is None else model_type
            )
            yield self._get_active_model(selected_type, device)

    def get_ecg_fm(self):
        with self.operation_coordinator.operation():
            return self._get_ecg_fm()

    def _get_ecg_fm(self):
        self._deactivate_prediction_models()
        return self._move_model(
            self.ecg_fm,
            self.device,
            "moving the ECG diagnostic model to the selected device",
        )

    @contextmanager
    def use_ecg_fm(self):
        """Yield the ECG diagnostic model for one coordinated inference."""
        with self.operation_coordinator.operation():
            yield self._get_ecg_fm()
