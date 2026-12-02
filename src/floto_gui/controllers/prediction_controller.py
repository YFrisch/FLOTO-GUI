import logging

from PyQt5.QtCore import QObject, pyqtSignal

from floto_gui.device import CudaOutOfMemoryError
from floto_gui.models.prediction_maker import PredictionMaker
from floto_gui.services.thread_service import ThreadService

LOGGER = logging.getLogger(__name__)


class PredictionController(QObject):
    """Runs predictions and modality attributions in background threads."""

    loading_changed = pyqtSignal(bool)
    result_ready = pyqtSignal(object)
    error = pyqtSignal(str)

    modality_contributions_loading_changed = pyqtSignal(bool)
    modality_contributions_ready = pyqtSignal(object)
    modality_contributions_error = pyqtSignal(str)

    def __init__(
        self,
        current_data,
        model_service,
        explainability_service,
        parent=None,
    ):
        super().__init__(parent)
        self.current_data = current_data
        self.model_service = model_service

        self._maker = PredictionMaker(current_data, self.model_service)
        self.thread_service = ThreadService(self)

        self._explainability_service = explainability_service
        self.modality_contributions_thread = ThreadService(self)

        if hasattr(self.current_data, "type_changed"):
            self.current_data.type_changed.connect(self._on_model_changed)

    def _on_model_changed(self, new_type):
        if self.model_service is not None:
            self._maker = PredictionMaker(self.current_data, self.model_service)

    def start_prediction(self, ppm=True):
        if self.thread_service.is_running():
            return
        self._has_predicted = True
        self.loading_changed.emit(True)
        started = self.thread_service.run(
            self._maker.get_prediction, self._on_finished, ppm
        )
        if not started:
            self.loading_changed.emit(False)

    def reset(self):
        self._has_predicted = False

    def _on_finished(self, worker_output):
        # Forward the prediction result to the GUI.
        self.loading_changed.emit(False)

        if isinstance(worker_output, Exception):
            LOGGER.error("Prediction failed: %s", worker_output)
            message = (
                str(worker_output)
                if isinstance(worker_output, CudaOutOfMemoryError)
                else "Calculation failed"
            )
            self.error.emit(message)
            return

        result, pm, diagnosis_dict = worker_output
        self.result_ready.emit((result, pm, diagnosis_dict))

        self.start_modality_contributions()

    def start_modality_contributions(self):
        if self.modality_contributions_thread.is_running():
            return

        self.modality_contributions_loading_changed.emit(True)
        started = self.modality_contributions_thread.run(
            self._explainability_service.get_modality_contributions,
            self._on_modality_contributions_finished,
        )
        if not started:
            self.modality_contributions_loading_changed.emit(False)

    def _on_modality_contributions_finished(self, worker_output):
        self.modality_contributions_loading_changed.emit(False)

        if isinstance(worker_output, Exception):
            LOGGER.error("Modality contribution calculation failed: %s", worker_output)
            self.modality_contributions_error.emit(
                "Modality contribution calculation failed"
            )
            return

        self.modality_contributions_ready.emit(worker_output)
