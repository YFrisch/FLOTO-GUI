import logging

from PyQt5.QtCore import QObject, pyqtSignal

from floto_gui.services.ecg_service import ECGService
from floto_gui.services.thread_service import ThreadService

LOGGER = logging.getLogger(__name__)


class ECGController(QObject):
    """Coordinates ECG visualization, prediction and explainability."""

    ecg_ready = pyqtSignal(object, object)
    reset_measurement_requested = pyqtSignal()
    diagnoses_ready = pyqtSignal(object)
    prediction_loading_changed = pyqtSignal(bool)
    explanation_loading_changed = pyqtSignal(bool)
    explanation_checked_changed = pyqtSignal(bool)
    explanation_ready = pyqtSignal(object)
    clear_explanation_requested = pyqtSignal()
    clear_diagnoses_requested = pyqtSignal()

    def __init__(self, current_data, explainability_service, parent=None):
        super().__init__(parent)
        self.current_data = current_data
        self.ecg_service = ECGService()
        self.prediction_thread = ThreadService(self)
        self.explainability_thread = ThreadService(self)
        self.explainability_service = explainability_service
        self.patient = None

    def on_patient_loaded(self, patient):
        # Load the ECG of the selected patient.
        self.patient = patient
        self.clear_explanation_requested.emit()
        self.explanation_checked_changed.emit(False)
        self.clear_diagnoses_requested.emit()

        ecg, freq = self.ecg_service.load_ecg(patient.get_ecg_folder())
        if ecg is None:
            return

        self.ecg_ready.emit(ecg, freq)
        self.reset_measurement_requested.emit()

    def toggle_ecg_explanation(self, checked):
        # Start or hide the ECG explainability view.
        if self.current_data is None:
            self.explanation_checked_changed.emit(False)
            return

        if not checked:
            self.clear_explanation_requested.emit()
            return

        if self.explainability_thread.is_running():
            return

        self.explanation_loading_changed.emit(True)
        started = self.explainability_thread.run(
            self.explainability_service.get_ecg_explanation,
            self._on_ecg_explanation_finished,
        )
        if not started:
            self.explanation_loading_changed.emit(False)

    def _on_ecg_explanation_finished(self, data):
        # Forward the calculated ECG occlusion map.
        self.explanation_loading_changed.emit(False)

        if isinstance(data, Exception):
            LOGGER.error("ECG explanation failed: %s", data)
            self.explanation_checked_changed.emit(False)
            return

        self.explanation_ready.emit(data["attr"])

    def _on_prediction_finished(self, worker_output):
        # Display the predicted ECG diagnoses.
        self.prediction_loading_changed.emit(False)

        if isinstance(worker_output, Exception):
            LOGGER.error("ECG prediction failed: %s", worker_output)
            return

        _result, _pm, diagnosis_dict = worker_output
        try:
            probabilities = diagnosis_dict[0]["probabilities"]
            self.diagnoses_ready.emit(probabilities)
        except (IndexError, KeyError, TypeError) as error:
            LOGGER.error("Invalid ECG diagnosis result: %s", error)
