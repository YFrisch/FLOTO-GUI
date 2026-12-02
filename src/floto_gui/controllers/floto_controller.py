from PyQt5.QtCore import QObject, pyqtSignal

from floto_gui.domain.fm_type import FMType
from floto_gui.domain.prosthesis import Prosthesis
from floto_gui.services.ct_service import CTService
from floto_gui.services.ecg_service import ECGService


class FlotoController(QObject):
    """Coordinates the main FLOTO overview window."""

    loading_requested = pyqtSignal(str)
    hide_loading_requested = pyqtSignal()
    close_patient_dialog_requested = pyqtSignal()
    preview_data_ready = pyqtSignal(object, object, object, object)
    active_prosthesis_changed = pyqtSignal(object)
    prosthesis_update_requested = pyqtSignal()
    prediction_clear_requested = pyqtSignal()
    left_bar_reload_requested = pyqtSignal()
    training_selection_clear_requested = pyqtSignal()
    explainability_viewer_setup_requested = pyqtSignal()

    def __init__(self, patient_service, current_data, parent=None):
        super().__init__(parent)
        self.current_data = current_data
        self.patient_service = patient_service
        self.ct_service = CTService()
        self.ecg_service = ECGService()

    def load_patient(self, patient_id):
        # Create and load the selected patient.
        self.loading_requested.emit("Loading patient data, please wait...")
        self.close_patient_dialog_requested.emit()

        patient = self.patient_service.create_patient(patient_id)
        self.patient_service.load_patient(patient)

        self.hide_loading_requested.emit()

    def on_patient_loaded(self, patient):
        ct_preview = self.ct_service.load_preview_slice(patient)
        ecg_preview, ecg_freq = self.ecg_service.load_preview_ecg(patient)
        self.preview_data_ready.emit(patient, ct_preview, ecg_preview, ecg_freq)

        self.prediction_clear_requested.emit()

        self.current_data.set_prosthesis(patient.get_prosthesis())
        self.current_data.set_size(patient.get_size())

        prosthesis_index = self._prosthesis_to_index(patient.get_prosthesis())
        if prosthesis_index is not None:
            self.active_prosthesis_changed.emit(prosthesis_index)

        self.prosthesis_update_requested.emit()
        self.left_bar_reload_requested.emit()
        self.training_selection_clear_requested.emit()
        self.current_data.set_type(FMType.MULTI_SITE_TRAINING)
        self.explainability_viewer_setup_requested.emit()

    def _prosthesis_to_index(self, prosthesis_value):
        # Map a prosthesis to its corresponding button index.
        mapping = {
            Prosthesis.EDWARDS_SAPIEN.value: 2,
            Prosthesis.MEDTRONIC_COREVALVE_EVOLUT.value: 3,
            Prosthesis.BOSTON_SCIENTIFIC_LOTUS.value: 4,
            Prosthesis.BOSTON_SCIENTIFIC_ACURATE.value: 5,
            Prosthesis.ABBOTT_PORTICO.value: 6,
        }
        return mapping.get(prosthesis_value)

    def select_prosthesis(self, value):
        self.current_data.set_prosthesis(value)
        self.current_data.set_size(None)
        prosthesis_index = self._prosthesis_to_index(value)
        if prosthesis_index is not None:
            self.active_prosthesis_changed.emit(prosthesis_index)
        self.prosthesis_update_requested.emit()

    def select_type(self, type_value):
        self.current_data.set_type(type_value)

    def select_size(self, size):
        self.current_data.set_size(size)
        self.prosthesis_update_requested.emit()
