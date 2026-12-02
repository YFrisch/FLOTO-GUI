from PyQt5.QtCore import QObject, pyqtSignal

from floto_gui.domain.patient import Patient


class PatientService(QObject):
    """Stores the active patient and publishes patient changes."""

    patient_loaded = pyqtSignal(object)

    def __init__(self, current_data, dataset_path=None, demographics=None, parent=None):
        super().__init__(parent)
        self.current_data = current_data
        self.dataset_path = dataset_path
        self.demographics = demographics

    def get_available_patient_ids(self) -> list[str]:
        """Return sorted patient IDs represented by directories in the dataset."""
        if self.dataset_path is None:
            raise RuntimeError("PatientService has no configured dataset path.")

        patient_ids = {
            entry.name for entry in self.dataset_path.iterdir() if entry.is_dir()
        }
        if self.demographics is not None:
            demographic_ids = set(self.demographics["PatientID"].astype(str))
            patient_ids &= demographic_ids
        return sorted(patient_ids)

    def create_patient(self, patient_id: str) -> Patient:
        """Create a patient from resources already loaded by ``ModelService``."""
        if self.dataset_path is None or self.demographics is None:
            raise RuntimeError("PatientService has no configured patient resources.")

        patient_id = str(patient_id)
        matches = self.demographics[
            self.demographics["PatientID"].astype(str) == patient_id
        ]
        if matches.empty:
            raise KeyError(f"Unknown patient ID: {patient_id}")
        record = matches.iloc[0].to_dict()
        return Patient(patient_id, self.dataset_path / patient_id, record)

    def load_patient(self, patient):
        """Set the active patient and notify all connected components."""
        self.current_data.set_patient(patient)
        loaded_patient = self.current_data.get_patient()
        self.patient_loaded.emit(loaded_patient)
        return loaded_patient

    def register_listener(self, listener):
        """Compatibility helper for older code using listener registration."""
        self.patient_loaded.connect(listener.on_patient_loaded)
