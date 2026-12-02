from pathlib import Path

import pandas as pd

from floto_gui.services.patient_service import PatientService


class FakeListener:
    def __init__(self):
        self.loaded_patient = None

    def on_patient_loaded(self, patient):
        self.loaded_patient = patient


def test_load_patient_updates_current_data(current_data):
    service = PatientService(current_data)
    patient = object()

    result = service.load_patient(patient)

    assert current_data.get_patient() is patient
    assert result is patient


def test_load_patient_notifies_listener(current_data):
    service = PatientService(current_data)
    listener = FakeListener()
    service.register_listener(listener)
    patient = object()

    service.load_patient(patient)

    assert listener.loaded_patient is patient


def test_create_patient_uses_shared_demographics(current_data, tmp_path):
    demographics = pd.DataFrame(
        [
            {
                "PatientID": "P001",
                "height": 170,
                "weight": 70,
                "sex": 1.0,
                "age": 80,
                "prosthesis_name": "Example",
                "prosthesis_size": 26,
                "discharge_pm_ops": 1,
            }
        ]
    )
    service = PatientService(current_data, tmp_path, demographics)

    patient = service.create_patient("P001")

    assert patient.get_patient_folder() == str(Path(tmp_path) / "P001")
    assert patient.get_modalities()["sex"] == "male"
    assert patient.get_discharge_pm() == 1


def test_get_available_patient_ids_discovers_eligible_dataset_directories(
    current_data, tmp_path
):
    for name in ("P010", "P002", "not-in-demographics"):
        (tmp_path / name).mkdir()
    (tmp_path / "README.txt").write_text("not a patient", encoding="utf-8")
    demographics = pd.DataFrame(
        [{"PatientID": "P002"}, {"PatientID": "P010"}, {"PatientID": "missing"}]
    )
    service = PatientService(current_data, tmp_path, demographics)

    assert service.get_available_patient_ids() == ["P002", "P010"]


def test_create_patient_accepts_numeric_demographic_ids(current_data, tmp_path):
    demographics = pd.DataFrame(
        [
            {
                "PatientID": 123,
                "height": 170,
                "weight": 70,
                "sex": 1.0,
                "age": 80,
                "prosthesis_name": "Example",
                "prosthesis_size": 26,
                "discharge_pm_ops": 1,
            }
        ]
    )
    service = PatientService(current_data, tmp_path, demographics)

    patient = service.create_patient("123")

    assert patient.get_patient_id() == "123"
    assert patient.get_patient_folder() == str(tmp_path / "123")
