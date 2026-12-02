from floto_gui.controllers.floto_controller import FlotoController
from floto_gui.domain.fm_type import FMType
from floto_gui.domain.prosthesis import Prosthesis


class FakePatientService:
    def __init__(self):
        self.loaded_patient = None

    def load_patient(self, patient):
        self.loaded_patient = patient
        return patient

    def create_patient(self, patient_id):
        return {"patient_id": patient_id}


class FakeCTService:
    def load_preview_slice(self, patient):
        return "ct-preview"


class FakeECGService:
    def load_preview_ecg(self, patient):
        return "ecg-preview", 500


def test_on_patient_loaded_updates_preview_and_current_data(
    qtbot, current_data, patient
):
    controller = FlotoController(FakePatientService(), current_data)
    controller.ct_service = FakeCTService()
    controller.ecg_service = FakeECGService()

    previews = []
    controller.preview_data_ready.connect(
        lambda p, ct, ecg, freq: previews.append((p, ct, ecg, freq))
    )

    controller.on_patient_loaded(patient)

    assert previews == [(patient, "ct-preview", "ecg-preview", 500)]
    assert current_data.get_prosthesis() == patient.get_prosthesis()
    assert current_data.get_size() == patient.get_size()
    assert current_data.get_type() == FMType.MULTI_SITE_TRAINING


def test_select_prosthesis_updates_data(qtbot, current_data):
    controller = FlotoController(FakePatientService(), current_data)

    controller.select_prosthesis(Prosthesis.EDWARDS_SAPIEN.value)

    assert current_data.get_prosthesis() == Prosthesis.EDWARDS_SAPIEN.value
    assert current_data.get_size() is None


def test_load_patient_uses_patient_service(current_data):
    patient_service = FakePatientService()
    controller = FlotoController(patient_service, current_data)

    controller.load_patient("P001")

    assert patient_service.loaded_patient == {"patient_id": "P001"}
