import pytest


class FakeCurrentData:
    def __init__(self):
        self.patient = None
        self.type = None
        self.prosthesis = None
        self.size = None

    def set_patient(self, patient):
        self.patient = patient

    def get_patient(self):
        return self.patient

    def set_type(self, value):
        self.type = value

    def get_type(self):
        return self.type

    def set_prosthesis(self, value):
        self.prosthesis = value

    def get_prosthesis(self):
        return self.prosthesis

    def set_size(self, value):
        self.size = value

    def get_size(self):
        return self.size


class FakePatient:
    def __init__(
        self,
        patient_id="P001",
        folder="/tmp/patient",
        ecg_path="/tmp/patient/ecg.nii.gz",
        prosthesis="prosthesis",
        size=26,
    ):
        self.patient_id = patient_id
        self.folder = folder
        self.ecg_path = ecg_path
        self.prosthesis = prosthesis
        self.size = size

    def get_patient_id(self):
        return self.patient_id

    def get_patient_folder(self):
        return self.folder

    def get_ecg_folder(self):
        return self.ecg_path

    def get_prosthesis(self):
        return self.prosthesis

    def get_size(self):
        return self.size


@pytest.fixture
def current_data():
    return FakeCurrentData()


@pytest.fixture
def patient():
    return FakePatient()
