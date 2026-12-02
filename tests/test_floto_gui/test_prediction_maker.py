import pandas as pd
import pytest
import torch

from floto_gui.models.prediction_maker import PredictionMaker


class FakeDataset:
    patient_ids = pd.Series(["P001"])

    def __getitem__(self, index):
        assert index == 0
        data = {
            "ct": torch.zeros(1),
            "ecg": torch.zeros(1),
            "prosthesis_and_location": torch.zeros(3),
        }
        return (data, torch.zeros(1)), torch.tensor(0)


class FakeModel:
    def __init__(self):
        self.prosthesis = None

    def eval(self):
        return self

    def __call__(self, **inputs):
        self.prosthesis = inputs["prosthesis_and_location"]
        return torch.tensor([[0.0]]), {}


class FakeLoader:
    ecg_classes = []

    def __init__(self):
        self.dataset = FakeDataset()

    def get_ds(self):
        return self.dataset

    def get_prosthesis_encoder(self):
        return lambda name, size: torch.tensor([float(size), 2.0, 3.0])


class FakeModelService:
    def __init__(self):
        self.model_loader = FakeLoader()
        self.model = FakeModel()
        self.model_requests = 0

    def get_active_model(self):
        self.model_requests += 1
        return self.model


class FakePatient:
    def get_patient_id(self):
        return "P001"


class FakeCurrentData:
    def get_patient(self):
        return FakePatient()

    def get_prosthesis(self):
        return "Selected prosthesis"

    def get_size(self):
        return 26


def test_prediction_uses_selected_prosthesis_embedding():
    model_service = FakeModelService()
    maker = PredictionMaker(FakeCurrentData(), model_service)

    confidence, prediction, ecg_result = maker.get_prediction(True)

    assert confidence == 0.0
    assert prediction == 1
    assert ecg_result is None
    assert torch.equal(model_service.model.prosthesis, torch.tensor([[26.0, 2.0, 3.0]]))
    assert model_service.model_requests == 1


def test_prediction_model_is_loaded_lazily():
    model_service = FakeModelService()
    maker = PredictionMaker(FakeCurrentData(), model_service)

    assert model_service.model_requests == 0

    maker.get_prediction(True)

    assert model_service.model_requests == 1


def test_patient_lookup_rejects_unknown_id():
    maker = PredictionMaker(FakeCurrentData(), FakeModelService())

    with pytest.raises(KeyError, match="found 0"):
        maker._index_from_patient_id("unknown", maker.dataset)
