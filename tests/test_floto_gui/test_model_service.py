import threading
from concurrent.futures import ThreadPoolExecutor

from floto_gui.domain.fm_type import FMType
from floto_gui.services import model_service as model_service_module
from floto_gui.services.model_service import ModelService


class FakeCurrentData:
    def __init__(self, model_type):
        self.model_type = model_type

    def get_type(self):
        return self.model_type


def test_load_models_defers_prediction_checkpoints(monkeypatch):
    messages = []
    loaded_types = []
    split_settings = []

    class FakeModelLoader:
        def __init__(self, progress=None, prepare_evaluation_splits=None):
            split_settings.append(prepare_evaluation_splits)
            if progress is not None:
                progress("Loading a shared resource")

        def load_model(self, model_type):
            loaded_types.append(model_type)
            return f"model:{model_type.value}"

        def get_ecg_fm(self):
            return "diagnostic-model"

    monkeypatch.setattr(model_service_module, "ModelLoader", FakeModelLoader)
    current_data = FakeCurrentData(FMType.MULTI_SITE_TRAINING)
    service = ModelService(current_data=current_data)

    service.load_models(progress=messages.append)

    assert messages == [
        "Loading shared datasets and encoders",
        "Loading a shared resource",
        "Finalizing loaded models",
    ]
    assert loaded_types == []
    assert split_settings == [False]
    assert service.models == {}
    assert service.ecg_fm == "diagnostic-model"

    assert service.get_active_model() == "model:multi site"
    assert loaded_types == [FMType.MULTI_SITE_TRAINING]


def test_get_active_model_retains_only_selected_checkpoint(monkeypatch):
    loaded_types = []

    class FakeModelLoader:
        def __init__(self, progress=None, prepare_evaluation_splits=None):
            pass

        def load_model(self, model_type):
            loaded_types.append(model_type)
            return object()

        def get_ecg_fm(self):
            return object()

    monkeypatch.setattr(model_service_module, "ModelLoader", FakeModelLoader)
    current_data = FakeCurrentData(FMType.MULTI_SITE_TRAINING)
    service = ModelService(current_data)
    service.load_models()

    federated_model = service.get_active_model()
    assert service.get_active_model() is federated_model
    assert loaded_types == [FMType.MULTI_SITE_TRAINING]

    current_data.model_type = FMType.SINGLE_SITE_TRAINING_MUNICH
    munich_model = service.get_active_model()

    assert munich_model is not federated_model
    assert loaded_types == [
        FMType.MULTI_SITE_TRAINING,
        FMType.SINGLE_SITE_TRAINING_MUNICH,
    ]
    assert service.models == {FMType.SINGLE_SITE_TRAINING_MUNICH: munich_model}


def test_only_active_model_is_kept_on_selected_device(monkeypatch):
    loaded_models = []

    class TrackingModel:
        def __init__(self, name):
            self.name = name
            self.moves = []

        def to(self, device):
            self.moves.append(str(device))
            return self

    class FakeModelLoader:
        def __init__(self, progress=None, prepare_evaluation_splits=None):
            self.ecg_model = TrackingModel("ecg")

        def load_model(self, model_type):
            model = TrackingModel(model_type.value)
            loaded_models.append(model)
            return model

        def get_ecg_fm(self):
            return self.ecg_model

    monkeypatch.setattr(model_service_module, "ModelLoader", FakeModelLoader)
    current_data = FakeCurrentData(FMType.MULTI_SITE_TRAINING)
    service = ModelService(current_data, device="cuda")
    service.load_models()

    federated = service.get_active_model()
    current_data.model_type = FMType.SINGLE_SITE_TRAINING_MUNICH
    munich = service.get_active_model()

    assert federated.moves == ["cuda", "cpu"]
    assert munich.moves == ["cuda"]
    assert service.ecg_fm.moves == ["cpu", "cpu"]
    assert service.models == {FMType.SINGLE_SITE_TRAINING_MUNICH: munich}


def test_ecg_activation_moves_prediction_model_back_to_cpu(monkeypatch):
    class TrackingModel:
        def __init__(self):
            self.moves = []

        def to(self, device):
            self.moves.append(str(device))
            return self

    prediction_model = TrackingModel()
    ecg_model = TrackingModel()

    class FakeModelLoader:
        def __init__(self, progress=None, prepare_evaluation_splits=None):
            pass

        def load_model(self, model_type):
            return prediction_model

        def get_ecg_fm(self):
            return ecg_model

    monkeypatch.setattr(model_service_module, "ModelLoader", FakeModelLoader)
    service = ModelService(FakeCurrentData(FMType.MULTI_SITE_TRAINING), device="cuda")
    service.load_models()

    service.get_active_model()
    service.get_ecg_fm()

    assert prediction_model.moves == ["cuda", "cpu"]
    assert ecg_model.moves == ["cpu", "cuda"]


def test_ecg_transition_waits_for_active_prediction_operation(monkeypatch):
    prediction_in_use = threading.Event()
    release_prediction = threading.Event()
    ecg_transition_started = threading.Event()

    class TrackingModel:
        def __init__(self, name):
            self.name = name
            self.moves = []

        def to(self, device):
            self.moves.append(str(device))
            if self.name == "ecg" and str(device) == "cuda":
                ecg_transition_started.set()
            return self

    prediction_model = TrackingModel("prediction")
    ecg_model = TrackingModel("ecg")

    class FakeModelLoader:
        def __init__(self, progress=None, prepare_evaluation_splits=None):
            pass

        def load_model(self, model_type):
            return prediction_model

        def get_ecg_fm(self):
            return ecg_model

    monkeypatch.setattr(model_service_module, "ModelLoader", FakeModelLoader)
    service = ModelService(FakeCurrentData(FMType.MULTI_SITE_TRAINING), device="cuda")
    service.load_models()

    def use_prediction():
        with service.use_active_model() as model:
            assert model is prediction_model
            prediction_in_use.set()
            assert release_prediction.wait(timeout=2)

    with ThreadPoolExecutor(max_workers=2) as executor:
        prediction_future = executor.submit(use_prediction)
        assert prediction_in_use.wait(timeout=2)
        ecg_future = executor.submit(service.get_ecg_fm)
        assert not ecg_transition_started.wait(timeout=0.1)
        assert prediction_model.moves == ["cuda"]
        release_prediction.set()
        prediction_future.result(timeout=2)
        assert ecg_future.result(timeout=2) is ecg_model

    assert prediction_model.moves == ["cuda", "cpu"]
    assert ecg_model.moves == ["cpu", "cuda"]
