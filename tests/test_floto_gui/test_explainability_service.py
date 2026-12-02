import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from floto_gui.explainability.modality_shapley import ModalityShapleyResult
from floto_gui.explainability.occlusion import OcclusionResult
from floto_gui.services.explainability_service import (
    ExplainabilityService,
    StaleExplanationError,
)


class FakePatient:
    def __init__(self, patient_id):
        self.patient_id = patient_id

    def get_patient_id(self):
        return self.patient_id


class FakeLoader:
    dataset = "fake-dataset"

    def __init__(self, config=None):
        self.config = config or {"demographics": ["age", "sex"]}

    @staticmethod
    def checkpoint_identity(model_type):
        return {"path": str(model_type), "size": 1, "mtime_ns": 2}

    @staticmethod
    def get_prosthesis_encoder():
        return lambda prosthesis, size: torch.tensor([float(size)])


class FakeModelService:
    device = "cpu"

    def __init__(self, config=None):
        self.model_loader = FakeLoader(config)
        self.config = self.model_loader.config
        self.models = []

    def get_model_for_operation(self, model_type, device=None):
        model = (model_type, str(device))
        self.models.append(model)
        return model

    def get_active_model(self, device=None):
        return self.get_model_for_operation("active", device)


def configured_service(current_data, tmp_path, config=None):
    current_data.set_patient(FakePatient("P001"))
    current_data.set_type("federated")
    current_data.set_prosthesis("valve")
    current_data.set_size(26)
    return ExplainabilityService(
        current_data, FakeModelService(config), cache_dir=tmp_path
    )


def shapley_result(values=(0.1, -0.2, 0.3, 0.4)):
    values = np.asarray(values, dtype=float)
    return ModalityShapleyResult(
        contributions=values,
        baseline_logit=-0.5,
        patient_logit=float(-0.5 + values.sum()),
        efficiency_residual=0.0,
        coalition_logits=np.arange(16, dtype=float),
    )


def occlusion_result(shape=(2, 3)):
    return OcclusionResult(
        attribution=np.ones(shape), values=np.zeros(shape), patient_logit=0.25
    )


def test_exact_shapley_is_cached_and_exposes_efficiency(
    monkeypatch, current_data, tmp_path
):
    calls = []

    def fake_shapley(patient_id, model, dataset, device, *, prosthesis_input):
        calls.append((patient_id, model, dataset, device, prosthesis_input.clone()))
        return shapley_result()

    monkeypatch.setattr(
        "floto_gui.services.explainability_service.modality_shapley_single_patient",
        fake_shapley,
    )
    service = configured_service(current_data, tmp_path)

    first = service.get_modality_contributions()
    second = service.get_modality_contributions()

    assert first == second
    assert first["contributions"] == {
        "CT": 0.1,
        "ECG": -0.2,
        "Demographics": 0.3,
        "Prosthesis": 0.4,
    }
    assert first["efficiency_residual"] == 0
    assert len(calls) == 1
    assert calls[0][0:4] == (
        "P001",
        ("federated", "None"),
        "fake-dataset",
        torch.device("cpu"),
    )
    torch.testing.assert_close(calls[0][4], torch.tensor([26.0]))
    assert len(list(tmp_path.glob("modality_shapley_*.npz"))) == 1


def test_occlusion_methods_use_correct_settings_and_names(
    monkeypatch, current_data, tmp_path
):
    calls = []

    def fake_occlusion(*args, settings, prosthesis_input):
        calls.append((settings, prosthesis_input.clone()))
        return occlusion_result()

    monkeypatch.setattr(
        "floto_gui.services.explainability_service.ct_occlusion_single_patient",
        fake_occlusion,
    )
    monkeypatch.setattr(
        "floto_gui.services.explainability_service.ecg_occlusion_single_patient",
        fake_occlusion,
    )
    monkeypatch.setattr(
        "floto_gui.services.explainability_service.demographic_occlusion_single_patient",
        fake_occlusion,
    )
    service = configured_service(current_data, tmp_path)

    assert service.get_ct_explanation()["attr"].shape == (2, 3)
    assert service.get_ecg_explanation()["ecg"].shape == (2, 3)
    demo = service.get_demo_explanation()

    assert demo["names"] == ["age", "sex"]
    assert [type(call[0]).__name__ for call in calls] == [
        "CTOcclusionSettings",
        "ECGOcclusionSettings",
        "DemographicOcclusionSettings",
    ]
    assert all(call[1].item() == 26 for call in calls)


def test_cache_key_tracks_settings_schema_selection_and_checkpoint(
    current_data, tmp_path
):
    service = configured_service(current_data, tmp_path)
    original = service._request("ct").cache_key

    current_data.set_size(29)
    assert service._request("ct").cache_key != original
    current_data.set_size(26)
    service.demographic_names.append("weight")
    assert service._request("ct").cache_key != original

    changed = configured_service(
        current_data,
        tmp_path,
        {
            "demographics": ["age", "sex"],
            "explainability": {"occlusion": {"ct": {"stride": [4, 4, 4]}}},
        },
    )
    assert changed._request("ct").cache_key != original


def test_non_finite_occlusion_is_rejected(monkeypatch, current_data, tmp_path):
    monkeypatch.setattr(
        "floto_gui.services.explainability_service.ct_occlusion_single_patient",
        lambda *args, **kwargs: OcclusionResult(
            np.array([np.nan]), np.array([0.0]), 0.0
        ),
    )
    service = configured_service(current_data, tmp_path)

    with pytest.raises(ValueError, match="NaN or Inf"):
        service.get_ct_explanation()


def test_missing_source_values_are_allowed(monkeypatch, current_data, tmp_path):
    monkeypatch.setattr(
        "floto_gui.services.explainability_service."
        "demographic_occlusion_single_patient",
        lambda *args, **kwargs: OcclusionResult(
            np.array([0.0]), np.array([np.nan]), 0.0
        ),
    )
    service = configured_service(current_data, tmp_path)

    result = service.get_demo_explanation()

    assert np.isnan(result["values"][0])


def test_simultaneous_occlusion_requests_calculate_once(
    monkeypatch, current_data, tmp_path
):
    started = threading.Event()
    release = threading.Event()
    calls = []

    def delayed(*args, **kwargs):
        calls.append(1)
        started.set()
        assert release.wait(timeout=5)
        return occlusion_result()

    monkeypatch.setattr(
        "floto_gui.services.explainability_service.ct_occlusion_single_patient",
        delayed,
    )
    service = configured_service(current_data, tmp_path)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(service.get_ct_explanation)
        assert started.wait(timeout=5)
        second = executor.submit(service.get_ct_explanation)
        release.set()
        assert first.result()["attr"].shape == (2, 3)
        assert second.result()["attr"].shape == (2, 3)

    assert len(calls) == 1


@pytest.mark.parametrize("selection", ["patient", "model"])
def test_changed_selection_does_not_publish_in_flight_result(
    monkeypatch, current_data, tmp_path, selection
):
    started = threading.Event()
    release = threading.Event()

    def delayed(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return shapley_result()

    monkeypatch.setattr(
        "floto_gui.services.explainability_service.modality_shapley_single_patient",
        delayed,
    )
    service = configured_service(current_data, tmp_path)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(service.get_modality_contributions)
        assert started.wait(timeout=5)
        if selection == "patient":
            current_data.set_patient(FakePatient("P002"))
        else:
            current_data.set_type("munich")
        release.set()
        with pytest.raises(StaleExplanationError):
            future.result()

    assert list(tmp_path.glob("*.npz")) == []


def test_cache_is_reused_by_new_service_instance(monkeypatch, current_data, tmp_path):
    calls = []

    def fake(*args, **kwargs):
        calls.append(1)
        return occlusion_result()

    monkeypatch.setattr(
        "floto_gui.services.explainability_service.ecg_occlusion_single_patient", fake
    )
    first = configured_service(current_data, tmp_path)
    first.get_ecg_explanation()
    second = configured_service(current_data, tmp_path)
    second.get_ecg_explanation()

    assert len(calls) == 1


def test_invalid_occlusion_configuration_fails_at_service_start(current_data, tmp_path):
    config = {
        "demographics": [],
        "explainability": {"occlusion": {"ct": {"encoder_batch_size": 0}}},
    }

    with pytest.raises(ValueError, match="positive integer"):
        configured_service(current_data, tmp_path, config)
