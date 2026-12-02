import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from floto_gui.explainability.integrated_gradients import (
    IntegratedGradientsResult,
    ModalityIntegratedGradientsResult,
)
from floto_gui.services.explainability_service import (
    ExplainabilityService,
    StaleExplanationError,
)


class FakePatient:
    def __init__(self, patient_id):
        self.patient_id = patient_id

    def get_patient_id(self):
        return self.patient_id


class FakeModelLoader:
    dataset = "fake-dataset"

    def __init__(self, steps=50):
        self.config = {
            "demographics": ["age", "sex"],
            "explainability": {"integrated_gradients": {"steps": steps}},
        }
        self.checkpoint_version = 1

    def checkpoint_identity(self, model_type):
        return {
            "path": f"/checkpoints/{model_type}.pt",
            "size": 100,
            "mtime_ns": self.checkpoint_version,
        }

    def get_prosthesis_encoder(self):
        return lambda _name, size: torch.tensor([float(size)])


class FakeModelService:
    device = torch.device("cuda")

    def __init__(self, steps=50):
        self.model_loader = FakeModelLoader(steps)
        self.requested_devices = []

    def get_active_model(self, device=None):
        self.requested_devices.append(device)
        return "model"


def test_integrated_gradients_are_reused(monkeypatch, current_data, tmp_path):
    calls = []

    def fake_integrated_gradients(
        patient_id,
        model,
        ds,
        device,
        modality,
        *,
        prosthesis_input,
        steps,
    ):
        calls.append((patient_id, device, modality, prosthesis_input, steps))
        shape = (2, 3, 4) if modality == "ct" else (12, 100)
        return ModalityIntegratedGradientsResult(
            attribution=np.ones(shape), values=np.zeros(shape)
        )

    monkeypatch.setattr(
        "floto_gui.services.explainability_service."
        "integrated_gradients_modality_single_patient",
        fake_integrated_gradients,
    )
    current_data.set_patient(FakePatient("P001"))
    current_data.set_type("federated")
    current_data.set_prosthesis("Example")
    current_data.set_size(26)

    service = ExplainabilityService(
        current_data, FakeModelService(), cache_dir=tmp_path
    )

    first = service.get_ct_explanation()
    second = service.get_ct_explanation()
    ecg = service.get_ecg_explanation()

    assert first["ct"].shape == (2, 3, 4)
    assert first["attr"].shape == (2, 3, 4)
    assert np.array_equal(first["ct"], second["ct"])
    assert np.array_equal(first["attr"], second["attr"])
    assert ecg["ecg"].shape == (12, 100)
    assert [(call[2], call[4]) for call in calls] == [("ct", 50), ("ecg", 50)]
    assert all(torch.equal(call[3], torch.tensor([26.0])) for call in calls)
    assert {path.name.split("_", 1)[0] for path in tmp_path.iterdir()} == {"ct", "ecg"}


def test_integrated_gradients_cache_key_tracks_all_request_inputs(
    monkeypatch, current_data, tmp_path
):
    calls = []

    def fake_integrated_gradients(*args, steps, **kwargs):
        modality = args[4]
        calls.append((modality, steps))
        return ModalityIntegratedGradientsResult(np.ones(2), np.zeros(2))

    monkeypatch.setattr(
        "floto_gui.services.explainability_service."
        "integrated_gradients_modality_single_patient",
        fake_integrated_gradients,
    )
    patient = FakePatient("P001")
    current_data.set_patient(patient)
    current_data.set_type("federated")
    current_data.set_prosthesis("A")
    current_data.set_size(23)
    model_service = FakeModelService(steps=25)
    service = ExplainabilityService(current_data, model_service, cache_dir=tmp_path)

    service.get_ct_explanation()
    current_data.set_prosthesis("B")
    service.get_ct_explanation()
    current_data.set_size(26)
    service.get_ct_explanation()
    current_data.set_type("munich")
    service.get_ct_explanation()
    model_service.model_loader.checkpoint_version = 2
    service.get_ct_explanation()
    current_data.set_patient(FakePatient("P002"))
    service.get_ct_explanation()

    assert calls == [("ct", 25)] * 6
    assert len(list(tmp_path.glob("ct_*.npz"))) == 6


def test_explanation_cache_key_tracks_demographic_schema(current_data, tmp_path):
    current_data.set_patient(FakePatient("P001"))
    current_data.set_type("federated")
    current_data.set_prosthesis("A")
    current_data.set_size(23)
    service = ExplainabilityService(
        current_data, FakeModelService(), cache_dir=tmp_path
    )

    original_key = service._request("joint").cache_key
    service.demographic_names.append("new_feature")

    assert service._request("joint").cache_key != original_key


def test_joint_cache_metadata_describes_every_baseline(current_data, tmp_path):
    service = ExplainabilityService(
        current_data, FakeModelService(), cache_dir=tmp_path
    )

    settings = service._integrated_gradients_settings("joint")

    assert settings["implementation_version"] == 3
    assert settings["baseline"] == {
        "ct": {
            "type": "gaussian_blur",
            "kernel_size": [11, 11],
            "sigma": [3.0, 3.0],
        },
        "ecg": {"type": "zeros"},
        "demographics": {"type": "zeros"},
        "prosthesis": {"type": "zeros"},
    }


def test_integrated_gradients_steps_default_to_fifty(current_data, tmp_path):
    model_service = FakeModelService()
    model_service.model_loader.config = {}

    service = ExplainabilityService(current_data, model_service, cache_dir=tmp_path)

    assert service.integrated_gradients_steps == 50


def test_integrated_gradients_steps_must_be_positive(current_data, tmp_path):
    import pytest

    with pytest.raises(ValueError, match="steps must be a positive integer"):
        ExplainabilityService(
            current_data, FakeModelService(steps=0), cache_dir=tmp_path
        )


def test_demographic_explanation_includes_configured_feature_names(
    monkeypatch, current_data, tmp_path
):
    result = IntegratedGradientsResult(
        ct_attribution=np.ones(2),
        ecg_attribution=np.ones(2),
        demographics_attribution=np.array([0.3, -0.2]),
        prosthesis_attribution=np.ones(2),
        ct=np.zeros(2),
        ecg=np.zeros(2),
        demographics=np.array([0.5, 1.0]),
        prosthesis=np.zeros(2),
    )
    monkeypatch.setattr(
        "floto_gui.services.explainability_service.integrated_gradients_single_patient",
        lambda *args, **kwargs: result,
    )
    current_data.set_patient(FakePatient("P001"))
    current_data.set_type("federated")
    current_data.set_prosthesis("Example")
    current_data.set_size(26)
    service = ExplainabilityService(
        current_data, FakeModelService(), cache_dir=tmp_path
    )

    explanation = service.get_demo_explanation()

    assert explanation["names"] == ["age", "sex"]
    assert np.array_equal(explanation["values"], np.array([0.5, 1.0]))
    assert np.array_equal(explanation["attr"], np.array([0.3, -0.2]))


def test_modality_contributions_are_signed_sums_and_reuse_joint_attributions(
    monkeypatch, current_data, tmp_path
):
    calls = []

    result = IntegratedGradientsResult(
        ct_attribution=np.array([1.0, -0.25]),
        ecg_attribution=np.array([-0.5, -0.5]),
        demographics_attribution=np.array([2.0, 0.5]),
        prosthesis_attribution=np.array([-0.1, 0.2]),
        ct=np.zeros(2),
        ecg=np.zeros(2),
        demographics=np.array([0.5, 1.0]),
        prosthesis=np.zeros(2),
    )

    def fake_integrated_gradients(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    monkeypatch.setattr(
        "floto_gui.services.explainability_service.integrated_gradients_single_patient",
        fake_integrated_gradients,
    )
    current_data.set_patient(FakePatient("P002"))
    current_data.set_type("federated")
    current_data.set_prosthesis("Example")
    current_data.set_size(26)
    model_service = FakeModelService()
    service = ExplainabilityService(current_data, model_service, cache_dir=tmp_path)

    contributions = service.get_modality_contributions()
    demographics = service.get_demo_explanation()

    assert contributions == {
        "CT": 0.75,
        "ECG": -1.0,
        "Demographics": 2.5,
        "Prosthesis": pytest.approx(0.1),
    }
    assert np.array_equal(demographics["attr"], np.array([2.0, 0.5]))
    assert len(calls) == 1
    assert len(list(tmp_path.glob("joint_*.npz"))) == 1


def test_modality_contributions_reject_non_finite_values(
    monkeypatch, current_data, tmp_path
):
    result = IntegratedGradientsResult(
        ct_attribution=np.array([np.nan]),
        ecg_attribution=np.zeros(1),
        demographics_attribution=np.zeros(1),
        prosthesis_attribution=np.zeros(1),
        ct=np.zeros(1),
        ecg=np.zeros(1),
        demographics=np.zeros(1),
        prosthesis=np.zeros(1),
    )
    monkeypatch.setattr(
        "floto_gui.services.explainability_service.integrated_gradients_single_patient",
        lambda *args, **kwargs: result,
    )
    service = _configured_service(current_data, tmp_path)

    with pytest.raises(ValueError, match="non-finite contribution"):
        service.get_modality_contributions()


def _configured_service(current_data, tmp_path):
    current_data.set_patient(FakePatient("P001"))
    current_data.set_type("federated")
    current_data.set_prosthesis("Example")
    current_data.set_size(26)
    return ExplainabilityService(current_data, FakeModelService(), cache_dir=tmp_path)


def test_simultaneous_ct_requests_calculate_once(monkeypatch, current_data, tmp_path):
    calculation_started = threading.Event()
    finish_calculation = threading.Event()
    calls = []
    expected = ModalityIntegratedGradientsResult(
        attribution=np.ones(3), values=np.zeros(3)
    )

    def fake_integrated_gradients(*args, **kwargs):
        calls.append(args[4])
        calculation_started.set()
        assert finish_calculation.wait(timeout=2)
        return expected

    monkeypatch.setattr(
        "floto_gui.services.explainability_service."
        "integrated_gradients_modality_single_patient",
        fake_integrated_gradients,
    )
    service = _configured_service(current_data, tmp_path)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = executor.submit(service.get_ct_explanation)
        assert calculation_started.wait(timeout=2)
        second_future = executor.submit(service.get_ct_explanation)
        finish_calculation.set()
        first = first_future.result(timeout=2)
        second = second_future.result(timeout=2)

    assert calls == ["ct"]
    assert first["ct"] is second["ct"]
    assert first["attr"] is second["attr"]


def test_integrated_gradients_exception_releases_every_waiter(
    monkeypatch, current_data, tmp_path
):
    calculation_started = threading.Event()
    finish_calculation = threading.Event()
    second_requested = threading.Event()
    calls = []

    def failing_integrated_gradients(*args, **kwargs):
        calls.append(args[4])
        calculation_started.set()
        assert finish_calculation.wait(timeout=2)
        raise RuntimeError("attribution failed")

    monkeypatch.setattr(
        "floto_gui.services.explainability_service."
        "integrated_gradients_modality_single_patient",
        failing_integrated_gradients,
    )
    service = _configured_service(current_data, tmp_path)

    def second_request():
        second_requested.set()
        return service.get_ct_explanation()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = executor.submit(service.get_ct_explanation)
        assert calculation_started.wait(timeout=2)
        second_future = executor.submit(second_request)
        assert second_requested.wait(timeout=2)
        finish_calculation.set()
        with pytest.raises(RuntimeError, match="attribution failed"):
            first_future.result(timeout=2)
        with pytest.raises(RuntimeError, match="attribution failed"):
            second_future.result(timeout=2)

    assert calls == ["ct", "ct"]


def test_ct_and_ecg_attributions_are_serialized(monkeypatch, current_data, tmp_path):
    ct_started = threading.Event()
    finish_ct = threading.Event()
    ecg_started = threading.Event()
    sequence = []

    def fake_integrated_gradients(*args, **kwargs):
        modality = args[4]
        sequence.append(f"{modality}:start")
        if modality == "ct":
            ct_started.set()
            assert finish_ct.wait(timeout=2)
        else:
            ecg_started.set()
        sequence.append(f"{modality}:end")
        return ModalityIntegratedGradientsResult(
            attribution=np.ones(2), values=np.zeros(2)
        )

    monkeypatch.setattr(
        "floto_gui.services.explainability_service."
        "integrated_gradients_modality_single_patient",
        fake_integrated_gradients,
    )
    service = _configured_service(current_data, tmp_path)

    with ThreadPoolExecutor(max_workers=2) as executor:
        ct_future = executor.submit(service.get_ct_explanation)
        assert ct_started.wait(timeout=2)
        ecg_future = executor.submit(service.get_ecg_explanation)
        assert not ecg_started.wait(timeout=0.1)
        finish_ct.set()
        ct_future.result(timeout=2)
        ecg_future.result(timeout=2)

    assert sequence == ["ct:start", "ct:end", "ecg:start", "ecg:end"]


def test_cache_file_is_published_atomically(monkeypatch, current_data, tmp_path):
    writing_temporary_file = threading.Event()
    finish_write = threading.Event()
    original_save = np.savez_compressed

    def delayed_save(file, **values):
        writing_temporary_file.set()
        assert finish_write.wait(timeout=2)
        return original_save(file, **values)

    monkeypatch.setattr(
        "floto_gui.services.explainability_service.np.savez_compressed",
        delayed_save,
    )
    monkeypatch.setattr(
        "floto_gui.services.explainability_service."
        "integrated_gradients_modality_single_patient",
        lambda *args, **kwargs: ModalityIntegratedGradientsResult(
            attribution=np.ones(2), values=np.zeros(2)
        ),
    )
    service = _configured_service(current_data, tmp_path)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(service.get_ct_explanation)
        assert writing_temporary_file.wait(timeout=2)
        assert list(tmp_path.glob("ct_*.npz")) == []
        assert len(list(tmp_path.glob(".*.tmp"))) == 1
        finish_write.set()
        future.result(timeout=2)

    assert len(list(tmp_path.glob("ct_*.npz"))) == 1
    assert list(tmp_path.glob(".*.tmp")) == []


@pytest.mark.parametrize("selection_change", ["patient", "model"])
def test_selection_change_does_not_publish_in_flight_result(
    monkeypatch, current_data, tmp_path, selection_change
):
    calculation_started = threading.Event()
    finish_calculation = threading.Event()

    def fake_integrated_gradients(*args, **kwargs):
        calculation_started.set()
        assert finish_calculation.wait(timeout=2)
        return ModalityIntegratedGradientsResult(
            attribution=np.ones(2), values=np.zeros(2)
        )

    monkeypatch.setattr(
        "floto_gui.services.explainability_service."
        "integrated_gradients_modality_single_patient",
        fake_integrated_gradients,
    )
    service = _configured_service(current_data, tmp_path)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(service.get_ct_explanation)
        assert calculation_started.wait(timeout=2)
        if selection_change == "patient":
            current_data.set_patient(FakePatient("P002"))
        else:
            current_data.set_type("munich")
        finish_calculation.set()
        with pytest.raises(StaleExplanationError, match="selection changed"):
            future.result(timeout=2)

    assert service._modality_attributions == {}
    assert list(tmp_path.glob("ct_*.npz")) == []


def test_selection_change_does_not_publish_joint_contributions(
    monkeypatch, current_data, tmp_path
):
    calculation_started = threading.Event()
    finish_calculation = threading.Event()
    result = IntegratedGradientsResult(
        ct_attribution=np.ones(1),
        ecg_attribution=np.ones(1),
        demographics_attribution=np.ones(1),
        prosthesis_attribution=np.ones(1),
        ct=np.zeros(1),
        ecg=np.zeros(1),
        demographics=np.zeros(1),
        prosthesis=np.zeros(1),
    )

    def fake_integrated_gradients(*args, **kwargs):
        calculation_started.set()
        assert finish_calculation.wait(timeout=2)
        return result

    monkeypatch.setattr(
        "floto_gui.services.explainability_service.integrated_gradients_single_patient",
        fake_integrated_gradients,
    )
    service = _configured_service(current_data, tmp_path)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(service.get_modality_contributions)
        assert calculation_started.wait(timeout=2)
        current_data.set_patient(FakePatient("P002"))
        finish_calculation.set()
        with pytest.raises(StaleExplanationError, match="selection changed"):
            future.result(timeout=2)

    assert service._attributions is None
    assert list(tmp_path.glob("joint_*.npz")) == []


def test_joint_contribution_waits_for_modality_attribution(
    monkeypatch, current_data, tmp_path
):
    attribution_started = threading.Event()
    finish_attribution = threading.Event()
    contribution_requested = threading.Event()
    requested_devices = []

    class TrackingModelService(FakeModelService):
        def get_active_model(self, device=None):
            requested_devices.append(torch.device(device or self.device))
            return "model"

    def fake_integrated_gradients(*args, **kwargs):
        assert args[3] == torch.device("cuda")
        attribution_started.set()
        assert finish_attribution.wait(timeout=2)
        return ModalityIntegratedGradientsResult(
            attribution=np.ones(2), values=np.zeros(2)
        )

    monkeypatch.setattr(
        "floto_gui.services.explainability_service."
        "integrated_gradients_modality_single_patient",
        fake_integrated_gradients,
    )
    joint_result = IntegratedGradientsResult(
        ct_attribution=np.ones(1),
        ecg_attribution=np.ones(1),
        demographics_attribution=np.ones(1),
        prosthesis_attribution=np.ones(1),
        ct=np.zeros(1),
        ecg=np.zeros(1),
        demographics=np.zeros(1),
        prosthesis=np.zeros(1),
    )
    monkeypatch.setattr(
        "floto_gui.services.explainability_service.integrated_gradients_single_patient",
        lambda *args, **kwargs: joint_result,
    )
    current_data.set_patient(FakePatient("P001"))
    current_data.set_type("federated")
    current_data.set_prosthesis("Example")
    current_data.set_size(26)
    service = ExplainabilityService(
        current_data, TrackingModelService(), cache_dir=tmp_path
    )

    def request_contributions():
        contribution_requested.set()
        return service.get_modality_contributions()

    with ThreadPoolExecutor(max_workers=2) as executor:
        attribution_future = executor.submit(service.get_ct_explanation)
        assert attribution_started.wait(timeout=2)
        contribution_future = executor.submit(request_contributions)
        assert contribution_requested.wait(timeout=2)
        assert len(requested_devices) == 1
        finish_attribution.set()
        attribution_future.result(timeout=2)
        assert contribution_future.result(timeout=2) == {
            "CT": 1.0,
            "ECG": 1.0,
            "Demographics": 1.0,
            "Prosthesis": 1.0,
        }

    assert requested_devices == [torch.device("cuda"), torch.device("cuda")]
