import numpy as np

from floto_gui.controllers.ct_controller import CTController


class FakeExplainabilityService:
    def get_ct_explanation(self):
        return {"attr": np.zeros((1, 2, 3, 4))}


def test_ct_controller(monkeypatch, current_data, patient):
    controller = CTController(
        current_data=current_data,
        explainability_service=FakeExplainabilityService(),
    )

    selected = []
    cleared = []
    checked_values = []
    explanation_results = []

    monkeypatch.setattr(controller, "select", selected.append)

    controller.clear_explanation_requested.connect(lambda: cleared.append(True))
    controller.explanation_checked_changed.connect(checked_values.append)
    controller.explanation_ready.connect(explanation_results.append)

    controller.on_patient_loaded(patient)
    controller.toggle_ct_explanation(False)

    data = {"attr": np.arange(24).reshape(1, 2, 3, 4)}
    controller._on_explanation_finished(data)

    assert controller.patient is patient
    assert isinstance(controller.explainability_service, FakeExplainabilityService)

    assert selected == ["heart_roi/heart_roi.nii.gz"]
    assert cleared == [True, True]
    assert checked_values == [False]

    assert len(explanation_results) == 1
    assert explanation_results[0].shape == (4, 3, 2)


def test_ct_controller_loads_in_background_and_reuses_cache(
    qtbot, monkeypatch, current_data, patient, tmp_path
):
    patient.folder = str(tmp_path)
    ct_path = tmp_path / "heart_roi" / "heart_roi.nii.gz"
    seg_path = tmp_path / "heart_seg" / "heart_seg.nii.gz"
    ct_path.parent.mkdir()
    seg_path.parent.mkdir()
    ct_path.touch()
    seg_path.touch()

    controller = CTController(
        current_data=current_data,
        explainability_service=FakeExplainabilityService(),
    )
    controller.patient = patient
    data = (object(), object(), np.zeros((2, 2, 2)), np.zeros((2, 2, 2)), (1, 1, 1))
    load_calls = []

    def load_visualization_data(*args, **kwargs):
        load_calls.append((args, kwargs))
        return data

    monkeypatch.setattr(
        controller.ct_service, "load_visualization_data", load_visualization_data
    )
    ready = []
    controller.ct_data_ready.connect(lambda *values: ready.append(values))

    controller.select("heart_roi/heart_roi.nii.gz")
    qtbot.waitUntil(lambda: len(ready) == 1, timeout=2000)
    qtbot.waitUntil(lambda: not controller.ct_loading_thread.is_running(), timeout=2000)

    controller.select("heart_roi/heart_roi.nii.gz")

    assert len(load_calls) == 1
    assert len(ready) == 2
