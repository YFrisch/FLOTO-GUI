import numpy as np

from floto_gui.controllers.ecg_controller import ECGController


class FakeECGService:
    def load_ecg(self, path):
        return np.ones((12, 10000), dtype=float), 1000


class FakeExplainabilityService:
    def get_ecg_explanation(self):
        return {"attr": np.zeros((12, 10000))}


def test_patient_load_emits_ecg_and_reset(qtbot, current_data, patient):
    controller = ECGController(
        current_data=current_data,
        explainability_service=FakeExplainabilityService(),
    )
    controller.ecg_service = FakeECGService()

    ready = []
    reset = []

    controller.ecg_ready.connect(lambda ecg, freq: ready.append((ecg, freq)))
    controller.reset_measurement_requested.connect(lambda: reset.append(True))

    controller.on_patient_loaded(patient)

    assert len(ready) == 1
    assert ready[0][0].shape == (12, 10000)
    assert ready[0][1] == 1000
    assert reset == [True]


def test_toggle_ecg_explanation_activation(qtbot, current_data, patient):
    controller = ECGController(
        current_data=current_data,
        explainability_service=FakeExplainabilityService(),
    )
    controller.ecg_service = FakeECGService()

    class MockThread:
        def is_running(self):
            return False

        def run(self, func, callback):
            self.callback = callback
            return True

    controller.explainability_thread = MockThread()

    loading_signals = []
    controller.explanation_loading_changed.connect(loading_signals.append)

    controller.on_patient_loaded(patient)

    controller.toggle_ecg_explanation(checked=True)

    assert loading_signals == [True]

    assert controller.explainability_service is not None
