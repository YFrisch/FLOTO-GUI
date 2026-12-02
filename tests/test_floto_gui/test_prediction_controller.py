from floto_gui.controllers.prediction_controller import PredictionController


class FakeMaker:
    def __init__(self, current_data, model_or_service):
        self.current_data = current_data
        self.model_or_service = model_or_service

    def get_prediction(self, ppm):
        return ("confidence", int(ppm), {"dependency": self.model_or_service})


class ImmediateThreadService:
    def __init__(self, parent=None):
        self.running = False

    def is_running(self):
        return self.running

    def run(self, func, on_finished, *args, **kwargs):
        on_finished(func(*args, **kwargs))
        return True


class FakeExplainabilityService:
    def get_modality_contributions(self):
        return {
            "contributions": {"CT": 0.75, "ECG": -0.25},
            "baseline_logit": -2.0,
            "patient_logit": -0.73,
            "convergence_delta": 0.0,
        }


def test_start_prediction_emits_result(monkeypatch, current_data):
    monkeypatch.setattr(
        "floto_gui.controllers.prediction_controller.PredictionMaker",
        FakeMaker,
    )

    controller = PredictionController(
        current_data=current_data,
        model_service="model-service",
        explainability_service=FakeExplainabilityService(),
    )
    controller.thread_service = ImmediateThreadService()
    controller.modality_contributions_thread = ImmediateThreadService()

    results = []
    contributions = []
    contribution_loading = []
    controller.result_ready.connect(results.append)
    controller.modality_contributions_ready.connect(contributions.append)
    controller.modality_contributions_loading_changed.connect(
        contribution_loading.append
    )

    controller.start_prediction(ppm=True)

    assert len(results) == 1
    result, ppm, diagnosis = results[0]

    assert result == "confidence"
    assert ppm == 1
    assert "dependency" in diagnosis
    assert contributions == [
        {
            "contributions": {"CT": 0.75, "ECG": -0.25},
            "baseline_logit": -2.0,
            "patient_logit": -0.73,
            "convergence_delta": 0.0,
        }
    ]
    assert contribution_loading == [True, False]


def test_modality_contribution_failure_emits_specific_error(monkeypatch, current_data):
    class FailingExplainabilityService:
        def get_modality_contributions(self):
            return RuntimeError("failed")

    monkeypatch.setattr(
        "floto_gui.controllers.prediction_controller.PredictionMaker",
        FakeMaker,
    )
    controller = PredictionController(
        current_data=current_data,
        model_service="model-service",
        explainability_service=FailingExplainabilityService(),
    )
    controller.modality_contributions_thread = ImmediateThreadService()
    errors = []
    ready = []
    controller.modality_contributions_error.connect(errors.append)
    controller.modality_contributions_ready.connect(ready.append)

    controller.start_modality_contributions()

    assert errors == ["Modality Shapley calculation failed"]
    assert ready == []
