from floto_gui.services.prediction_service import PredictionService


class FakeModelService:
    def get_active_model(self):
        return "active-model"


class FakePredictionMaker:
    def __init__(self, current_data, model_or_service):
        self.current_data = current_data
        self.model_or_service = model_or_service

    def get_prediction(self, ppm):
        return (
            "result",
            int(ppm),
            {"dependency": self.model_or_service},
        )


def test_prediction_service_forwards_prediction(monkeypatch, current_data):
    monkeypatch.setattr(
        "floto_gui.services.prediction_service.PredictionMaker",
        FakePredictionMaker,
    )

    model_service = FakeModelService()
    service = PredictionService(current_data, model_service)

    result = service.get_prediction(ppm=True)

    assert result[0] == "result"
    assert result[1] == 1
    assert result[2]["dependency"] in (model_service, "active-model")
