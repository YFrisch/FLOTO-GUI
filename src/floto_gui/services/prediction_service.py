from floto_gui.models.prediction_maker import PredictionMaker


class PredictionService:
    """Runs model inference for the selected patient."""

    def __init__(self, current_data, model_service):
        self.current_data = current_data
        self.model_service = model_service
        self._maker = PredictionMaker(current_data, self.model_service)

    def get_prediction(self, ppm: bool):
        # Start the model prediction.
        return self._maker.get_prediction(ppm)
