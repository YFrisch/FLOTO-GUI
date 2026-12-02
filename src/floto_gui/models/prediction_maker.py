import logging
from contextlib import nullcontext

import numpy as np
import torch

from floto_gui.device import handle_cuda_out_of_memory

LOGGER = logging.getLogger(__name__)


class PredictionMaker:
    def __init__(self, current_data, model_service):
        self.current_data = current_data
        self.model_service = model_service
        self.model_loader = model_service.model_loader
        self.dataset = self.model_loader.get_ds()
        self.device = torch.device(getattr(model_service, "device", "cpu"))

    def get_human_readable_predictions(
        self, pred_dict: dict, class_labels: list, threshold: float = 0.85
    ):
        """
        Converts raw fairseq model output dictionary into human-readable ECG conditions.

        """
        # 1. Extract the raw logits from the classification head
        # Shape is typically (batch_size, num_classes)

        logits = pred_dict["out"]

        # 2. Apply Sigmoid to convert logits to probabilities (0.0 to 1.0)
        # Note: If your specific task was strictly single-class (mutually exclusive),
        # you would use torch.softmax(logits, dim=-1) instead.
        probs = torch.sigmoid(logits)

        # 3. Apply threshold to get binary predictions (1 for present, 0 for absent)
        binary_preds = (probs > threshold).int()

        # 4. Map the binary predictions back to human-readable string labels
        batch_size = binary_preds.shape[0]
        human_readable_results = []

        for i in range(batch_size):
            # Get the indices where the prediction is 1
            active_indices = torch.nonzero(binary_preds[i], as_tuple=True)[0].tolist()

            # Map indices to your actual class names
            diagnoses = [class_labels[idx] for idx in active_indices]

            # Store results along with their probabilities for context
            patient_result = {
                "diagnoses": diagnoses,
                "probabilities": {
                    class_labels[idx]: round(probs[i][idx].item(), 4)
                    for idx in active_indices
                },
            }
            human_readable_results.append(patient_result)

        return human_readable_results

    def result_interpreter(self, logits):

        probability = torch.sigmoid(logits).item()

        pm = 1 if probability >= 0.5 else 0

        confidence = np.abs(0.5 - probability) / 0.5 * 100

        return round(confidence, 2), pm

    def prosthesis_name_and_location_transform(self, prosthesis_name, prosthesis_size):
        return self.model_loader.get_prosthesis_encoder()(
            prosthesis_name, prosthesis_size
        )

    def _index_from_patient_id(self, patient_id, _ds):
        positions = np.flatnonzero(_ds.patient_ids.values == patient_id)
        if positions.size != 1:
            raise KeyError(
                f"Expected exactly one dataset entry for {patient_id!r}, "
                f"found {positions.size}."
            )
        return int(positions[0])

    def get_prediction(self, predict_pacemaker):
        confidence, pacemaker_class, ecg_results = 0, 0, None
        patient_id = self.current_data.get_patient().get_patient_id()
        patient_index = self._index_from_patient_id(patient_id, self.dataset)
        (data, meta), _target = self.dataset[patient_index]

        device = self.device
        LOGGER.debug("Running prediction on %s", device)

        prosthesis = self.prosthesis_name_and_location_transform(
            prosthesis_name=self.current_data.get_prosthesis(),
            prosthesis_size=self.current_data.get_size(),
        )
        if predict_pacemaker:
            use_model = getattr(self.model_service, "use_active_model", None)
            model_context = (
                use_model()
                if callable(use_model)
                else nullcontext(self.model_service.get_active_model())
            )
            with model_context as model:
                model.eval()
                with (
                    handle_cuda_out_of_memory(device, "running model prediction"),
                    torch.no_grad(),
                ):
                    logits, _ = model(
                        ct=data["ct"][None, :].to(device),
                        ecg=data["ecg"][None, :].to(device),
                        demographics=meta[None, :].to(device),
                        prosthesis_and_location=prosthesis[None, :].to(device),
                    )
                confidence, pacemaker_class = self.result_interpreter(logits)
        else:
            use_ecg_model = getattr(self.model_service, "use_ecg_fm", None)
            model_context = (
                use_ecg_model()
                if callable(use_ecg_model)
                else nullcontext(self.model_service.get_ecg_fm())
            )
            with model_context as self.ecg_model:
                self.ecg_model.eval()
                with (
                    handle_cuda_out_of_memory(device, "running ECG model prediction"),
                    torch.no_grad(),
                ):
                    pred = self.ecg_model(data["ecg"][None, :].to(device))

                ecg_results = self.get_human_readable_predictions(
                    pred, self.model_loader.ecg_classes
                )

        return confidence, pacemaker_class, ecg_results
