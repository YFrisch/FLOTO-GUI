"""Backend boundary between the application and FLOTO model implementation."""

from typing import Protocol

import pandas as pd
import torch

from .dataset import TAVIPMDataset
from .feature_extractors import ECGDiagnosticClassifier
from .loading import load_model


class PredictionBackend(Protocol):
    """Operations the GUI requires from a prediction implementation."""

    def filter_demographics(self, dataset_path, demographics, prosthesis_names): ...

    def create_dataset(self, **kwargs): ...

    def create_ecg_classifier(self, **kwargs) -> torch.nn.Module: ...

    def load_prediction_model(self, **kwargs) -> torch.nn.Module: ...


class FlotoBackend:
    """Default backend backed by the local FLOTO inference implementation."""

    def filter_demographics(
        self, dataset_path, demographics: pd.DataFrame, prosthesis_names
    ) -> pd.DataFrame:
        return TAVIPMDataset.filter_demographics(
            dataset_path, demographics, prosthesis_names
        )

    def create_dataset(self, **kwargs) -> TAVIPMDataset:
        return TAVIPMDataset(**kwargs)

    def create_ecg_classifier(self, **kwargs) -> ECGDiagnosticClassifier:
        return ECGDiagnosticClassifier(**kwargs)

    def load_prediction_model(self, **kwargs) -> torch.nn.Module:
        return load_model(**kwargs)
