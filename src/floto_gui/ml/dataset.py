"""Inference dataset extracted from the federated training repository.

This module intentionally contains only the data preparation needed by the
desktop application. Federated orchestration and training remain in the
separate pacemaker-prediction repository.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset

from .prosthesis import ProsthesisEncoder


def create_modality_stratified_split(
    demographics: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    target_col: str = "discharge_pm_ops",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split patients while preserving outcome and modality proportions."""
    frame = demographics.copy()
    patterns = np.select(
        [
            frame["has_ecg"] & frame["has_ct"],
            frame["has_ecg"] & ~frame["has_ct"],
            ~frame["has_ecg"] & frame["has_ct"],
        ],
        ["both", "ecg_only", "ct_only"],
        default="none",
    )
    stratify = (
        frame[target_col].astype(str) + "_" + pd.Series(patterns, index=frame.index)
    )
    clean = frame.drop(columns=["has_ecg", "has_ct"], errors="ignore")
    try:
        return train_test_split(
            clean,
            test_size=test_size,
            stratify=stratify,
            random_state=random_state,
        )
    except ValueError:
        # Tiny evaluation cohorts may have only one member in a stratum.
        return train_test_split(clean, test_size=test_size, random_state=random_state)


class TAVIPMDataset(Dataset):
    """Loads the CT, ECG, demographics, and prosthesis model inputs."""

    def __init__(
        self,
        dataset_path: str | Path,
        demographics: pd.DataFrame,
        prosthesis_names: Sequence[str],
        features: Sequence[str],
        preprocess_values: dict,
        prosthesis_encoder: ProsthesisEncoder | None = None,
        sampler: str | None = None,
        dropna_subset: Sequence[str] | None = None,
        both_dropout: float = 0.0,
        ecg_segment_index: int = 1,
        **_unused,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.prosthesis_names = list(prosthesis_names)
        self.features = list(features)
        self.preprocess_values = preprocess_values
        self.prosthesis_encoder = prosthesis_encoder
        self.both_dropout = both_dropout
        self.ecg_segment_index = ecg_segment_index

        prepared = self.preprocess_demographics(
            demographics, dropna_subset=dropna_subset or ()
        )
        self.patient_ids = prepared["PatientID"].reset_index(drop=True)
        self.meta = prepared[self.features].reset_index(drop=True)
        self.prosthesis = prepared[["prosthesis_name", "prosthesis_size"]].reset_index(
            drop=True
        )
        self.y = prepared["discharge_pm_ops"].reset_index(drop=True)

        if sampler == "over" and len(self.y):
            indices = np.arange(len(self.y)).reshape(-1, 1)
            sampled, sampled_y = RandomOverSampler(random_state=42).fit_resample(
                indices, self.y
            )
            selected = sampled.ravel()
            self.patient_ids = self.patient_ids.iloc[selected].reset_index(drop=True)
            self.meta = self.meta.iloc[selected].reset_index(drop=True)
            self.prosthesis = self.prosthesis.iloc[selected].reset_index(drop=True)
            self.y = pd.Series(sampled_y).reset_index(drop=True)

        classes = np.unique(self.y.dropna())
        self.y_class_weights = np.ones(2, dtype=np.float32)
        if len(classes) > 1:
            weights = compute_class_weight("balanced", classes=classes, y=self.y)
            for label, weight in zip(classes.astype(int), weights, strict=True):
                if 0 <= label < len(self.y_class_weights):
                    self.y_class_weights[label] = weight

    @staticmethod
    def filter_demographics(
        dataset_path: str | Path,
        demographics: pd.DataFrame,
        _prosthesis_names: Sequence[str] | None = None,
        **_unused,
    ) -> pd.DataFrame:
        """Keep eligible patients for whom at least one input modality exists."""
        df = demographics.copy()
        if "prosthesis_name" not in df:
            df["prosthesis_name"] = "unknown"
        if "prosthesis_size" not in df:
            df["prosthesis_size"] = 0.0

        df["prosthesis_name"] = df["prosthesis_name"].replace(
            {
                "Sapien 3": "Edwards Sapien 3",
                "Edwards Sapien S4": "Edwards Sapien 3 Ultra",
            }
        )
        for column in ("admission_lung_disease", "admission_infarct"):
            if column in df:
                df[column] = df[column].replace({8.0: 5.0})

        if "discharge_pm_ops" in df:
            df = df.dropna(subset=["discharge_pm_ops"])
        if "admission_pre_pm" in df:
            df = df[df["admission_pre_pm"] == 0]

        root = Path(dataset_path)

        def has_modality(patient_id: str) -> bool:
            patient = root / str(patient_id)
            return (patient / "pre_ecg").exists() or (
                patient / "aortic_root_roi"
            ).exists()

        return df[df["PatientID"].map(has_modality)].copy()

    def preprocess_demographics(
        self, demographics: pd.DataFrame, dropna_subset: Sequence[str]
    ) -> pd.DataFrame:
        df = self.filter_demographics(
            self.dataset_path, demographics, self.prosthesis_names
        )
        existing_subset = [column for column in dropna_subset if column in df]
        if existing_subset:
            df = df.dropna(subset=existing_subset)

        for column in self.features:
            if column not in df:
                df[column] = np.nan
            stats = self.preprocess_values.get(column)
            if not stats:
                continue
            if stats["type"] == "continuous":
                std = stats.get("std", 1.0) or 1.0
                df[column] = (df[column] - stats.get("mean", 0.0)) / std
            elif stats["type"] == "category":
                df[column] = pd.Categorical(
                    df[column], categories=stats["values"]
                ).codes

        for column in ("admission_infarct", "admission_cerebro"):
            if column in df:
                df[column] = df[column].fillna(0.0)
        return df.reset_index(drop=True)

    @staticmethod
    def img_transform(image: torch.Tensor) -> torch.Tensor:
        image = torch.clamp(image, -200, 800)
        value_range = image.max() - image.min()
        if value_range > 0:
            image = (image - image.min()) / value_range
        std = image.std()
        if std > 0:
            image = (image - image.mean()) / std
        return image[None].float()

    def ecg_transform(self, ecg: np.ndarray) -> torch.Tensor:
        from ecg_transform.inp import ECGInput, ECGInputSchema
        from ecg_transform.sample import ECGMetadata, ECGSample
        from ecg_transform.t.common import (
            HandleConstantLeads,
            LinearResample,
            ReorderLeads,
        )
        from ecg_transform.t.cut import SegmentNonoverlapping
        from ecg_transform.t.scale import Standardize

        lead_order = [
            "I",
            "II",
            "III",
            "aVR",
            "aVL",
            "aVF",
            "V1",
            "V2",
            "V3",
            "V4",
            "V5",
            "V6",
        ]
        sample_rate = 500
        segment_length = sample_rate * 5
        schema = ECGInputSchema(
            sample_rate=sample_rate,
            expected_lead_order=lead_order,
            required_num_samples=segment_length,
        )
        transforms = [
            ReorderLeads(expected_order=lead_order, missing_lead_strategy="raise"),
            LinearResample(desired_sample_rate=sample_rate),
            HandleConstantLeads(strategy="zero"),
            Standardize(),
            SegmentNonoverlapping(segment_length=segment_length),
        ]
        metadata = ECGMetadata(
            sample_rate=ecg.shape[1] / 10,
            num_samples=ecg.shape[1],
            lead_names=lead_order,
            unit=None,
            input_start=0,
            input_end=ecg.shape[1],
        )
        sample = ECGSample(ECGInput(ecg, metadata), schema, transforms)
        segments = torch.from_numpy(sample.out).float()
        index = min(self.ecg_segment_index, len(segments) - 1)
        return segments[index]

    def load_ct(self, patient_id: str) -> torch.Tensor:
        try:
            path = next(
                (self.dataset_path / patient_id / "aortic_root_roi").glob("*.nii.gz")
            )
            image = sitk.GetArrayFromImage(sitk.ReadImage(path))
            return self.img_transform(torch.from_numpy(image.copy()).float())
        except (StopIteration, OSError, RuntimeError):
            return torch.full((1, 64, 64, 64), float("nan"))

    def load_ecg(self, patient_id: str) -> torch.Tensor:
        try:
            path = next((self.dataset_path / patient_id / "pre_ecg").glob("*.nii.gz"))
            ecg = sitk.GetArrayFromImage(sitk.ReadImage(path)).T
            return self.ecg_transform(ecg)
        except (StopIteration, OSError, RuntimeError, ValueError):
            return torch.full((12, 2500), float("nan"))

    def encode_prosthesis(self, name: str, size: float) -> torch.Tensor:
        if self.prosthesis_encoder is None:
            return torch.zeros(768)
        return self.prosthesis_encoder(name, size)

    def __getitem__(self, index: int):
        patient_id = str(self.patient_ids.iloc[index])
        meta = torch.tensor(self.meta.iloc[index].tolist()).float()
        target = torch.tensor(float(self.y.iloc[index])).float()
        ecg = self.load_ecg(patient_id)
        ct = self.load_ct(patient_id)
        prosthesis = self.encode_prosthesis(*self.prosthesis.iloc[index].tolist())

        if (
            self.both_dropout > 0
            and not torch.isnan(ecg).all()
            and not torch.isnan(ct).all()
            and np.random.random() < self.both_dropout
        ):
            if np.random.random() < 0.5:
                ecg = torch.full_like(ecg, float("nan"))
            else:
                ct = torch.full_like(ct, float("nan"))

        data = {
            "ecg": ecg,
            "ct": ct,
            "y_class_weights": self.y_class_weights,
            "prosthesis_and_location": prosthesis,
        }
        return (data, meta), target

    def __len__(self) -> int:
        return len(self.patient_ids)
