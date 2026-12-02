import numpy as np
import pandas as pd
import pytest
import torch

from floto_gui.explainability.modality_shapley import (
    modality_shapley_single_patient,
)
from floto_gui.explainability.occlusion import (
    complete_window_starts,
    ct_occlusion_single_patient,
    demographic_occlusion_single_patient,
    ecg_occlusion_single_patient,
)
from floto_gui.explainability.settings import (
    CTOcclusionSettings,
    DemographicOcclusionSettings,
    ECGOcclusionSettings,
    load_explainability_settings,
)


class SumExtractor(torch.nn.Module):
    def forward(self, values):
        return values.flatten(1).sum(dim=1).reshape(-1, 1, 1)


class SumFusion(torch.nn.Module):
    @staticmethod
    def _encode(values):
        missing = torch.isnan(values).flatten(1).all(dim=1)
        pooled = torch.nan_to_num(values).flatten(1).sum(dim=1, keepdim=True)
        pooled[missing] = 0
        return pooled

    def encode_modalities(self, ct, ecg, demographics, prosthesis):
        return [self._encode(value) for value in (ct, ecg, demographics, prosthesis)]

    @staticmethod
    def fuse_encoded_modalities(ct, ecg, demographics, prosthesis):
        fused = torch.cat((ct, ecg, demographics, prosthesis), dim=1)
        return fused, {}


class InteractionClassifier(torch.nn.Module):
    def forward(self, features):
        additive = features.sum(dim=1, keepdim=True)
        return additive + 5 * features[:, :1] * features[:, 1:2]


class LinearClassifier(torch.nn.Module):
    def forward(self, features):
        return features.sum(dim=1, keepdim=True)


class FakeModel(torch.nn.Module):
    modalities = ["ct", "ecg", "demographics"]

    def __init__(self, classifier):
        super().__init__()
        self.ct_feature_extractor = SumExtractor()
        self.ecg_feature_extractor = SumExtractor()
        self.fusion_module = SumFusion()
        self.classifier = classifier


class FakeDataset:
    patient_ids = pd.Series(["patient"])

    def __init__(self, ct, ecg, demographics, prosthesis):
        self.sample = (
            (
                {"ct": ct, "ecg": ecg, "prosthesis_and_location": prosthesis},
                demographics,
            ),
            torch.tensor(0),
        )

    def __getitem__(self, _index):
        return self.sample


def make_dataset():
    return FakeDataset(
        ct=torch.ones(1, 3, 3, 3),
        ecg=torch.ones(1, 5),
        demographics=torch.tensor([1.0, 2.0, 3.0]),
        prosthesis=torch.tensor([4.0]),
    )


def test_exact_modality_shapley_has_efficiency_and_splits_interaction():
    dataset = FakeDataset(
        ct=torch.tensor([[[[1.0]]]]),
        ecg=torch.tensor([[2.0]]),
        demographics=torch.tensor([3.0]),
        prosthesis=torch.tensor([4.0]),
    )

    result = modality_shapley_single_patient(
        "patient", FakeModel(InteractionClassifier()), dataset, "cpu"
    )

    np.testing.assert_allclose(result.contributions, [6.0, 7.0, 3.0, 4.0])
    assert result.baseline_logit == 0
    assert result.patient_logit == 20
    assert result.efficiency_residual == pytest.approx(0, abs=1e-12)
    assert len(result.coalition_logits) == 16


def test_modality_shapley_honors_prosthesis_override():
    result = modality_shapley_single_patient(
        "patient",
        FakeModel(LinearClassifier()),
        make_dataset(),
        "cpu",
        prosthesis_input=torch.tensor([10.0]),
    )

    assert result.contributions[-1] == pytest.approx(10)


def test_complete_window_starts_covers_non_divisible_edge():
    assert complete_window_starts(10, 4, 4) == (0, 4, 6)
    assert complete_window_starts(3, 8, 2) == (0,)


def test_ct_occlusion_covers_edges_and_averages_overlaps(monkeypatch):
    monkeypatch.setattr(
        "floto_gui.explainability.occlusion._ct_blurred_baseline",
        lambda ct, settings: torch.zeros_like(ct),
    )
    settings = CTOcclusionSettings(
        patch_size=(2, 2, 2), stride=(1, 1, 1), encoder_batch_size=3
    )

    result = ct_occlusion_single_patient(
        "patient",
        FakeModel(LinearClassifier()),
        make_dataset(),
        "cpu",
        settings=settings,
    )

    assert result.attribution.shape == (3, 3, 3)
    np.testing.assert_allclose(result.attribution, 8)
    np.testing.assert_allclose(result.values, 1)


def test_ecg_occlusion_covers_every_lead_and_sample():
    settings = ECGOcclusionSettings(
        sample_rate_hz=10,
        window_ms=300,
        stride_ms=200,
        encoder_batch_size=2,
    )

    result = ecg_occlusion_single_patient(
        "patient",
        FakeModel(LinearClassifier()),
        make_dataset(),
        "cpu",
        settings=settings,
    )

    assert result.attribution.shape == (1, 5)
    np.testing.assert_allclose(result.attribution, 3)


def test_demographic_occlusion_uses_normalized_zero():
    result = demographic_occlusion_single_patient(
        "patient",
        FakeModel(LinearClassifier()),
        make_dataset(),
        "cpu",
        settings=DemographicOcclusionSettings(encoder_batch_size=2),
    )

    np.testing.assert_allclose(result.attribution, [1, 2, 3])
    np.testing.assert_allclose(result.values, [1, 2, 3])


def test_explainability_settings_balanced_defaults_and_validation():
    settings = load_explainability_settings({})

    assert settings.ct.patch_size == (16, 16, 16)
    assert settings.ct.stride == (8, 8, 8)
    assert settings.ecg.window_samples == 100
    assert settings.ecg.stride_samples == 50

    with pytest.raises(ValueError, match="whole number of samples"):
        load_explainability_settings(
            {
                "explainability": {
                    "occlusion": {"ecg": {"sample_rate_hz": 333, "window_ms": 200}}
                }
            }
        )


def test_explainability_settings_reject_invalid_baseline():
    with pytest.raises(ValueError, match="must be 'zeros'"):
        load_explainability_settings(
            {"explainability": {"occlusion": {"ecg": {"baseline": "mean"}}}}
        )


@pytest.mark.parametrize(
    "occlusion, message",
    [
        ({"ct": {"patch_size": 4, "stride": 5}}, "must not exceed patch_size"),
        ({"ecg": {"window_ms": 100, "stride_ms": 200}}, "must not exceed window_ms"),
    ],
)
def test_explainability_settings_reject_coverage_gaps(occlusion, message):
    with pytest.raises(ValueError, match=message):
        load_explainability_settings({"explainability": {"occlusion": occlusion}})
