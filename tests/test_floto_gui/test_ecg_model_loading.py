import torch
from torch import nn

from floto_gui.ml import feature_extractors
from floto_gui.ml.feature_extractors import (
    ECGDiagnosticClassifier,
    ECGFeatureExtractor,
)
from floto_gui.ml.loading import TrainingMode, load_model


class FakeECGEncoder(nn.Module):
    def __init__(self, _cfg):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))


class FakeFinetuningModel(nn.Module):
    def __init__(self, _cfg, encoder):
        super().__init__()
        self.encoder = encoder
        self.final_dropout = nn.Identity()


class FakeClassificationModel(FakeFinetuningModel):
    def __init__(self, cfg, encoder):
        super().__init__(cfg, encoder)
        self.proj = nn.Linear(1, cfg.num_labels)

    def forward(self, source):
        return {"out": self.proj(source)}


def patch_ecg_models(monkeypatch):
    monkeypatch.setattr(feature_extractors, "Wav2Vec2CMSCModel", FakeECGEncoder)
    monkeypatch.setattr(
        feature_extractors, "ECGTransformerFinetuningModel", FakeFinetuningModel
    )
    monkeypatch.setattr(
        feature_extractors,
        "ECGTransformerClassificationModel",
        FakeClassificationModel,
    )


def test_feature_extractor_loads_encoder_and_ignores_legacy_26_label_head(
    tmp_path, monkeypatch
):
    patch_ecg_models(monkeypatch)
    checkpoint_path = tmp_path / "ecg_features.pt"
    torch.save(
        {
            "model": {
                "encoder.weight": torch.tensor([3.0]),
                "proj.weight": torch.zeros(26, 1),
                "proj.bias": torch.zeros(26),
            }
        },
        checkpoint_path,
    )

    extractor = ECGFeatureExtractor({}, {}, ckpt_path=checkpoint_path)

    assert torch.equal(extractor.ecg_fm.encoder.weight, torch.tensor([3.0]))
    assert not hasattr(extractor.ecg_fm, "proj")


def test_diagnostic_classifier_loads_configured_17_label_head(tmp_path, monkeypatch):
    patch_ecg_models(monkeypatch)
    checkpoint_path = tmp_path / "ecg_diagnostics.pt"
    torch.save(
        {
            "model": {
                "encoder.weight": torch.tensor([5.0]),
                "proj.weight": torch.ones(17, 1),
                "proj.bias": torch.arange(17, dtype=torch.float32),
            }
        },
        checkpoint_path,
    )

    classifier = ECGDiagnosticClassifier(
        {"num_labels": 26}, {}, num_labels=17, ckpt_path=checkpoint_path
    )

    assert classifier.ecg_fm.proj.out_features == 17
    assert torch.equal(classifier.ecg_fm.encoder.weight, torch.tensor([5.0]))
    assert classifier(torch.ones(1, 1))["out"].shape == (1, 17)


def test_diagnostic_classifier_rejects_checkpoint_label_mismatch(tmp_path, monkeypatch):
    patch_ecg_models(monkeypatch)
    checkpoint_path = tmp_path / "wrong_diagnostics.pt"
    torch.save(
        {
            "model": {
                "encoder.weight": torch.tensor([5.0]),
                "proj.weight": torch.ones(26, 1),
                "proj.bias": torch.zeros(26),
            }
        },
        checkpoint_path,
    )

    try:
        ECGDiagnosticClassifier(
            {"num_labels": 26}, {}, num_labels=17, ckpt_path=checkpoint_path
        )
    except ValueError as error:
        assert "provides 26 labels" in str(error)
        assert "17 ECG class names" in str(error)
    else:
        raise AssertionError("Expected an ECG label-count mismatch")


def test_floto_loader_accepts_legacy_ecg_projection_keys(tmp_path, monkeypatch):
    class FakeFlotoModel(nn.Module):
        def __init__(self, **_kwargs):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))

    ecg_config_path = tmp_path / "ecg.yaml"
    wav2vec_config_path = tmp_path / "wav2vec.yaml"
    ecg_config_path.write_text("{}\n", encoding="utf-8")
    wav2vec_config_path.write_text("{}\n", encoding="utf-8")
    checkpoint_path = tmp_path / "floto.pt"
    torch.save(
        {
            "model": {
                "weight": torch.tensor([7.0]),
                "ecg_feature_extractor.ecg_fm.proj.weight": torch.zeros(26, 1),
                "ecg_feature_extractor.ecg_fm.proj.bias": torch.zeros(26),
            }
        },
        checkpoint_path,
    )
    monkeypatch.setattr(
        "floto_gui.ml.loading.SimpleMultiModalClassifier", FakeFlotoModel
    )
    progress_messages = []

    model = load_model(
        ckpt_path=str(checkpoint_path),
        demographic_features=[],
        ecg_fm_cfg_path=str(ecg_config_path),
        wav2vec2_cfg_path=str(wav2vec_config_path),
        ecg_ft_extr_ckpt="unused-ecg.pt",
        ct_ft_extr_ckpt="unused-ct.pt",
        training_mode=TrainingMode.SIMPLE_MISSING_TOKEN,
        progress=progress_messages.append,
    )

    assert torch.equal(model.weight, torch.tensor([7.0]))
    assert progress_messages == [
        "Reading FLOTO model configuration",
        "Constructing simple model architecture",
        "Reading checkpoint: floto.pt",
        "Applying checkpoint weights: floto.pt",
    ]
