"""Checkpoint-compatible multimodal classifier definitions."""

import torch
from torch import nn

from .feature_extractors import CTFeatureExtractor, ECGFeatureExtractor
from .fusion import MultiModalCrossAttention, MultiModalFusion, SimpleMissingTokenFusion


def _require_model_inputs(
    ct: torch.Tensor | None,
    ecg: torch.Tensor | None,
    demographics: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if ct is None or ecg is None or demographics is None:
        raise ValueError("CT, ECG, and demographic inputs are required.")
    return ct, ecg, demographics


class MultiModalClassifier(nn.Module):
    """Classifier using imputation-based fusion."""

    def __init__(
        self,
        num_classes: int,
        demo_dim: int,
        ecg_fm_cfg: dict,
        wav2vec2_cfg: dict,
        dropout: float = 0.1,
        train_img_encoder: bool = False,
        train_ecg_encoder: bool = False,
        modalities: list[str] | None = None,
        reconstruction_loss_weight: float = 0.1,
        reconstruction_loss_type: str = "cosine",
        ct_feature_extractor_ckpt: str | None = None,
        ecg_feature_extractor_ckpt: str | None = None,
    ):
        if modalities is None:
            modalities = ["ct", "ecg", "demographics"]
        super().__init__()

        self.ct_feature_extractor = CTFeatureExtractor(
            ckpt_path=ct_feature_extractor_ckpt
        )
        self.ecg_feature_extractor = ECGFeatureExtractor(
            ecg_fm_cfg, wav2vec2_cfg, ckpt_path=ecg_feature_extractor_ckpt
        )

        for p in self.ct_feature_extractor.parameters():
            p.requires_grad = train_img_encoder
        for p in self.ecg_feature_extractor.parameters():
            p.requires_grad = train_ecg_encoder

        self.fusion_module = MultiModalFusion(
            ct_dim=768,
            ecg_dim=768,
            demo_dim=demo_dim,
            prosthesis_dim=768,
            hidden_dim=256,
            reconstruction_loss_weight=reconstruction_loss_weight,
            reconstruction_loss_type=reconstruction_loss_type,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(self.fusion_module.hidden_dim, num_classes)
        )

        self.modalities = modalities

    def forward(
        self,
        ct: torch.Tensor | None = None,
        ecg: torch.Tensor | None = None,
        demographics: torch.Tensor | None = None,
        prosthesis_and_location: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ct, ecg, demographics = _require_model_inputs(ct, ecg, demographics)
        ct_features = self.ct_feature_extractor(ct)
        ecg_features = self.ecg_feature_extractor(ecg)

        if "ct" not in self.modalities:
            ct_features = torch.full_like(ct_features, float("nan"))
        if "ecg" not in self.modalities:
            ecg_features = torch.full_like(ecg_features, float("nan"))
        if "demographics" not in self.modalities:
            demographics = torch.zeros_like(demographics)

        fused_features, auxiliary_outputs = self.fusion_module(
            ct_features, ecg_features, demographics, prosthesis_and_location
        )

        logits = self.classifier(fused_features)

        return logits, auxiliary_outputs


class CrossAttentionMultiModalClassifier(nn.Module):
    """Cross-attention based classifier."""

    def __init__(
        self,
        num_classes: int,
        demo_dim: int,
        ecg_fm_cfg: dict,
        wav2vec2_cfg: dict,
        dropout: float = 0.1,
        train_img_encoder: bool = False,
        train_ecg_encoder: bool = False,
        modalities: list[str] | None = None,
        use_learnable_token: bool = True,
        balance_method: str | None = None,
        ct_feature_extractor_ckpt: str | None = None,
        ecg_feature_extractor_ckpt: str | None = None,
    ):
        if modalities is None:
            modalities = ["ct", "ecg", "demographics"]
        super().__init__()

        self.ct_feature_extractor = CTFeatureExtractor(
            ckpt_path=ct_feature_extractor_ckpt
        )
        self.ecg_feature_extractor = ECGFeatureExtractor(
            ecg_fm_cfg, wav2vec2_cfg, ckpt_path=ecg_feature_extractor_ckpt
        )

        for p in self.ct_feature_extractor.parameters():
            p.requires_grad = train_img_encoder
        for p in self.ecg_feature_extractor.parameters():
            p.requires_grad = train_ecg_encoder

        self.fusion_module = MultiModalCrossAttention(
            ct_dim=768,
            ecg_dim=768,
            demo_dim=demo_dim,
            prosthesis_dim=768,
            hidden_dim=768,
            num_heads=8,
            dropout=dropout,
            use_learnable_tokens=use_learnable_token,
            balance_method=balance_method,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(self.fusion_module.hidden_dim, num_classes)
        )

        self.modalities = modalities

    def forward(
        self,
        ct: torch.Tensor | None = None,
        ecg: torch.Tensor | None = None,
        demographics: torch.Tensor | None = None,
        prosthesis_and_location: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ct, ecg, demographics = _require_model_inputs(ct, ecg, demographics)
        ct_features = self.ct_feature_extractor(ct)
        ecg_features = self.ecg_feature_extractor(ecg)

        # Disable modalities not in the list
        if "ct" not in self.modalities:
            ct_features = torch.full_like(ct_features, float("nan"))
        if "ecg" not in self.modalities:
            ecg_features = torch.full_like(ecg_features, float("nan"))
        if "demographics" not in self.modalities:
            demographics = torch.full_like(demographics, float("nan"))

        fused_features, attention_weights = self.fusion_module(
            ct_features, ecg_features, demographics, prosthesis_and_location
        )

        logits = self.classifier(fused_features)

        return logits, attention_weights


class SimpleMultiModalClassifier(nn.Module):
    """Simple classifier with missing tokens."""

    def __init__(
        self,
        num_classes: int,
        demo_dim: int,
        ecg_fm_cfg: dict,
        wav2vec2_cfg: dict,
        dropout: float = 0.1,
        train_img_encoder: bool = False,
        train_ecg_encoder: bool = False,
        modalities: list[str] | None = None,
        ct_feature_extractor_ckpt: str | None = None,
        ecg_feature_extractor_ckpt: str | None = None,
    ):
        if modalities is None:
            modalities = ["ct", "ecg", "demographics"]
        super().__init__()

        self.ct_feature_extractor = CTFeatureExtractor(
            ckpt_path=ct_feature_extractor_ckpt
        )
        self.ecg_feature_extractor = ECGFeatureExtractor(
            ecg_fm_cfg, wav2vec2_cfg, ckpt_path=ecg_feature_extractor_ckpt
        )

        for p in self.ct_feature_extractor.parameters():
            p.requires_grad = train_img_encoder
        for p in self.ecg_feature_extractor.parameters():
            p.requires_grad = train_ecg_encoder

        self.fusion_module = SimpleMissingTokenFusion(
            ct_dim=768,
            ecg_dim=768,
            demo_dim=demo_dim,
            prosthesis_dim=768,
            hidden_dim=256,
            dropout=dropout,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(self.fusion_module.hidden_dim, num_classes)
        )

        self.modalities = modalities

    def forward(
        self,
        ct: torch.Tensor | None = None,
        ecg: torch.Tensor | None = None,
        demographics: torch.Tensor | None = None,
        prosthesis_and_location: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ct, ecg, demographics = _require_model_inputs(ct, ecg, demographics)
        ct_features = self.ct_feature_extractor(ct)
        ecg_features = self.ecg_feature_extractor(ecg)

        # Disable modalities not in the list
        if "ct" not in self.modalities:
            ct_features = torch.full_like(ct_features, float("nan"))
        if "ecg" not in self.modalities:
            ecg_features = torch.full_like(ecg_features, float("nan"))
        if "demographics" not in self.modalities:
            demographics = torch.full_like(demographics, float("nan"))

        fused_features, auxiliary_outputs = self.fusion_module(
            ct_features, ecg_features, demographics, prosthesis_and_location
        )

        logits = self.classifier(fused_features)

        return logits, auxiliary_outputs
