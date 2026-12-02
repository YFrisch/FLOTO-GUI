"""Lightweight multimodal fusion using learnable missing-value tokens."""

import torch
from torch import nn

from .tensor_utils import standardize


class SimpleMissingTokenFusion(nn.Module):
    """Simple fusion with learnable missing tokens."""

    def __init__(
        self,
        ct_dim: int = 768,
        ecg_dim: int = 768,
        demo_dim: int = 64,
        prosthesis_dim: int = 768,
        hidden_dim: int = 768,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.prosthesis_dim = prosthesis_dim

        # Project all modalities to the same dimension.
        self.ct_proj = nn.Linear(ct_dim, hidden_dim)
        self.ecg_proj = nn.Linear(ecg_dim, hidden_dim)
        self.demo_proj = nn.Linear(demo_dim, hidden_dim)
        self.prosthesis_proj = nn.Linear(prosthesis_dim, hidden_dim)

        # Learnable missing tokens
        self.ct_missing_token = nn.Parameter(torch.randn(1, hidden_dim))
        self.ecg_missing_token = nn.Parameter(torch.randn(1, hidden_dim))
        self.demo_missing_token = nn.Parameter(torch.randn(1, hidden_dim))
        self.prosthesis_missing_token = nn.Parameter(torch.randn(1, hidden_dim))

        # Final fusion
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(
        self,
        ct_features: torch.Tensor | None,
        ecg_features: torch.Tensor | None,
        demographics: torch.Tensor | None,
        prosthesis_and_location: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        encoded = self.encode_modalities(
            ct_features, ecg_features, demographics, prosthesis_and_location
        )
        return self.fuse_encoded_modalities(*encoded)

    def fuse_encoded_modalities(self, ct_feat, ecg_feat, demo_feat, pros_feat):
        concatenated = torch.cat([ct_feat, ecg_feat, demo_feat, pros_feat], dim=-1)
        fused_features = self.fusion(concatenated)
        return fused_features, {"dummy": concatenated.new_zeros(())}

    @staticmethod
    def _replace_missing(features, missing, token):
        features = features.clone()
        features[missing] = token.expand(missing.sum(), -1)
        return features

    def encode_modalities(
        self,
        ct_features: torch.Tensor | None,
        ecg_features: torch.Tensor | None,
        demographics: torch.Tensor | None,
        prosthesis_and_location: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        if ct_features is None or ecg_features is None or demographics is None:
            raise ValueError("CT, ECG, and demographic features are required.")

        batch_size = ct_features.size(0)

        ct_features = standardize(ct_features)
        ecg_features = standardize(ecg_features)

        ct_missing = torch.isnan(ct_features).all(dim=(1, 2))
        ecg_missing = torch.isnan(ecg_features).all(dim=(1, 2))
        demo_missing = torch.isnan(demographics).all(dim=1)
        ct_clean = torch.nan_to_num(ct_features, nan=0.0)
        ecg_clean = torch.nan_to_num(ecg_features, nan=0.0)
        demo_clean = torch.nan_to_num(demographics, nan=0.0)

        if prosthesis_and_location is not None:
            prosthesis_missing = torch.isnan(prosthesis_and_location).all(dim=1)
            prosthesis_clean = torch.nan_to_num(prosthesis_and_location, nan=0.0)
        else:
            prosthesis_clean = torch.zeros(
                batch_size,
                self.prosthesis_dim,
                device=ct_features.device,
                dtype=ct_features.dtype,
            )
            prosthesis_missing = torch.ones(
                batch_size, dtype=torch.bool, device=ct_features.device
            )

        ct_pooled = self._replace_missing(
            self.ct_proj(ct_clean).mean(dim=1), ct_missing, self.ct_missing_token
        )
        ecg_pooled = self._replace_missing(
            self.ecg_proj(ecg_clean).mean(dim=1), ecg_missing, self.ecg_missing_token
        )
        demo_projected = self._replace_missing(
            self.demo_proj(demo_clean), demo_missing, self.demo_missing_token
        )
        prosthesis_projected = self._replace_missing(
            self.prosthesis_proj(prosthesis_clean),
            prosthesis_missing,
            self.prosthesis_missing_token,
        )
        return [ct_pooled, ecg_pooled, demo_projected, prosthesis_projected]
