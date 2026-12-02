"""Imputation-based multimodal fusion and reconstruction loss."""

import torch
import torch.nn.functional as F
from torch import nn

from .tensor_utils import standardize


class ModalityImputer(nn.Module):
    def __init__(self, hidden_dim=256):
        super().__init__()
        # Much simpler - just MLPs
        self.ct_imputer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # ECG_pooled + demo
            nn.ReLU(),
            nn.Dropout(0.3),  # Higher dropout
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.ecg_imputer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # CT_pooled + demo
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, ct_projected, ecg_projected, demo_features):
        # Just use pooled features - much simpler
        ct_pooled = ct_projected.mean(dim=1)
        ecg_pooled = ecg_projected.mean(dim=1)

        # Simple concatenation and imputation
        ct_imputed = self.ct_imputer(torch.cat([ecg_pooled, demo_features], dim=-1))
        ecg_imputed = self.ecg_imputer(torch.cat([ct_pooled, demo_features], dim=-1))

        return {
            "ct_original_pooled": ct_pooled,
            "ecg_original_pooled": ecg_pooled,
            "ct_imputed_pooled": ct_imputed,
            "ecg_imputed_pooled": ecg_imputed,
        }


class ReconstructionLoss(nn.Module):
    """Compute reconstruction losses for modality imputation."""

    def __init__(self, loss_type="cosine", weight=1.0):
        super().__init__()
        self.loss_type = loss_type
        self.weight = weight

    def forward(self, imputation_results, ct_missing, ecg_missing):
        """
        Compute reconstruction losses for available modalities.

        Args:
                imputation_results: dict from ModalityImputer.forward()
                ct_missing: [B] boolean mask for missing CT
                ecg_missing: [B] boolean mask for missing ECG

        Returns:
                dict with individual and total reconstruction losses
        """
        losses = {}

        # Reconstruction is defined only when both modalities are available.
        both_available = ~ct_missing & ~ecg_missing

        if both_available.any():
            if self.loss_type == "cosine":
                # Cosine distance on pooled representations.
                ct_loss = (
                    1
                    - F.cosine_similarity(
                        imputation_results["ct_original_pooled"][
                            both_available
                        ],  # .clone().detach(),
                        imputation_results["ct_imputed_pooled"][both_available],
                        dim=-1,
                    ).mean()
                )

                ecg_loss = (
                    1
                    - F.cosine_similarity(
                        imputation_results["ecg_original_pooled"][
                            both_available
                        ],  # .clone().detach(),
                        imputation_results["ecg_imputed_pooled"][both_available],
                        dim=-1,
                    ).mean()
                )

            elif self.loss_type == "mse":
                # Mean squared error on pooled representations
                ct_loss = F.mse_loss(
                    imputation_results["ct_imputed_pooled"][both_available],
                    imputation_results["ct_original_pooled"][both_available],
                )

                ecg_loss = F.mse_loss(
                    imputation_results["ecg_imputed_pooled"][both_available],
                    imputation_results["ecg_original_pooled"][both_available],
                )

            elif self.loss_type == "l1":
                # L1 loss on pooled representations
                ct_loss = F.l1_loss(
                    imputation_results["ct_imputed_pooled"][both_available],
                    imputation_results["ct_original_pooled"][both_available],
                )

                ecg_loss = F.l1_loss(
                    imputation_results["ecg_imputed_pooled"][both_available],
                    imputation_results["ecg_original_pooled"][both_available],
                )

            else:
                raise ValueError(f"Unknown loss type: {self.loss_type}")

            losses["ct_reconstruction"] = ct_loss
            losses["ecg_reconstruction"] = ecg_loss
            losses["total_reconstruction"] = (ct_loss + ecg_loss) * self.weight
        else:
            # No samples with both modalities available
            device = imputation_results["ct_original_pooled"].device
            losses["ct_reconstruction"] = torch.tensor(0.0, device=device)
            losses["ecg_reconstruction"] = torch.tensor(0.0, device=device)
            losses["total_reconstruction"] = torch.tensor(0.0, device=device)

        return losses


class MultiModalFusion(nn.Module):
    """Simple fusion module using imputation for missing modalities."""

    def __init__(
        self,
        ct_dim: int = 768,
        ecg_dim: int = 768,
        demo_dim: int = 64,
        prosthesis_dim: int = 768,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        reconstruction_loss_weight: float = 0.1,
        reconstruction_loss_type: str = "cosine",
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Project all modalities to same dimension BEFORE pooling
        self.ct_proj = nn.Linear(ct_dim, hidden_dim)
        self.ecg_proj = nn.Linear(ecg_dim, hidden_dim)
        self.demo_proj = nn.Linear(demo_dim, hidden_dim)
        self.prosthesis_proj = nn.Linear(prosthesis_dim, hidden_dim)

        # Modality embeddings (optional, can help distinguish modalities)
        self.ct_embed = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.ecg_embed = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.demo_embed = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.prosthesis_embed = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)

        # Pooling layers - applied AFTER projection
        self.ct_pool = nn.AdaptiveAvgPool1d(1)  # Pool from ~8 tokens to 1
        self.ecg_pool = nn.AdaptiveAvgPool1d(1)  # Pool from ~156 tokens to 1

        # Imputation and reconstruction loss
        self.modality_imputer = ModalityImputer(hidden_dim)
        self.reconstruction_loss = ReconstructionLoss(
            loss_type=reconstruction_loss_type, weight=reconstruction_loss_weight
        )

        # Final fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def _handle_demographics_missing(self, demographics):
        """Handle missing demographics by filling with zeros."""
        # Replace NaNs with zeros
        demo_filled = torch.nan_to_num(demographics, nan=0.0)
        projected = self.demo_proj(demo_filled) + self.demo_embed
        return projected

    def forward(
        self,
        ct_features: torch.Tensor | None,  # [B, ~8, 768]
        ecg_features: torch.Tensor | None,  # [B, ~156, 768]
        demographics: torch.Tensor | None,  # [B, demo_dim]
        prosthesis_and_location: torch.Tensor | None = None,  # [B, 1, 768]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Forward pass with imputation-based missing modality handling.
        """

        # Standardize features first
        ct_features = standardize(ct_features)
        ecg_features = standardize(ecg_features)

        # Detect missing modalities
        ct_missing = torch.isnan(ct_features).all(dim=(1, 2))
        ecg_missing = torch.isnan(ecg_features).all(dim=(1, 2))

        # Clean NaNs and project to hidden space BEFORE pooling
        ct_clean = torch.nan_to_num(ct_features, nan=0.0)
        ecg_clean = torch.nan_to_num(ecg_features, nan=0.0)

        # Project each token to hidden dimension
        ct_projected = self.ct_proj(ct_clean) + self.ct_embed  # [B, ~8, hidden_dim]
        ecg_projected = (
            self.ecg_proj(ecg_clean) + self.ecg_embed
        )  # [B, ~156, hidden_dim]

        # Handle demographics
        demo_projected = self._handle_demographics_missing(
            demographics
        )  # [B, hidden_dim]

        # Handle prosthesis and location
        if prosthesis_and_location is not None:
            prosthesis_projected = (
                self.prosthesis_proj(prosthesis_and_location) + self.prosthesis_embed
            )
        else:
            # Create dummy prosthesis features
            batch_size = ct_features.size(0)
            device = ct_features.device
            prosthesis_projected = (
                torch.zeros(batch_size, self.hidden_dim, device=device)
                + self.prosthesis_embed
            )

        # Perform imputation for all samples at token level (for reconstruction loss)
        imputation_results = self.modality_imputer(
            ct_projected, ecg_projected, demo_projected
        )

        # Compute reconstruction losses
        reconstruction_losses = self.reconstruction_loss(
            imputation_results, ct_missing, ecg_missing
        )

        ct_pooled = imputation_results["ct_original_pooled"]
        ct_pooled[ct_missing] = imputation_results["ct_imputed_pooled"][ct_missing]
        ecg_pooled = imputation_results["ecg_original_pooled"]
        ecg_pooled[ecg_missing] = imputation_results["ecg_imputed_pooled"][ecg_missing]

        # Concatenate for final fusion
        concatenated = torch.cat(
            [ct_pooled, ecg_pooled, demo_projected, prosthesis_projected], dim=-1
        )
        fused_features = self.fusion(concatenated)

        # Return both fused features and reconstruction losses
        return fused_features, {
            "reconstruction_losses": reconstruction_losses,
            "imputation_results": imputation_results,
        }
