"""Cross-attention fusion for CT, ECG, demographics, and prostheses."""

import torch
from torch import nn

from .tensor_utils import standardize


class MultiModalCrossAttention(nn.Module):
    """Cross-attention based multimodal fusion."""

    def __init__(
        self,
        ct_dim: int = 768,
        ecg_dim: int = 768,
        demo_dim: int = 64,
        prosthesis_dim: int = 768,
        hidden_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_learnable_tokens: bool = True,
        balance_method: str | None = None,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.use_learnable_tokens = use_learnable_tokens

        # Project all modalities to same dimension
        self.ct_proj = nn.Linear(ct_dim, hidden_dim)
        self.ecg_proj = nn.Linear(ecg_dim, hidden_dim)
        self.demo_proj = nn.Linear(demo_dim, hidden_dim)
        self.prosthesis_proj = nn.Linear(prosthesis_dim, hidden_dim)

        # Learnable tokens for missing modalities
        if use_learnable_tokens:
            self.ct_missing_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
            self.ecg_missing_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
            self.demo_missing_token = nn.Parameter(torch.randn(1, demo_dim))
            self.prosthesis_missing_token = nn.Parameter(torch.randn(1, prosthesis_dim))

        # Modality embeddings
        self.ct_embed = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.ecg_embed = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.demo_embed = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.prosthesis_embed = nn.Parameter(torch.randn(1, 1, hidden_dim))

        self.target_seq_len = 1
        self.ct_pool = nn.AdaptiveAvgPool1d(self.target_seq_len)
        self.ecg_pool = nn.AdaptiveAvgPool1d(self.target_seq_len)
        self.demo_expand = nn.Linear(hidden_dim, hidden_dim * self.target_seq_len)

        # Cross-attention layers
        self.ct_to_others = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ecg_to_others = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.demo_to_others = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.prosthesis_to_others = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )

        # Feed-forward networks
        self.ct_ffn = self._make_ffn(hidden_dim, dropout)
        self.ecg_ffn = self._make_ffn(hidden_dim, dropout)
        self.demo_ffn = self._make_ffn(hidden_dim, dropout)
        self.prosthesis_ffn = self._make_ffn(hidden_dim, dropout)

        # Layer normalization
        self.ct_norm1 = nn.LayerNorm(hidden_dim)
        self.ct_norm2 = nn.LayerNorm(hidden_dim)
        self.ecg_norm1 = nn.LayerNorm(hidden_dim)
        self.ecg_norm2 = nn.LayerNorm(hidden_dim)
        self.demo_norm1 = nn.LayerNorm(hidden_dim)
        self.demo_norm2 = nn.LayerNorm(hidden_dim)
        self.prosthesis_norm1 = nn.LayerNorm(hidden_dim)
        self.prosthesis_norm2 = nn.LayerNorm(hidden_dim)

        self.balance_method = balance_method

        # Final fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    @staticmethod
    def _make_ffn(hidden_dim: int, dropout: float) -> nn.Module:
        return nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def _handle_missing_modality(
        self,
        features: torch.Tensor,
        proj_fn: nn.Module,
        missing_token: nn.Parameter,
        modality_embed: nn.Parameter,
    ) -> torch.Tensor:
        """Handle missing modalities with learnable tokens."""
        missing = torch.isnan(features).all(dim=(1, 2))

        if self.use_learnable_tokens:
            features_clean = torch.nan_to_num(features, nan=0.0)
            proj_features = proj_fn(features_clean)
            enhanced_features = proj_features + modality_embed

            if missing.any():
                _batch_size, seq_len, hidden_dim = proj_features.shape
                missing_replacement = (missing_token + modality_embed).expand(
                    int(missing.sum().item()), seq_len, hidden_dim
                )
                enhanced_features[missing] = missing_replacement
        else:
            features_clean = torch.nan_to_num(features, nan=0.0)
            proj_features = proj_fn(features_clean)
            enhanced_features = proj_features + modality_embed

            if missing.any():
                enhanced_features[missing] = 0.0

        return enhanced_features

    def _handle_demographics_missing(self, demographics):
        """Handle missing demographics."""
        missing_mask = torch.isnan(demographics)
        demo_filled = demographics.clone()

        if self.use_learnable_tokens:
            demo_filled[missing_mask] = self.demo_missing_token.expand_as(demographics)[
                missing_mask
            ]
        else:
            demo_filled = torch.nan_to_num(demographics, nan=0.0)

        projected = self.demo_proj(demo_filled)
        return projected

    def _handle_prosthesis_missing(self, prosthesis_and_location):
        """Handle missing prosthesis and location."""
        if prosthesis_and_location is None:
            # Create dummy data
            batch_size = 1  # This will be corrected in forward
            prosthesis_filled = torch.zeros(
                batch_size,
                self.prosthesis_missing_token.shape[-1],
                device=self.prosthesis_missing_token.device,
                dtype=self.prosthesis_missing_token.dtype,
            )
            if self.use_learnable_tokens:
                prosthesis_filled = self.prosthesis_missing_token.expand_as(
                    prosthesis_filled
                )
        else:
            missing_mask = torch.isnan(prosthesis_and_location)
            prosthesis_filled = prosthesis_and_location.clone()

            if self.use_learnable_tokens:
                prosthesis_filled[missing_mask] = (
                    self.prosthesis_missing_token.expand_as(prosthesis_and_location)[
                        missing_mask
                    ]
                )
            else:
                prosthesis_filled = torch.nan_to_num(prosthesis_and_location, nan=0.0)

        projected = self.prosthesis_proj(prosthesis_filled)
        return projected

    def forward(
        self,
        ct_features: torch.Tensor | None,
        ecg_features: torch.Tensor | None,
        demographics: torch.Tensor | None,
        prosthesis_and_location: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass with cross-attention."""
        if ct_features is None or ecg_features is None or demographics is None:
            raise ValueError("CT, ECG, and demographic features are required.")

        demographics = demographics[:, None]

        ct_features = self.ct_pool(ct_features.transpose(1, 2)).transpose(1, 2)
        ecg_features = self.ecg_pool(ecg_features.transpose(1, 2)).transpose(1, 2)

        ct_features = standardize(ct_features)
        ecg_features = standardize(ecg_features)

        # Handle missing modalities
        ct_tokens = self._handle_missing_modality(
            ct_features, self.ct_proj, self.ct_missing_token, self.ct_embed
        )
        ecg_tokens = self._handle_missing_modality(
            ecg_features, self.ecg_proj, self.ecg_missing_token, self.ecg_embed
        )
        demo_tokens = self._handle_demographics_missing(demographics)
        demo_tokens = self.demo_expand(demo_tokens.squeeze(1))
        demo_tokens = demo_tokens.view(demo_tokens.size(0), self.target_seq_len, -1)

        # Handle prosthesis and location
        if prosthesis_and_location is not None:
            prosthesis_tokens = self._handle_prosthesis_missing(prosthesis_and_location)
            prosthesis_tokens = prosthesis_tokens.view(
                prosthesis_tokens.size(0), self.target_seq_len, -1
            )
        else:
            # Create dummy prosthesis tokens
            batch_size = ct_features.size(0)
            device = ct_features.device
            prosthesis_tokens = torch.zeros(
                batch_size, self.target_seq_len, self.hidden_dim, device=device
            )
            if self.use_learnable_tokens:
                prosthesis_tokens = self.prosthesis_missing_token.expand(
                    batch_size, -1
                ).view(batch_size, self.target_seq_len, -1)

        # Cross-attention computations
        attention_weights = {}

        # CT attends to ECG + Demographics + Prosthesis
        kv_for_ct = torch.cat([ecg_tokens, demo_tokens, prosthesis_tokens], dim=1)
        ct_attended, ct_attn_weights = self.ct_to_others(
            ct_tokens, kv_for_ct, kv_for_ct
        )
        ct_enhanced = self.ct_norm1(ct_tokens + ct_attended)
        ct_output = self.ct_norm2(ct_enhanced + self.ct_ffn(ct_enhanced))
        attention_weights["ct_to_others"] = ct_attn_weights

        # ECG attends to CT + Demographics + Prosthesis
        kv_for_ecg = torch.cat([ct_tokens, demo_tokens, prosthesis_tokens], dim=1)
        ecg_attended, ecg_attn_weights = self.ecg_to_others(
            ecg_tokens, kv_for_ecg, kv_for_ecg
        )
        ecg_enhanced = self.ecg_norm1(ecg_tokens + ecg_attended)
        ecg_output = self.ecg_norm2(ecg_enhanced + self.ecg_ffn(ecg_enhanced))
        attention_weights["ecg_to_others"] = ecg_attn_weights

        # Demographics attends to CT + ECG + Prosthesis
        kv_for_demo = torch.cat([ct_tokens, ecg_tokens, prosthesis_tokens], dim=1)
        demo_attended, demo_attn_weights = self.demo_to_others(
            demo_tokens, kv_for_demo, kv_for_demo
        )
        demo_enhanced = self.demo_norm1(demo_tokens + demo_attended)
        demo_output = self.demo_norm2(demo_enhanced + self.demo_ffn(demo_enhanced))
        attention_weights["demo_to_others"] = demo_attn_weights

        # Prosthesis attends to CT + ECG + Demographics
        kv_for_prosthesis = torch.cat([ct_tokens, ecg_tokens, demo_tokens], dim=1)
        prosthesis_attended, prosthesis_attn_weights = self.prosthesis_to_others(
            prosthesis_tokens, kv_for_prosthesis, kv_for_prosthesis
        )
        prosthesis_enhanced = self.prosthesis_norm1(
            prosthesis_tokens + prosthesis_attended
        )
        prosthesis_output = self.prosthesis_norm2(
            prosthesis_enhanced + self.prosthesis_ffn(prosthesis_enhanced)
        )
        attention_weights["prosthesis_to_others"] = prosthesis_attn_weights

        # Pool each modality to single vector
        ct_pooled = ct_output.mean(dim=1)
        ecg_pooled = ecg_output.mean(dim=1)
        demo_pooled = demo_output.mean(dim=1)
        prosthesis_pooled = prosthesis_output.mean(dim=1)

        # Simple concatenation (other balance methods can be added later)
        concatenated = torch.cat(
            [ct_pooled, ecg_pooled, demo_pooled, prosthesis_pooled], dim=-1
        )
        fused_features = self.fusion(concatenated)

        return fused_features, attention_weights
