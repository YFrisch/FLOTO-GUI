"""CT and ECG feature encoders used by FLOTO classifiers."""

import logging
from pathlib import Path

import torch
from fairseq_signals.models.classification.ecg_transformer_classifier import (
    ECGTransformerClassificationModel,
)
from fairseq_signals.models.ecg_transformer import ECGTransformerFinetuningModel
from fairseq_signals.models.wav2vec2.wav2vec2_cmsc import Wav2Vec2CMSCModel
from monai.networks.nets.swin_unetr import SwinTransformer
from omegaconf import OmegaConf
from torch import nn

LOGGER = logging.getLogger(__name__)
ECG_CLASSIFIER_HEAD_KEYS = frozenset({"proj.weight", "proj.bias"})


def _checkpoint_path(path) -> Path | None:
    """Return a validated optional checkpoint path."""
    if path is None:
        return None
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint does not exist: {checkpoint_path}")
    return checkpoint_path


def _load_checkpoint_state_dict(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    """Load a plain or fairseq-wrapped model state dictionary."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"Expected a state-dict checkpoint at {checkpoint_path}, "
            f"got {type(checkpoint).__name__}."
        )
    state_dict = checkpoint.get("model", checkpoint)
    if not isinstance(state_dict, dict):
        raise TypeError(
            f"Expected checkpoint 'model' at {checkpoint_path} to be a mapping, "
            f"got {type(state_dict).__name__}."
        )
    return state_dict


def _build_ecg_encoder(wav2vec2_cfg):
    encoder = Wav2Vec2CMSCModel(wav2vec2_cfg)
    encoder.quantizer = None
    encoder.project_q = None
    encoder.final_proj = None
    return encoder


class ECGFeatureExtractor(nn.Module):
    """Build an encoder-only ECG-FM feature extractor.

    ``fairseq-signals`` disables autograd around its convolutional extractor
    when ``feature_grad_mult`` is zero. The explainability tools need input gradients,
    so this adapter selects the equivalent multiplier of one. Model outputs are
    unchanged, but the graph remains differentiable with respect to the ECG. A legacy
    classification head in an ECG-FM checkpoint is deliberately ignored because FLOTO
    consumes the 768-dimensional encoder sequence rather than diagnosis logits.
    """

    def __init__(
        self,
        ecg_fm_cfg,
        wav2vec2_cfg,
        ckpt_path=None,
        enable_input_gradients: bool = True,
    ):
        super().__init__()

        cfg = OmegaConf.create(ecg_fm_cfg)
        wav2vec2_cfg = OmegaConf.create(wav2vec2_cfg)
        if enable_input_gradients and wav2vec2_cfg.get("feature_grad_mult", 0) <= 0:
            wav2vec2_cfg.feature_grad_mult = 1.0
        self.ecg_fm = ECGTransformerFinetuningModel(
            cfg, _build_ecg_encoder(wav2vec2_cfg)
        )

        checkpoint_path = _checkpoint_path(ckpt_path)
        if checkpoint_path is not None:
            state_dict = _load_checkpoint_state_dict(checkpoint_path)
            encoder_state_dict = {
                key: value
                for key, value in state_dict.items()
                if key not in ECG_CLASSIFIER_HEAD_KEYS
            }
            self.ecg_fm.load_state_dict(encoder_state_dict)
            LOGGER.info("Loaded ECG feature extractor from %s", checkpoint_path)

    def forward(self, ecg):
        res = self.ecg_fm.encoder.extract_features(source=ecg, padding_mask=None)
        ecg_feats = res["x"]
        ecg_feats = self.ecg_fm.final_dropout(ecg_feats)
        missing_ecg_mask = torch.isnan(ecg).all(dim=(1, 2))
        ecg_feats = ecg_feats.clone()
        ecg_feats[missing_ecg_mask] = float("nan")
        return ecg_feats


class ECGDiagnosticClassifier(nn.Module):
    """ECG-FM encoder with the task-specific diagnostic classification head."""

    def __init__(
        self,
        ecg_fm_cfg,
        wav2vec2_cfg,
        num_labels: int,
        ckpt_path=None,
        enable_input_gradients: bool = False,
    ):
        super().__init__()

        cfg = OmegaConf.create(ecg_fm_cfg)
        cfg.num_labels = num_labels
        wav2vec2_cfg = OmegaConf.create(wav2vec2_cfg)
        if enable_input_gradients and wav2vec2_cfg.get("feature_grad_mult", 0) <= 0:
            wav2vec2_cfg.feature_grad_mult = 1.0
        self.ecg_fm = ECGTransformerClassificationModel(
            cfg, _build_ecg_encoder(wav2vec2_cfg)
        )

        checkpoint_path = _checkpoint_path(ckpt_path)
        if checkpoint_path is not None:
            state_dict = _load_checkpoint_state_dict(checkpoint_path)
            projection = state_dict.get("proj.weight")
            checkpoint_labels = projection.shape[0] if projection is not None else None
            if checkpoint_labels != num_labels:
                raise ValueError(
                    f"ECG diagnostic checkpoint provides {checkpoint_labels} labels, "
                    f"but {num_labels} ECG class names are configured: "
                    f"{checkpoint_path}"
                )
            self.ecg_fm.load_state_dict(state_dict)
            LOGGER.info("Loaded ECG diagnostic classifier from %s", checkpoint_path)

    def forward(self, ecg):
        return self.ecg_fm(source=ecg)


class CTFeatureExtractor(nn.Module):
    def __init__(self, ckpt_path=None):
        super().__init__()
        self.swin = SwinTransformer(
            in_chans=1,
            embed_dim=48,
            window_size=(7, 7, 7),
            patch_size=(2, 2, 2),
            depths=(2, 2, 2, 2),
            num_heads=(3, 6, 12, 24),
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.0,
            norm_layer=nn.LayerNorm,
            spatial_dims=3,
            use_checkpoint=False,
            downsample="merging",
        )
        checkpoint_path = _checkpoint_path(ckpt_path)
        if checkpoint_path is not None:
            sd_swin = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            self.swin.load_state_dict(sd_swin)
            LOGGER.info("Loaded CT feature extractor from %s", checkpoint_path)

    def forward(self, ct):
        ct_feats = self.swin(ct)[-1]
        batch_size, channels, _depth, _height, _width = ct_feats.shape
        ct_feats = ct_feats.view(batch_size, channels, -1)
        ct_feats = ct_feats.permute(0, 2, 1)

        missing_ct_mask = torch.isnan(ct).all(dim=(1, 2, 3, 4))
        ct_feats[missing_ct_mask] = float("nan")

        return ct_feats
