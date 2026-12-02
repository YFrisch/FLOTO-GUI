"""Construction and checkpoint loading for FLOTO models."""

import logging
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import torch
from omegaconf import OmegaConf

from floto_gui.console_progress import ProgressCallback

from .classifiers import (
    CrossAttentionMultiModalClassifier,
    MultiModalClassifier,
    SimpleMultiModalClassifier,
)

LOGGER = logging.getLogger(__name__)
LEGACY_ECG_HEAD_PREFIX = "ecg_feature_extractor.ecg_fm.proj."


class TrainingMode(StrEnum):
    RECONSTRUCTION = "reconstruction"
    SIMPLE_MISSING_TOKEN = "simple"
    CROSS_ATTENTION = "cross_attention"


def load_model(
    ckpt_path: str,
    demographic_features: Sequence[str],
    ecg_fm_cfg_path: str,
    wav2vec2_cfg_path: str,
    ecg_ft_extr_ckpt: str,
    ct_ft_extr_ckpt: str,
    training_mode: TrainingMode = TrainingMode.RECONSTRUCTION,
    progress: ProgressCallback | None = None,
):
    report = progress or (lambda _message: None)
    if ckpt_path is None:
        raise ValueError("A FLOTO classifier checkpoint path is required.")

    report("Reading FLOTO model configuration")
    ecg_fm_cfg = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(ecg_fm_cfg_path), resolve=True),
    )
    wav2vec2_document = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(wav2vec2_cfg_path), resolve=True),
    )
    wav2vec2_cfg = wav2vec2_document.get("wav2vec2_cfg", wav2vec2_document)
    if not isinstance(wav2vec2_cfg, dict):
        raise TypeError("The wav2vec2 configuration must be a YAML mapping.")

    common_args: dict[str, Any] = {
        "num_classes": 1,
        "demo_dim": len(demographic_features),
        "ecg_fm_cfg": ecg_fm_cfg,
        "wav2vec2_cfg": wav2vec2_cfg,
        "train_ecg_encoder": False,
        "train_img_encoder": False,
        "modalities": ["ct", "ecg", "demographics"],
        "dropout": 0.0,
        "ct_feature_extractor_ckpt": ct_ft_extr_ckpt,
        "ecg_feature_extractor_ckpt": ecg_ft_extr_ckpt,
    }

    report(f"Constructing {training_mode.value} model architecture")
    model: torch.nn.Module
    if training_mode == TrainingMode.RECONSTRUCTION:
        model = MultiModalClassifier(
            **common_args,
            reconstruction_loss_weight=1.0,
            reconstruction_loss_type="cosine",
        )

    elif training_mode == TrainingMode.SIMPLE_MISSING_TOKEN:
        model = SimpleMultiModalClassifier(**common_args)

    elif training_mode == TrainingMode.CROSS_ATTENTION:
        model = CrossAttentionMultiModalClassifier(
            **common_args,
            use_learnable_token=True,
            balance_method=None,
        )

    else:
        raise ValueError(f"Unknown training mode: {training_mode}")

    checkpoint_path = Path(ckpt_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint does not exist: {checkpoint_path}")

    report(f"Reading checkpoint: {checkpoint_path.name}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model", checkpoint)
    else:
        raise TypeError(
            f"Expected a state-dict checkpoint at {checkpoint_path}, "
            f"got {type(checkpoint).__name__}."
        )
    # Older FLOTO checkpoints contain the ECG diagnosis projection even though the
    # multimodal model only ever consumed encoder features. Keep all encoder and FLOTO
    # parameters strict while allowing that now-removed, task-specific head.
    state_dict = {
        key: value
        for key, value in state_dict.items()
        if not key.startswith(LEGACY_ECG_HEAD_PREFIX)
    }
    report(f"Applying checkpoint weights: {checkpoint_path.name}")
    model.load_state_dict(state_dict)
    LOGGER.info("Loaded FLOTO classifier from %s", checkpoint_path)

    return model
