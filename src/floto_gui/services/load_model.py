"""Construction of shared datasets, encoders, and prediction models."""

from pathlib import Path

import pandas as pd

from floto_gui.config import load_config, read_yaml, validate_app_config
from floto_gui.console_progress import ProgressCallback
from floto_gui.domain.fm_type import FMType
from floto_gui.ml import (
    FlotoBackend,
    PredictionBackend,
    TrainingMode,
    TransformerProsthesisEncoder,
    create_modality_stratified_split,
)


class ModelLoader:
    """Load resources shared by every FLOTO checkpoint exactly once."""

    def __init__(
        self,
        model_type=None,
        backend: PredictionBackend | None = None,
        prosthesis_encoder=None,
        config=None,
        progress: ProgressCallback | None = None,
        prepare_evaluation_splits: bool = False,
    ):
        self._report_progress = progress or (lambda _message: None)
        self.model_type = model_type
        self.backend = backend or FlotoBackend()
        self._report_progress("Reading and validating application configuration")
        self.config = config or load_config()
        validate_app_config(self.config)
        paths = self.config["path"]

        self.ecg_classes = self.config["ecg_classes"]
        self.prosthesis_names = self.config["prosthesis_names"]
        self.dataset_path = Path(paths["dataset_path"])
        self._report_progress("Initializing prosthesis text encoder")
        self.prosthesis_encoder = prosthesis_encoder or TransformerProsthesisEncoder(
            location=self.config.get("prediction_location", "Heidelberg")
        )

        self._report_progress("Reading ECG and preprocessing configuration")
        ecg_config = read_yaml(paths["ecg_fm_cfg_path"])
        wav2vec_document = read_yaml(paths["wav2vec2_cfg_path"])
        wav2vec_config = wav2vec_document.get("wav2vec2_cfg", wav2vec_document)
        if not isinstance(wav2vec_config, dict):
            raise ValueError("The wav2vec2 configuration must be a YAML mapping.")
        features = self.config["demographics"]
        preprocess_values = self._normalize_preprocess_values(
            read_yaml(paths["preprocess_values"])
        )

        self._report_progress("Reading and filtering patient demographics")
        demographics = pd.read_csv(paths["csv_base_dir"])
        self.demographics = self.backend.filter_demographics(
            self.dataset_path, demographics, self.prosthesis_names
        )
        self._add_modality_flags(self.demographics)
        dataset_args = {
            "dataset_path": paths["dataset_path"],
            "features": features,
            "preprocess_values": preprocess_values,
            "prosthesis_names": self.prosthesis_names,
            "prosthesis_encoder": self.prosthesis_encoder,
        }
        self._report_progress("Constructing inference datasets")
        self.dataset = self.backend.create_dataset(
            demographics=self.demographics, **dataset_args
        )
        self.training_dataset = None
        self.test_dataset = None
        self.training_demographics = None
        self.test_demographics = None
        if prepare_evaluation_splits:
            self._report_progress("Preparing stratified dataset splits")
            training_df, test_df = create_modality_stratified_split(
                self.demographics,
                test_size=0.2,
                random_state=42,
                target_col="discharge_pm_ops",
            )
            self.training_dataset = self.backend.create_dataset(
                demographics=training_df, **dataset_args
            )
            self.test_dataset = self.backend.create_dataset(
                demographics=test_df, **dataset_args
            )
            self.training_demographics = training_df
            self.test_demographics = test_df
        self._report_progress("Loading MIMIC ECG diagnostic classifier")
        self.ecg_classifier = self.backend.create_ecg_classifier(
            ecg_fm_cfg=ecg_config,
            wav2vec2_cfg=wav2vec_config,
            num_labels=len(self.ecg_classes),
            ckpt_path=paths["ecg_finetuned_ckpt"],
        )

    @staticmethod
    def _normalize_preprocess_values(values):
        return {
            key: {
                **dict(value),
                **(
                    {"values": list(value["values"])}
                    if value["type"] == "category"
                    else {}
                ),
            }
            for key, value in values.items()
        }

    def _add_modality_flags(self, demographics):
        demographics["has_ecg"] = demographics.PatientID.apply(
            lambda patient_id: (self.dataset_path / patient_id / "pre_ecg").exists()
        )
        demographics["has_ct"] = demographics.PatientID.apply(
            lambda patient_id: (
                self.dataset_path / patient_id / "aortic_root_roi"
            ).exists()
        )

    def _checkpoint_for(self, model_type) -> str:
        checkpoint_keys = {
            FMType.SINGLE_SITE_TRAINING_MUNICH: "ckpt_munich",
            FMType.SINGLE_SITE_TRAINING_GOTTINGEN: "ckpt_gottingen",
            FMType.MULTI_SITE_TRAINING: "ckpt_federated",
        }
        return self.config["path"][checkpoint_keys.get(model_type, "ckpt_federated")]

    def checkpoint_identity(self, model_type) -> dict[str, str | int | None]:
        """Return a stable identity that changes when a checkpoint is replaced."""
        checkpoint = Path(self._checkpoint_for(model_type)).resolve()
        try:
            stat = checkpoint.stat()
        except OSError:
            return {"path": str(checkpoint), "size": None, "mtime_ns": None}
        return {
            "path": str(checkpoint),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }

    def load_model(self, model_type=None):
        """Load one checkpoint-compatible FLOTO prediction model."""
        selected_type = model_type or self.model_type
        paths = self.config["path"]
        self.model = self.backend.load_prediction_model(
            ckpt_path=Path(self._checkpoint_for(selected_type)),
            demographic_features=self.config["demographics"],
            ecg_fm_cfg_path=Path(paths["ecg_fm_cfg_path"]),
            wav2vec2_cfg_path=Path(paths["wav2vec2_cfg_path"]),
            ecg_ft_extr_ckpt=paths["ecg_feature_extractor_ckpt"],
            ct_ft_extr_ckpt=paths["ct_feature_extractor_ckpt"],
            training_mode=TrainingMode.SIMPLE_MISSING_TOKEN,
            progress=self._report_progress,
        )
        return self.model

    # Compatibility accessors retained for existing application integrations.
    def get_model(self):
        return self.model

    def get_ecg_fm(self):
        return self.ecg_classifier

    def get_ds(self):
        return self.dataset

    def get_df(self):
        return self.demographics

    def get_ds_train(self):
        return self.training_dataset

    def get_prosthesis_encoder(self):
        return self.prosthesis_encoder
