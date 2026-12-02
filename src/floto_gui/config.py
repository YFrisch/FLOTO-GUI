"""Loading and validation of FLOTO application configuration."""

import os
from pathlib import Path
from typing import Any

import yaml

from .resource_paths import RESOURCE_ROOT

DEFAULT_CONFIG_PATH = RESOURCE_ROOT / "config" / "default.yaml"
DEFAULT_PREPROCESS_VALUES_PATH = RESOURCE_ROOT / "config" / "ft_preprocess_values.yaml"
DEFAULT_ECG_FM_CONFIG_PATH = RESOURCE_ROOT / "config" / "ecg_fm.yaml"
DEFAULT_WAV2VEC2_CONFIG_PATH = RESOURCE_ROOT / "config" / "wav2vec2.yaml"
REQUIRED_PATH_KEYS = {
    "dataset_path",
    "csv_base_dir",
    "preprocess_values",
    "ecg_fm_cfg_path",
    "wav2vec2_cfg_path",
    "ct_feature_extractor_ckpt",
    "ecg_feature_extractor_ckpt",
    "ecg_finetuned_ckpt",
    "ckpt_federated",
    "ckpt_munich",
    "ckpt_gottingen",
}
DIRECTORY_PATH_KEYS = {"dataset_path"}


class ConfigurationError(ValueError):
    """Raised when application configuration is missing or malformed."""


def read_yaml(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a YAML mapping and fail with an actionable error if it is invalid."""
    config_path = Path(path).expanduser()
    with config_path.open(encoding="utf-8") as config_file:
        value = yaml.safe_load(config_file)
    if not isinstance(value, dict):
        raise ConfigurationError(f"Expected a YAML mapping in '{config_path}'.")
    return value


def load_config(config_file: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load configuration and resolve its relative paths beside the YAML file."""
    configured_path = config_file or os.environ.get("FLOTO_GUI_CONFIG")
    config_path = (
        Path(configured_path).expanduser() if configured_path else DEFAULT_CONFIG_PATH
    )
    config = read_yaml(config_path)
    configured_paths = config.get("path", {})
    if not isinstance(configured_paths, dict):
        raise ConfigurationError("The 'path' configuration section must be a mapping.")
    configured_paths.setdefault(
        "preprocess_values", str(DEFAULT_PREPROCESS_VALUES_PATH)
    )
    configured_paths.setdefault("ecg_fm_cfg_path", str(DEFAULT_ECG_FM_CONFIG_PATH))
    configured_paths.setdefault("wav2vec2_cfg_path", str(DEFAULT_WAV2VEC2_CONFIG_PATH))
    config["path"] = configured_paths
    for key, value in configured_paths.items():
        if not isinstance(value, (str, os.PathLike)):
            raise ConfigurationError(f"Path configuration '{key}' must be a string.")
        path = Path(value).expanduser()
        if not path.is_absolute() and not str(value).startswith("<"):
            path = config_path.parent / path
        config["path"][key] = str(path)
    return config


def validate_app_config(config: dict[str, Any]) -> None:
    """Validate fields required for model and dataset construction."""
    missing_sections = {
        "path",
        "prosthesis_names",
        "ecg_classes",
        "demographics",
    } - config.keys()
    if missing_sections:
        missing = ", ".join(sorted(missing_sections))
        raise ConfigurationError(f"Missing configuration section(s): {missing}.")

    missing_paths = REQUIRED_PATH_KEYS - config["path"].keys()
    if missing_paths:
        missing = ", ".join(sorted(missing_paths))
        raise ConfigurationError(f"Missing path configuration key(s): {missing}.")

    invalid_paths = []
    for key in sorted(REQUIRED_PATH_KEYS):
        path = Path(config["path"][key])
        expected_type = "directory" if key in DIRECTORY_PATH_KEYS else "file"
        exists = path.is_dir() if key in DIRECTORY_PATH_KEYS else path.is_file()
        if not exists:
            invalid_paths.append(f"{key} ({expected_type}): {path}")
    if invalid_paths:
        details = "\n  - ".join(invalid_paths)
        raise ConfigurationError(f"Configured resources do not exist:\n  - {details}")
