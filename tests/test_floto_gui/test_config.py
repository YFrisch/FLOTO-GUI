from pathlib import Path

import pytest
import yaml

from floto_gui.config import (
    DEFAULT_ECG_FM_CONFIG_PATH,
    DEFAULT_PREPROCESS_VALUES_PATH,
    DEFAULT_WAV2VEC2_CONFIG_PATH,
    REQUIRED_PATH_KEYS,
    ConfigurationError,
    load_config,
    validate_app_config,
)


def test_load_config_resolves_relative_paths(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({"path": {"dataset_path": "data"}}), encoding="utf-8"
    )

    config = load_config(config_path)

    assert config["path"]["dataset_path"] == str(tmp_path / "data")
    assert config["path"]["preprocess_values"] == str(DEFAULT_PREPROCESS_VALUES_PATH)
    assert config["path"]["ecg_fm_cfg_path"] == str(DEFAULT_ECG_FM_CONFIG_PATH)
    assert config["path"]["wav2vec2_cfg_path"] == str(DEFAULT_WAV2VEC2_CONFIG_PATH)


def test_load_config_rejects_non_mapping_path_section(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("path: []\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="must be a mapping"):
        load_config(config_path)


def test_validate_app_config_reports_missing_resources(tmp_path):
    paths = {key: str(tmp_path / key) for key in REQUIRED_PATH_KEYS}
    config = {
        "path": paths,
        "prosthesis_names": [],
        "ecg_classes": [],
        "demographics": [],
    }

    with pytest.raises(ConfigurationError, match="Configured resources") as error:
        validate_app_config(config)

    assert "dataset_path (directory)" in str(error.value)
    assert f"preprocess_values (file): {Path(paths['preprocess_values'])}" in str(
        error.value
    )
