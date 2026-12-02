from pathlib import Path

import pandas as pd

from floto_gui.config import DEFAULT_PREPROCESS_VALUES_PATH, load_config, read_yaml
from floto_gui.ml.dataset import TAVIPMDataset, create_modality_stratified_split


def test_filter_demographics_keeps_available_eligible_patients(tmp_path: Path):
    (tmp_path / "P1" / "pre_ecg").mkdir(parents=True)
    (tmp_path / "P2" / "aortic_root_roi").mkdir(parents=True)
    (tmp_path / "P3").mkdir()
    frame = pd.DataFrame(
        {
            "PatientID": ["P1", "P2", "P3", "P4"],
            "discharge_pm_ops": [1, 0, 1, 1],
            "admission_pre_pm": [0, 0, 0, 1],
        }
    )

    filtered = TAVIPMDataset.filter_demographics(tmp_path, frame, [])

    assert filtered["PatientID"].tolist() == ["P1", "P2"]
    assert filtered["prosthesis_name"].tolist() == ["unknown", "unknown"]


def test_configured_year_and_renal_replacement_values_are_loaded(tmp_path: Path):
    patient_id = "P1024236"
    (tmp_path / patient_id / "pre_ecg").mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "PatientID": [patient_id],
            "discharge_pm_ops": [0],
            "admission_pre_pm": [0],
            "year": [2021.0],
            "admission_preoperative_renal_replacement_therapy": [2.0],
        }
    )
    config = load_config()
    dataset = TAVIPMDataset(
        dataset_path=tmp_path,
        demographics=frame,
        prosthesis_names=config["prosthesis_names"],
        features=config["demographics"],
        preprocess_values=read_yaml(DEFAULT_PREPROCESS_VALUES_PATH),
    )

    assert dataset.meta.loc[0, "year"] == 6
    assert (
        dataset.meta.loc[
            0, "admission_preoperative_renal_replacement_therapy"
        ]
        == 2
    )


def test_modality_split_drops_internal_columns_and_preserves_all_rows():
    frame = pd.DataFrame(
        {
            "PatientID": [f"P{i}" for i in range(12)],
            "discharge_pm_ops": [0, 1] * 6,
            "has_ecg": [True, True, False] * 4,
            "has_ct": [True, False, True] * 4,
        }
    )

    train, test = create_modality_stratified_split(
        frame, test_size=0.25, random_state=42
    )

    assert len(train) + len(test) == len(frame)
    assert set(train["PatientID"]) | set(test["PatientID"]) == set(frame["PatientID"])
    assert "has_ecg" not in train
    assert "has_ct" not in test
