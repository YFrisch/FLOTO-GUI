"""Patient data used by the GUI without configuration or file-system access."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any


class Patient:
    """An immutable view of one patient record and its data folder."""

    def __init__(
        self,
        patient_id: str,
        patient_folder: str | Path,
        record: Mapping[str, Any],
    ):
        self.patient_id = patient_id
        self.patient_folder = Path(patient_folder)
        self.ecg_folder = self.patient_folder / "pre_ecg" / "ecg.nii.gz"
        self._record = dict(record)

    def get_modalities(self):
        sex = "male" if self._record["sex"] == 1.0 else "female"
        return {
            "height": self._record["height"],
            "weight": self._record["weight"],
            "sex": sex,
            "age": self._record["age"],
            "prosthesis_name": self._record["prosthesis_name"],
            "prosthesis_size": self._record["prosthesis_size"],
        }

    def get_patient_id(self):
        return self.patient_id

    def get_patient_folder(self):
        return str(self.patient_folder)

    def get_ecg_folder(self):
        return str(self.ecg_folder)

    def get_discharge_pm(self):
        return self._record["discharge_pm_ops"]

    def get_size(self):
        return self._record["prosthesis_size"]

    def get_prosthesis(self):
        return self._record["prosthesis_name"]
