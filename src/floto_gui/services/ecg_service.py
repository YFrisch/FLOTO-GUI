from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np
from scipy.signal import resample


class ECGService:
    """Loads and prepares ECG recordings."""

    def load_preview_ecg(self, patient, freq=500, rec_secs=10):
        # Load the ECG used in the patient overview.
        path = Path(patient.get_ecg_folder())
        if not path.exists():
            return None, freq

        ecg = cast(nib.Nifti1Image, nib.load(path)).get_fdata()
        ecg = resample(ecg, freq * rec_secs, axis=1)
        return ecg, freq

    def load_ecg(self, path, freq=1000):
        # Load the full ECG and anonymize sensitive regions.
        path = Path(path)
        if not path.exists():
            return None, freq

        ecg = cast(nib.Nifti1Image, nib.load(path)).get_fdata()
        ecg = self.anonymize(ecg, freq)
        return ecg, freq

    def anonymize(self, ecg: np.ndarray, fs: int) -> np.ndarray:
        # Remove two short ECG sections for anonymization.
        ecg = ecg.copy()
        rng = np.random.default_rng(seed=42)
        total_samples = ecg.shape[1]
        mask_duration_samples = fs
        half_mask = mask_duration_samples // 2
        midpoint = total_samples // 2

        if total_samples > mask_duration_samples * 2:
            center1 = rng.integers(half_mask, midpoint - half_mask)
            center2 = rng.integers(midpoint + half_mask, total_samples - half_mask)
            for center in [center1, center2]:
                start_idx = center - half_mask
                end_idx = center + half_mask
                ecg[:, start_idx:end_idx] = np.nan

        return ecg

    def get_valid_segments(self, y):
        # Split the ECG into continuous signal segments.
        valid_idx = np.where(~np.isnan(y))[0]
        if len(valid_idx) <= 1:
            return []
        return np.split(valid_idx, np.where(np.diff(valid_idx) > 1)[0] + 1)
