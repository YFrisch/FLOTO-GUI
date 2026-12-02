import nibabel as nib
import numpy as np

from floto_gui.services.ecg_service import ECGService


def test_anonymize_keeps_shape():
    service = ECGService()
    ecg = np.ones((12, 10000), dtype=float)

    result = service.anonymize(ecg, fs=1000)

    assert result.shape == (12, 10000)


def test_anonymize_adds_missing_regions():
    service = ECGService()
    ecg = np.ones((12, 10000), dtype=float)

    result = service.anonymize(ecg, fs=1000)

    assert np.isnan(result).any()


def test_get_valid_segments():
    service = ECGService()
    signal = np.array([1.0, 2.0, np.nan, np.nan, 3.0, 4.0])

    segments = service.get_valid_segments(signal)

    assert len(segments) == 2
    assert np.array_equal(segments[0], np.array([0, 1]))
    assert np.array_equal(segments[1], np.array([4, 5]))


def test_load_ecg_reads_nifti_file(tmp_path):
    service = ECGService()
    ecg = np.ones((12, 10000), dtype=np.float32)
    path = tmp_path / "ecg.nii.gz"
    nib.save(nib.Nifti1Image(ecg, np.eye(4)), path)

    loaded, freq = service.load_ecg(str(path), freq=1000)

    assert loaded.shape == (12, 10000)
    assert freq == 1000
