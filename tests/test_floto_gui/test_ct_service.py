import nibabel as nib
import numpy as np

from floto_gui.services.ct_service import CTService


def test_get_ct_slice_axis_0():
    service = CTService()
    ct = np.arange(3 * 4 * 5).reshape(3, 4, 5)
    mask = np.ones_like(ct)

    ct_slice, mask_slice = service.get_ct_slice(ct, mask, axis=0, idx=1)

    assert np.array_equal(ct_slice, ct[:, 1, :])
    assert np.array_equal(mask_slice, mask[:, 1, :])


def test_load_ct_and_seg_reads_spacing(tmp_path):
    service = CTService()
    ct = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    seg = np.ones((3, 4, 5), dtype=np.float32)
    affine = np.diag([0.5, 0.7, 1.2, 1.0])

    ct_path = tmp_path / "ct.nii.gz"
    seg_path = tmp_path / "seg.nii.gz"
    nib.save(nib.Nifti1Image(ct, affine), ct_path)
    nib.save(nib.Nifti1Image(seg, affine), seg_path)

    loaded_ct, loaded_seg, spacing = service.load_ct_and_seg(
        str(ct_path), str(seg_path)
    )

    assert loaded_ct.shape == ct.shape
    assert loaded_seg.shape == seg.shape
    assert loaded_ct.dtype == np.float32
    assert loaded_seg.dtype == np.int16
    assert np.allclose(spacing[:3], (0.5, 0.7, 1.2))


def test_visualization_volume_is_downsampled_with_physical_bounds(tmp_path):
    service = CTService()
    ct = np.arange(21 * 11 * 7, dtype=np.float32).reshape(21, 11, 7)
    seg = np.zeros(ct.shape, dtype=np.int16)
    seg[3:18, 2:9, 1:6] = 2
    affine = np.diag([0.5, 0.7, 1.2, 1.0])

    ct_path = tmp_path / "ct.nii.gz"
    seg_path = tmp_path / "seg.nii.gz"
    nib.save(nib.Nifti1Image(ct, affine), ct_path)
    nib.save(nib.Nifti1Image(seg, affine), seg_path)

    mesh, segmentation, loaded_ct, loaded_seg, _spacing = (
        service.load_visualization_data(
            ct_path,
            seg_path,
            max_3d_dimension=8,
        )
    )

    assert max(mesh.dimensions) == 8
    assert mesh.dimensions == segmentation.dimensions
    assert np.allclose(mesh.bounds, (0.0, 10.0, 0.0, 7.0, 0.0, 7.2))
    assert np.allclose(segmentation.bounds, mesh.bounds)
    assert set(np.unique(segmentation.active_scalars)) <= {0, 2}
    assert loaded_ct.dtype == np.float32
    assert loaded_seg.dtype == np.int16
