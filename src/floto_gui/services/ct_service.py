from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter, zoom


class CTService:
    """Loads and prepares CT data for visualization."""

    def get_heart_roi_path(self, patient):
        return Path(patient.get_patient_folder()) / "heart_roi" / "heart_roi.nii.gz"

    def get_heart_seg_path(self, patient):
        return Path(patient.get_patient_folder()) / "heart_seg" / "heart_seg.nii.gz"

    def get_aortic_root_roi_path(self, patient):
        return (
            Path(patient.get_patient_folder())
            / "aortic_root_roi"
            / "aorta_img_roi.nii.gz"
        )

    def get_aortic_root_seg_path(self, patient):
        return (
            Path(patient.get_patient_folder())
            / "aortic_root_seg"
            / "aorta_seg_roi.nii.gz"
        )

    def load_preview_slice(self, patient):
        # Load the preview slice shown in the overview.
        path = self.get_heart_roi_path(patient)
        if not path.exists():
            return None

        image = cast(nib.Nifti1Image, nib.load(path))
        ct_data = image.get_fdata()
        slice_id = ct_data.shape[0] // 2
        slice_2d = np.rot90(ct_data[slice_id, :, :])

        h, w = slice_2d.shape
        size = max(h, w)
        pad_top = (size - h) // 2
        pad_bottom = size - h - pad_top
        pad_left = (size - w) // 2
        pad_right = size - w - pad_left

        return np.pad(
            slice_2d,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=slice_2d.min(),
        )

    def load_ct_and_seg(self, ct_path, seg_path, rotate90=False, anonymize=False):
        # Load the CT volume, segmentation and voxel spacing.
        img = cast(nib.Nifti1Image, nib.load(ct_path))
        ct_data = img.get_fdata(dtype=np.float32)
        spacing = img.header.get_zooms()
        mask = cast(nib.Nifti1Image, nib.load(seg_path)).get_fdata(dtype=np.float32)

        if mask.shape != ct_data.shape:
            factors = tuple(
                ct_size / mask_size
                for ct_size, mask_size in zip(ct_data.shape, mask.shape, strict=True)
            )
            mask = zoom(mask, factors, order=0, prefilter=False)

        # Segmentation data consists of discrete labels. Keeping it compact reduces
        # both memory pressure and the amount of data copied while scrolling.
        mask = np.rint(mask).astype(np.int16, copy=False)

        if anonymize:
            ct_data, mask = self.anonymize_ct(ct_data, mask)

        if rotate90:
            ct_data = np.rot90(ct_data, axes=(1, 2))
            mask = np.rot90(mask, axes=(1, 2))

        return ct_data, mask, spacing

    def load_visualization_data(
        self,
        ct_path,
        seg_path,
        *,
        rotate90=False,
        anonymize=False,
        max_3d_dimension=192,
    ):
        """Load 2D data and prepare a lower-resolution volume for interaction."""
        img = cast(nib.Nifti1Image, nib.load(ct_path))
        ct_volume = img.get_fdata(dtype=np.float32)
        spacing = img.header.get_zooms()

        seg_img = cast(nib.Nifti1Image, nib.load(seg_path))
        mask_volume = seg_img.get_fdata(dtype=np.float32)
        if mask_volume.shape != ct_volume.shape:
            factors = tuple(
                ct_size / mask_size
                for ct_size, mask_size in zip(
                    ct_volume.shape, mask_volume.shape, strict=True
                )
            )
            mask_volume = zoom(mask_volume, factors, order=0, prefilter=False)
        mask_volume = np.rint(mask_volume).astype(np.int16, copy=False)

        mesh = self._image_data(ct_volume, spacing, "CT values")
        segmentation = self._image_data(mask_volume, spacing, "Segmentation")
        mesh, segmentation = self.downsample_volume_pair(
            mesh, segmentation, max_dimension=max_3d_dimension
        )

        ct_data = ct_volume
        mask = mask_volume
        if anonymize:
            ct_data, mask = self.anonymize_ct(ct_data, mask)
        if rotate90:
            ct_data = np.rot90(ct_data, axes=(1, 2))
            mask = np.rot90(mask, axes=(1, 2))

        return mesh, segmentation, ct_data, mask, spacing

    def downsample_volume_pair(self, mesh, segmentation, *, max_dimension=192):
        """Downsample matched image volumes while preserving their physical bounds."""
        dimensions = tuple(int(value) for value in mesh.dimensions)
        if dimensions != tuple(int(value) for value in segmentation.dimensions):
            raise ValueError("CT and segmentation volume dimensions differ")
        if max_dimension < 2:
            raise ValueError("max_dimension must be at least 2")

        largest_dimension = max(dimensions)
        if largest_dimension <= max_dimension:
            return mesh, segmentation

        scale = (max_dimension - 1) / (largest_dimension - 1)
        target_dimensions = tuple(
            1 if dimension == 1 else max(2, int(round((dimension - 1) * scale)) + 1)
            for dimension in dimensions
        )
        return (
            self._resample_image_data(mesh, target_dimensions, order=1),
            self._resample_image_data(segmentation, target_dimensions, order=0),
        )

    def _image_data(self, values, spacing, scalar_name):
        mesh = pv.ImageData(
            dimensions=values.shape,
            spacing=tuple(float(value) for value in spacing[:3]),
        )
        mesh.point_data[scalar_name] = values.ravel(order="F")
        return mesh

    def _resample_image_data(self, image, target_dimensions, *, order):
        source_dimensions = tuple(int(value) for value in image.dimensions)
        source = image.active_scalars.reshape(source_dimensions, order="F")
        factors = tuple(
            target / source_size
            for target, source_size in zip(
                target_dimensions, source_dimensions, strict=True
            )
        )
        resized = zoom(source, factors, order=order, prefilter=False)

        spacing = tuple(
            old_spacing * (old_size - 1) / (new_size - 1)
            if old_size > 1 and new_size > 1
            else old_spacing
            for old_spacing, old_size, new_size in zip(
                image.spacing, source_dimensions, target_dimensions, strict=True
            )
        )
        output = pv.ImageData(
            dimensions=target_dimensions,
            spacing=spacing,
            origin=image.origin,
            direction_matrix=image.direction_matrix,
        )
        output.point_data[image.active_scalars_name] = resized.ravel(order="F")
        return output

    def anonymize_ct(self, ct_data, mask_data):
        # Blur regions outside the heart to anonymize the CT.
        blurred_ct = gaussian_filter(ct_data, sigma=4)
        x, y, _z = np.ogrid[: ct_data.shape[0], : ct_data.shape[1], : ct_data.shape[2]]
        cx, cy = ct_data.shape[0] // 2, ct_data.shape[1] // 2
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        safe_r = min(cx, cy) * 0.85
        safe_zone = dist <= safe_r
        return np.where(safe_zone, ct_data, blurred_ct), np.where(
            safe_zone, mask_data, 0
        )

    def get_ct_slice(self, ct_data, mask, axis, idx):
        # Extract one slice from the selected viewing direction.
        if axis == 0:
            return ct_data[:, idx, :], mask[:, idx, :]
        if axis == 1:
            return ct_data[idx], mask[idx]
        return ct_data[:, :, idx], mask[:, :, idx]

    def get_attribution_slice(self, attr, axis, idx):
        if attr is None:
            return None
        if axis == 0:
            return attr[:, idx, :]
        if axis == 1:
            return attr[idx]
        return attr[:, :, idx]
