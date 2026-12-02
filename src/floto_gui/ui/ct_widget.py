import logging
from contextlib import suppress

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QGuiApplication
from PyQt5.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from floto_gui.controllers.ct_controller import CTController
from floto_gui.domain.current_data import CurrentData

LOGGER = logging.getLogger(__name__)


class CtSliceWidget(QWidget):
    """Interactive CT slice viewer."""

    def __init__(self, axis=0, label="Axial", parent=None, rotate_k=0, flip_lr=False):
        super().__init__(parent)
        self._axis = axis
        self._axis_label = label
        self._ct_data: np.ndarray | None = None
        self._mask: np.ndarray | None = None
        self._seg_visible = False
        self._explanation_attributes = None
        self._explanation_visible = False
        self.overlay = None
        self._overlay = None
        self._overlay_slice_idx = None
        self._explanation_slice_idx = None
        self._wl_dragging = False
        self._wl_start_pos = None
        self._window = 400.0
        self._level = 40.0
        self._measure_points = []
        self._spacing = (1.0, 1.0, 1.0)
        self._measurement_items = []
        self._measure_color = "#2d3748"
        self._setup_ui()
        self._rotate_k = rotate_k
        self._flip_lr = flip_lr
        self._is_aortic_root = False

    def set_explanation(self, attr):
        self._explanation_attributes = attr
        self._explanation_visible = True
        self._explanation_slice_idx = None
        self._show_slice(self.slider.value())

    def clear_explanation(self):
        self._explanation_visible = False
        self._explanation_attributes = None
        self._explanation_slice_idx = None
        if self.overlay is not None:
            self.overlay.setVisible(False)

    def _setup_ui(self):
        # Build the slice viewer and controls.
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QLabel(self._axis_label)
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)

        self.image_view = pg.ImageView()
        self.image_view.ui.graphicsView.setBackground("#0f1218")
        self.image_view.ui.roiBtn.hide()
        self.image_view.ui.menuBtn.hide()
        self.image_view.ui.histogram.hide()
        self.image_view.ui.graphicsView.viewport().installEventFilter(self)
        layout.addWidget(self.image_view)

        controls_widget = QWidget()
        controls_widget.setObjectName("controls_bg")
        controls_widget.setStyleSheet("#controls_bg { background-color: white; }")
        controls = QHBoxLayout(controls_widget)
        controls.setContentsMargins(0, 0, 0, 0)

        self.slice_label = QLabel("Slice: 0")
        self.slider = QSlider(Qt.Horizontal)
        self.toggle_btn = QPushButton("Seg: OFF")
        self.clear_measure_btn = QPushButton("Clear")
        self.clear_measure_btn.setMinimumWidth(60)
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(False)
        self.toggle_btn.setMinimumWidth(70)
        self.slider.setStyleSheet(
            "QSlider::groove:horizontal { background-color: #2d3748; "
            "height: 4px; border-radius: 2px; }"
            "QSlider::handle:horizontal { background-color: #2d3748; "
            "width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }"
        )

        controls.addWidget(self.slice_label)
        controls.addWidget(self.slider, stretch=1)
        controls.addWidget(self.toggle_btn)
        controls.addWidget(self.clear_measure_btn)
        layout.addWidget(controls_widget)

        self.slider.valueChanged.connect(self._on_slice_changed)
        self.toggle_btn.toggled.connect(self._on_toggle_seg)
        self.clear_measure_btn.clicked.connect(self.clear_measurements)

    def _point_to_3d_mm(self, x, y, slice_idx):
        if self._ct_data is None:
            raise RuntimeError("CT data has not been loaded.")
        if not (self._is_aortic_root and self._axis == 2) and self._axis != 1:
            slice_idx = self._ct_data.shape[self._axis] - 1 - slice_idx

        sx, sy, sz = self._spacing[:3]
        if self._axis == 0:
            return np.array([x * sx, y * sy, slice_idx * sz])
        elif self._axis == 1:
            return np.array([x * sx, slice_idx * sy, y * sz])
        else:
            return np.array([slice_idx * sx, x * sy, y * sz])

    def _draw_measurement(self):
        # Measure the distance between two selected points.
        (x1, y1, z1), (x2, y2, z2) = self._measure_points
        p1 = self._point_to_3d_mm(x1, y1, z1)
        p2 = self._point_to_3d_mm(x2, y2, z2)
        dist_mm = np.linalg.norm(p2 - p1)

        line = pg.PlotDataItem(
            [x1, x2], [y1, y2], pen=pg.mkPen(self._measure_color, width=2)
        )
        text = pg.TextItem(
            f"{dist_mm:.1f} mm", color=self._measure_color, anchor=(0.5, 1.0)
        )
        text.setPos((x1 + x2) / 2, (y1 + y2) / 2)

        self.image_view.getView().addItem(line)
        self.image_view.getView().addItem(text)
        self._measurement_items.append(line)
        self._measurement_items.append(text)

    def clear_measurements(self):
        view = self.image_view.getView()
        for item in self._measurement_items:
            with suppress(RuntimeError):
                view.removeItem(item)
        self._measurement_items.clear()
        self._measure_points.clear()

    def eventFilter(self, obj, event):
        # Handle scrolling, measurements and window/level interaction.
        from PyQt5.QtCore import QEvent

        if event.type() == QEvent.Wheel:
            step = 1 if event.angleDelta().y() > 0 else -1
            self.slider.setValue(
                max(
                    self.slider.minimum(),
                    min(self.slider.maximum(), self.slider.value() + step),
                )
            )
            return True

        if event.type() == QEvent.MouseButtonPress:
            if event.button() == Qt.RightButton:
                self._wl_dragging = True
                self._wl_start_pos = event.globalPos()
                self._wl_start_window = self._window
                self._wl_start_level = self._level

            if event.button() == Qt.LeftButton:
                scene_pos = self.image_view.ui.graphicsView.mapToScene(event.pos())
                pos = self.image_view.getView().mapSceneToView(scene_pos)
                x = float(pos.x())
                y = float(pos.y())
                slice_idx = self.slider.value()
                self._measure_points.append((x, y, slice_idx))

                if len(self._measure_points) == 2:
                    self._draw_measurement()
                    self._measure_points = []
                return True

        if event.type() == QEvent.MouseMove:
            if self._wl_dragging:
                if self._wl_start_pos is None:
                    return True
                dx = event.globalPos().x() - self._wl_start_pos.x()
                dy = event.globalPos().y() - self._wl_start_pos.y()
                self._window = max(1.0, self._wl_start_window + dx * 3.0)
                self._level = self._wl_start_level - dy * 1.5
                self._apply_wl()
            return True

        if event.type() == QEvent.MouseButtonRelease:
            if event.button() == Qt.RightButton:
                self._wl_dragging = False
            return True

        return super().eventFilter(obj, event)

    def load_ct_data(self, ct_data, mask, spacing, window_level=None):
        # Initialize the viewer with a new CT volume.
        self.clear_measurements()
        self._ct_data = ct_data
        self._mask = mask
        self._spacing = spacing
        self._overlay_slice_idx = None
        self._explanation_slice_idx = None
        if window_level is None:
            low, level, high = np.percentile(ct_data, (1, 50, 99))
            self._level = float(level)
            self._window = float(high - low)
        else:
            self._window, self._level = window_level

        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(False)

        nslices = ct_data.shape[self._axis]
        self.slider.blockSignals(True)
        self.slider.setRange(0, nslices - 1)
        self.slider.setValue(nslices // 2)
        self.slider.blockSignals(False)

        self._show_slice(nslices // 2)
        self.image_view.getView().autoRange()

    def _get_slice(self, idx):
        if self._ct_data is None or self._mask is None:
            raise RuntimeError("CT data and segmentation have not been loaded.")
        if not (self._is_aortic_root and self._axis == 2) and self._axis != 1:
            idx = self._ct_data.shape[self._axis] - 1 - idx

        if self._axis == 0:
            ct, mask = self._ct_data[:, idx, :], self._mask[:, idx, :]
        elif self._axis == 1:
            ct, mask = self._ct_data[idx], self._mask[idx]
        else:
            ct, mask = self._ct_data[:, :, idx], self._mask[:, :, idx]

        if self._rotate_k:
            ct = np.rot90(ct, k=3)
            mask = np.rot90(mask, k=3)
            ct = np.fliplr(ct)
            mask = np.fliplr(mask)

        if self._is_aortic_root:
            if self._axis == 0:  # Axial
                ct = np.flip(ct, axis=1)
                mask = np.flip(mask, axis=1)
            elif self._axis == 1:  # Sagittal
                ct = np.rot90(ct, k=1)
                mask = np.rot90(mask, k=1)
                ct = np.flip(ct, axis=(0, 1))
                mask = np.flip(mask, axis=(0, 1))

        return ct, mask

    def _compute_integrated_gradients_slice(self, idx):
        if self._explanation_attributes is None:
            return None

        if not (self._is_aortic_root and self._axis == 2) and self._axis != 1:
            idx = self._explanation_attributes.shape[self._axis] - 1 - idx

        if self._axis == 0:
            s = self._explanation_attributes[:, idx, :]
        elif self._axis == 1:
            s = self._explanation_attributes[idx]
        else:
            s = self._explanation_attributes[:, :, idx]

        if self._rotate_k:
            s = np.rot90(s, k=self._rotate_k)
            s = np.fliplr(s)

        if self._is_aortic_root:
            if self._axis == 0:  # Axial
                s = np.flip(s, axis=1)

            if self._axis == 1:  # Sagittal
                # s = np.rot90(s, k=-1)
                s = np.flipud(s)
                # s = np.flip(s, axis=0)
                # s = np.flip(s, axis=1)

        return s

    def _mask_to_rgba(self, mask_slice):
        max_val = mask_slice.max()
        if max_val == 0:
            normed = np.zeros_like(mask_slice)
        else:
            normed = np.where(mask_slice > 0, mask_slice / max_val, 0)

        rgba = np.zeros((*normed.shape, 4), dtype=np.uint8)
        rgba[..., 0] = (normed * 255).astype(np.uint8)
        rgba[..., 2] = ((1 - normed) * 200).astype(np.uint8)
        rgba[..., 3] = np.where(mask_slice > 0, 60, 0).astype(np.uint8)
        return rgba

    def _attribution_to_rgba(self, attr_slice):
        vmax = np.nanmax(np.abs(attr_slice))
        if vmax == 0 or np.isnan(vmax):
            vmax = 1e-8

        norm = attr_slice / vmax
        rgba = np.zeros((*attr_slice.shape, 4), dtype=np.uint8)
        positive = norm > 0
        negative = norm < 0
        rgba[..., 0] = np.where(positive, np.abs(norm) * 255, 0).astype(np.uint8)
        rgba[..., 2] = np.where(negative, np.abs(norm) * 255, 0).astype(np.uint8)
        rgba[..., 3] = (np.abs(norm) * 120).astype(np.uint8)
        return rgba

    def _show_slice(self, idx):
        # Update the displayed slice and overlays.
        if self._ct_data is None or self._mask is None:
            return

        ct_slice, mask_slice = self._get_slice(idx)
        low = self._level - self._window / 2
        high = self._level + self._window / 2
        self.image_view.getImageItem().setImage(
            ct_slice,
            autoLevels=False,
            levels=(low, high),
        )

        if self._seg_visible:
            self._show_segmentation_overlay(idx, mask_slice)
        self.slice_label.setText(f"Slice: {idx}")

        if self._explanation_attributes is not None and self._explanation_visible:
            attribution_slice = self._compute_integrated_gradients_slice(idx)
            if attribution_slice is not None:
                attribution_rgba = self._attribution_to_rgba(attribution_slice)
                if self.overlay is None:
                    self.overlay = pg.ImageItem(attribution_rgba)
                    self.overlay.setCompositionMode(
                        pg.QtGui.QPainter.CompositionMode_SourceOver
                    )
                    self.image_view.getView().addItem(self.overlay)
                else:
                    self.overlay.setImage(attribution_rgba)
                self.overlay.setVisible(True)
                self._explanation_slice_idx = idx

    def _show_segmentation_overlay(self, idx, mask_slice=None):
        if self._overlay_slice_idx == idx and self._overlay is not None:
            self._overlay.setVisible(True)
            return
        if mask_slice is None:
            _, mask_slice = self._get_slice(idx)
        rgba = self._mask_to_rgba(mask_slice)
        if self._overlay is None:
            self._overlay = pg.ImageItem(rgba)
            self._overlay.setCompositionMode(
                pg.QtGui.QPainter.CompositionMode_SourceOver
            )
            self.image_view.getView().addItem(self._overlay)
        else:
            self._overlay.setImage(rgba)
        self._overlay_slice_idx = idx
        self._overlay.setVisible(True)

    def _apply_wl(self):
        low = self._level - self._window / 2
        high = self._level + self._window / 2
        self.image_view.setLevels(low, high)

    def _on_slice_changed(self, val):
        self._show_slice(val)

    def _on_toggle_seg(self, checked):
        self._seg_visible = checked
        self.toggle_btn.setText("Seg: ON" if checked else "Seg: OFF")
        if self._overlay is not None:
            self._overlay.setVisible(checked)
        if checked and self._ct_data is not None:
            self._show_segmentation_overlay(self.slider.value())


class CTWidget(QWidget):
    """Main widget for CT visualization."""

    def __init__(
        self,
        current_data: CurrentData,
        explainability_service,
        parent=None,
        max_3d_dimension=192,
    ):
        super().__init__(parent)

        screen = QGuiApplication.primaryScreen()
        screen_width = screen.size().width() if screen is not None else 1920
        self.title_size = max(10, int(screen_width / 120))
        self.label_size = max(8, int(screen_width / 160))
        self.current_data = current_data
        self.patient = None

        main_splitter = QSplitter(Qt.Vertical)
        main_splitter.setHandleWidth(4)

        top_widget = QWidget()
        top_layout = QHBoxLayout(top_widget)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(0)

        self.plotter = QtInteractor(self, multi_samples=0)
        if self.plotter.iren.interactor is not None:
            self.plotter.iren.interactor.SetDesiredUpdateRate(30.0)
        self.plotter.set_background(color="#2d3748", top="#0f1218")
        top_layout.addWidget(self.plotter.interactor, stretch=3)

        right_layout = QVBoxLayout()
        group_box = QGroupBox("Functions for CT view")
        group_box.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Ignored)
        button_bar = QVBoxLayout()

        self.functions = {
            "Aortic Root ROI": "aortic_root_roi/aorta_img_roi.nii.gz",
            "Heart ROI": "heart_roi/heart_roi.nii.gz",
        }
        for name, filename in self.functions.items():
            btn = QPushButton(name.replace(" ", "\n"))
            btn.clicked.connect(lambda checked, f=filename: self.selected(f))
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            button_bar.addWidget(btn, 1)

        group_box.setLayout(button_bar)
        right_layout.addWidget(group_box, stretch=1)

        right_widget = QWidget()
        right_widget.setLayout(right_layout)
        right_widget.setFixedWidth(320)
        top_layout.addWidget(right_widget, stretch=1)
        main_splitter.addWidget(top_widget)

        bottom_widget = QWidget()
        bottom_layout = QHBoxLayout(bottom_widget)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(2)

        self._ct_coronal = CtSliceWidget(axis=2, label="Coronal")
        self._ct_axial = CtSliceWidget(axis=0, label="Axial")
        self._ct_sagittal = CtSliceWidget(axis=1, label="Sagittal", rotate_k=1)

        for w in (self._ct_axial, self._ct_sagittal, self._ct_coronal):
            bottom_layout.addWidget(w, stretch=1)

        main_splitter.addWidget(bottom_widget)
        main_splitter.setSizes([600, 400])

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.addWidget(main_splitter)

        self.explanation_button = QPushButton("Show CT Explanation")
        self.explanation_button.setCheckable(True)
        self.explanation_button.setEnabled(False)
        self.explanation_button.clicked.connect(self.toggle_ct_explanation)
        button_bar.addWidget(self.explanation_button)

        self.controller = CTController(
            current_data=current_data,
            explainability_service=explainability_service,
            parent=self,
            max_3d_dimension=max_3d_dimension,
        )
        self.controller.explanation_loading_changed.connect(
            self.set_explanation_loading
        )
        self.controller.explanation_checked_changed.connect(
            self.set_explanation_checked
        )
        self.controller.explanation_enabled_changed.connect(
            self.set_explanation_enabled
        )
        self.controller.explanation_ready.connect(self.set_explanation)
        self.controller.clear_explanation_requested.connect(self.clear_all_explanations)
        self.controller.ct_data_ready.connect(self.load_ct_data)
        self.controller.segmentation_ready.connect(self.show_segmentation)

    def toggle_ct_explanation(self, checked):
        self.controller.toggle_ct_explanation(checked)

    def selected(self, filename):
        is_aorta = "aortic_root" in filename
        self._ct_axial._is_aortic_root = is_aorta
        self._ct_sagittal._is_aortic_root = is_aorta
        self._ct_coronal._is_is_aortic_root = is_aorta
        self._ct_coronal._is_aortic_root = is_aorta

        self.controller.select(filename)

    def on_patient_loaded(self, patient):
        self.patient = patient
        self.controller.on_patient_loaded(patient)

    def set_explanation_loading(self, loading: bool):
        self.explanation_button.setEnabled(not loading)
        self.explanation_button.setText(
            "Loading analysis..." if loading else "Show CT Explanation"
        )

    def set_explanation_checked(self, checked: bool):
        self.explanation_button.blockSignals(True)
        self.explanation_button.setChecked(checked)
        self.explanation_button.blockSignals(False)

    def set_explanation_enabled(self, enabled: bool):
        self.explanation_button.setEnabled(enabled)

    def set_explanation(self, attr):
        self._ct_axial.set_explanation(attr)
        self._ct_sagittal.set_explanation(attr)
        self._ct_coronal.set_explanation(attr)

    def clear_all_explanations(self):
        self._ct_axial.clear_explanation()
        self._ct_sagittal.clear_explanation()
        self._ct_coronal.clear_explanation()

    def load_ct_data(self, ct_data, mask, spacing):
        # Initialize the viewer with a new CT volume.
        low, level, high = np.percentile(ct_data, (1, 50, 99))
        window_level = (float(high - low), float(level))
        for w in (self._ct_coronal, self._ct_axial, self._ct_sagittal):
            w.load_ct_data(ct_data, mask, spacing, window_level)

    def show_segmentation(self, mesh, segmentation, a=False):
        self.segmentation(mesh, segmentation, a)

    def segmentation(self, mesh, segmentation, a=False):
        self.plotter.clear()
        mesh = mesh.copy(deep=True)
        scalar_name = mesh.active_scalars_name
        ct_data = np.asarray(mesh.active_scalars, dtype=np.float32)
        seg_data = segmentation.active_scalars

        if ct_data.shape == seg_data.shape:
            masked_values = np.full(ct_data.shape, -4000, dtype=np.float32)
            np.copyto(masked_values, ct_data, where=seg_data > 0)
            mesh.point_data[scalar_name] = masked_values
        else:
            LOGGER.error(
                "Cannot render segmentation: CT shape %s differs from mask shape %s",
                ct_data.shape,
                seg_data.shape,
            )
            return

        opacity = [0.00, 0.01, 0.2, 0.23, 1] if not a else "linear"
        self.plotter.add_volume(
            mesh,
            cmap="inferno",
            clim=[-100, 500],
            show_scalar_bar=False,
            blending="composite",
            opacity=opacity,
            mapper="smart",
            render=False,
        )
        self.plotter.add_scalar_bar(
            title="HU values",
            color="#ffffff",
            title_font_size=self.title_size,
            label_font_size=self.label_size,
        )
        self.plotter.render()

    def clear(self):
        self.plotter.clear()
