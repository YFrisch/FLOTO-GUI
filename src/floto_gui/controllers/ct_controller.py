import logging
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal

from floto_gui.services.ct_service import CTService
from floto_gui.services.thread_service import ThreadService

LOGGER = logging.getLogger(__name__)
MAX_3D_DIMENSION = 192


class CTController(QObject):
    """Coordinates CT visualization and explainability."""

    explanation_loading_changed = pyqtSignal(bool)
    explanation_checked_changed = pyqtSignal(bool)
    explanation_enabled_changed = pyqtSignal(bool)
    explanation_ready = pyqtSignal(object)
    clear_explanation_requested = pyqtSignal()
    ct_data_ready = pyqtSignal(object, object, object)
    segmentation_ready = pyqtSignal(object, object, bool)

    def __init__(
        self,
        current_data,
        explainability_service,
        parent=None,
        max_3d_dimension=MAX_3D_DIMENSION,
    ):
        super().__init__(parent)
        if max_3d_dimension < 2:
            raise ValueError("max_3d_dimension must be at least 2")
        self.current_data = current_data
        self.ct_service = CTService()
        self.explainability_thread = ThreadService(self)
        self.ct_loading_thread = ThreadService(self)
        self.explainability_service = explainability_service
        self.patient = None
        self._ct_cache = {}
        self._selection_request = 0
        self._pending_selection = None
        self._max_3d_dimension = int(max_3d_dimension)

    def on_patient_loaded(self, patient):
        # Reset the CT view after loading a new patient.
        self.patient = patient
        self._selection_request += 1
        self._pending_selection = None
        self._ct_cache.clear()
        self.clear_explanation_requested.emit()
        self.explanation_checked_changed.emit(False)
        self.explanation_enabled_changed.emit(False)
        self.select("heart_roi/heart_roi.nii.gz")

    def toggle_ct_explanation(self, checked):
        # Start or hide the CT explainability view.
        if self.patient is None:
            self.explanation_checked_changed.emit(False)
            return

        if not checked:
            self.clear_explanation_requested.emit()
            return

        if self.explainability_thread.is_running():
            return

        self.explanation_loading_changed.emit(True)
        started = self.explainability_thread.run(
            self.explainability_service.get_ct_explanation,
            self._on_explanation_finished,
        )
        if not started:
            self.explanation_loading_changed.emit(False)

    def _on_explanation_finished(self, data):
        # Process the explanation calculation.
        self.explanation_loading_changed.emit(False)

        if isinstance(data, Exception):
            LOGGER.error("CT explanation failed: %s", data)
            self.explanation_checked_changed.emit(False)
            return

        attr = data["attr"]
        attr = np.squeeze(attr)
        attr = np.transpose(attr, (2, 1, 0))
        self.explanation_ready.emit(attr)

    def select(self, filename):
        # Load the selected CT volume and segmentation.
        if self.patient is None:
            return

        is_aorta = filename == "aortic_root_roi/aorta_img_roi.nii.gz"
        self.explanation_enabled_changed.emit(is_aorta)

        if not is_aorta:
            self.explanation_checked_changed.emit(False)
            self.clear_explanation_requested.emit()

        path = Path(self.patient.get_patient_folder()) / filename
        path_h = self.ct_service.get_heart_seg_path(self.patient)
        path_a = self.ct_service.get_aortic_root_seg_path(self.patient)

        if not path.exists():
            return

        seg_path = path_a if is_aorta else path_h
        if not seg_path.exists():
            return

        self._selection_request += 1
        request_id = self._selection_request
        cache_key = (str(self.patient.get_patient_folder()), filename)
        cached = self._ct_cache.get(cache_key)
        if cached is not None:
            self._pending_selection = None
            self._emit_visualization_data(cached, is_aorta)
            return

        self._pending_selection = (
            request_id,
            cache_key,
            path,
            seg_path,
            is_aorta,
        )
        self._start_pending_selection()

    def _start_pending_selection(self):
        if self._pending_selection is None or self.ct_loading_thread.is_running():
            return

        request = self._pending_selection
        self._pending_selection = None
        request_id, cache_key, path, seg_path, is_aorta = request
        started = self.ct_loading_thread.run(
            self._load_visualization_data,
            self._on_visualization_data_ready,
            request_id,
            cache_key,
            path,
            seg_path,
            is_aorta,
        )
        if started and self.ct_loading_thread.thread is not None:
            self.ct_loading_thread.thread.finished.connect(
                self._start_pending_selection
            )

    def _load_visualization_data(self, request_id, cache_key, path, seg_path, is_aorta):
        data = self.ct_service.load_visualization_data(
            path,
            seg_path,
            rotate90=not is_aorta,
            anonymize=not is_aorta,
            max_3d_dimension=self._max_3d_dimension,
        )
        return request_id, cache_key, is_aorta, data

    def _on_visualization_data_ready(self, result):
        if isinstance(result, Exception):
            LOGGER.error("CT loading failed: %s", result)
            return

        request_id, cache_key, is_aorta, data = result
        self._ct_cache[cache_key] = data
        if request_id != self._selection_request:
            return
        self._emit_visualization_data(data, is_aorta)

    def _emit_visualization_data(self, data, is_aorta):
        mesh, segmentation, ct_data, mask, spacing = data
        self.segmentation_ready.emit(mesh, segmentation, is_aorta)
        self.ct_data_ready.emit(ct_data, mask, spacing)
