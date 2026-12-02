import logging
from contextlib import suppress

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from floto_gui.controllers.ecg_controller import ECGController
from floto_gui.controllers.prediction_controller import PredictionController

LOGGER = logging.getLogger(__name__)


def _seismic_color(val, vmax, gamma=0.35):
    val = float(val)
    if vmax <= 0 or np.isnan(val):
        return (1.0, 1.0, 1.0)

    mag = min(abs(val) / vmax, 1.0)
    mag = mag**gamma

    if val >= 0:
        t = mag
        return (1.0, 1.0 - t, 1.0 - t)
    else:
        t = mag
        return (t, t, 1.0)


class MplCanvas(QWidget):
    """Interactive ECG visualization."""

    def __init__(self, ecg_leads, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._info_label = QLabel("Right-click: Set the first measurement line")
        self._info_label.setStyleSheet(
            "background-color: white; color: #2d3748; padding: 4px 8px; "
        )
        layout.addWidget(self._info_label)

        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground("#ffffff")
        layout.addWidget(self._glw)

        self._plots: list[pg.PlotItem] = []
        self._cursors = []  # [[lines_group1], [lines_group2]]
        self._cursor_x = []  # [x1, x2]
        self._cursor_lead = []
        self._ecg_data = None
        self._freq = 10000
        self._explanation_attributes = None
        self._explanation_items = []

        self.ecg_leads = ecg_leads
        for i, lead in enumerate(self.ecg_leads):
            ax = self._glw.addPlot(row=i, col=0)
            ax.getAxis("left").setLabel(lead)
            ax.getAxis("left").label.setDefaultTextColor(pg.mkColor("#2d3748"))
            ax.getAxis("left").setWidth(36)
            ax.getAxis("left").setStyle(tickLength=0, showValues=False)
            ax.getAxis("left").setPen(pg.mkPen(None))
            ax.showAxis("right", False)
            ax.showAxis("top", False)
            ax.getAxis("top").setPen(pg.mkPen(None))
            ax.setMenuEnabled(False)
            ax.setMouseEnabled(x=True, y=False)
            ax.getViewBox().setBorder(None)
            ax.getAxis("bottom").setPen(pg.mkPen("#2d3748"))
            ax.getAxis("bottom").setTextPen(pg.mkPen("#2d3748"))

            if i < 11:
                ax.getAxis("bottom").setStyle(showValues=False, tickLength=0)
                ax.getAxis("bottom").setPen(pg.mkPen(None))
            else:
                ax.setLabel("bottom", "Zeit (s)", color="#2d3748")

            if i > 0:
                ax.setXLink(self._plots[0])

            ax.scene().sigMouseClicked.connect(
                lambda event, lead_idx=i: self._on_click(event, lead_idx)
            )
            self._plots.append(ax)
            ax.getAxis("left").setLabel(f'<span style="color:#2d3748">{lead}</span>')

        self._glw.ci.layout.setSpacing(0)
        self._glw.ci.layout.setContentsMargins(0, 0, 0, 0)

    def _get_amplitude_at(self, lead_idx, x):
        """Returns the amplitude of the ECG signal at time x in seconds."""
        if self._ecg_data is None:
            return None
        if lead_idx < 0 or lead_idx >= self._ecg_data.shape[0]:
            return None

        idx = round(x * self._freq)
        idx = max(0, min(idx, self._ecg_data.shape[1] - 1))
        val = self._ecg_data[lead_idx, idx]
        if np.isnan(val):
            return None
        return float(val)

    def _on_click(self, event, lead_idx):
        # Add measurement lines after a right mouse click.
        if event.button() != Qt.RightButton:
            return

        pos = event.scenePos()
        ax = self._plots[lead_idx]
        if not ax.sceneBoundingRect().contains(pos):
            return
        x = ax.vb.mapSceneToView(pos).x()

        # After two lines: reset everything
        if len(self._cursor_x) >= 2:
            for group in self._cursors:
                for line in group:
                    for p in self._plots:
                        with suppress(RuntimeError):
                            p.removeItem(line)
            self._cursor_x.clear()
            self._cursors.clear()
            self._cursor_lead.clear()
            self._info_label.setText("Rechtsklick: erste Messlinie setzen")
            return

        color = "#e05c8a" if len(self._cursor_x) == 0 else "#2d3748"
        group = []
        for p in self._plots:
            line = pg.InfiniteLine(
                pos=x, angle=90, pen=pg.mkPen(color=color, width=1, style=Qt.DashLine)
            )
            p.addItem(line)
            group.append(line)

        # Amplitude point as a marker in the selected lead
        amp = self._get_amplitude_at(lead_idx, x)
        if amp is not None:
            marker = pg.ScatterPlotItem(
                x=[x],
                y=[amp],
                symbol="o",
                size=10,
                pen=pg.mkPen(color),
                brush=pg.mkBrush(color),
            )
            self._plots[lead_idx].addItem(marker)
            group.append(marker)

        self._cursors.append(group)
        self._cursor_x.append(x)
        self._cursor_lead.append((lead_idx, amp))
        self._update_info()

    def _update_info(self):

        if len(self._cursor_x) == 1:
            lead_idx, amp = self._cursor_lead[0]
            amp_str = f"{amp / 1000:.2f} mV" if amp is not None else "—"
            self._info_label.setText(
                f"Linie 1 @ {self._cursor_x[0]:.3f} s | "
                f"Amplitude ({self.ecg_leads[lead_idx]}): {amp_str} | "
                f"Rechtsklick für zweite Linie"
            )

        elif len(self._cursor_x) == 2:  ##hier nochmal schauen ob noch was hinzufügen
            dt = abs(self._cursor_x[1] - self._cursor_x[0])
            # hr = 60.0 / dt if dt > 0 else 0
            l1_idx, a1 = self._cursor_lead[0]
            l2_idx, a2 = self._cursor_lead[1]
            if l1_idx == l2_idx and a1 is not None and a2 is not None:
                (a2 - a1) * 1000
                self.ecg_leads[l1_idx]
                self._info_label.setText(f"Δt: {dt * 1000:.1f} ms")
            else:
                self._info_label.setText(f"Δt: {dt * 1000:.1f} ms")

    def plot_ecg(self, ecg, freq):
        # Display all ECG leads.
        self._remove_explanation_items()
        self._ecg_data = ecg
        self._freq = freq
        t = np.arange(ecg.shape[1]) / freq

        for i, ax in enumerate(self._plots):
            ax.clear()
            y = ecg[i]
            segments = self._get_valid_segments(y)
            for seg in segments:
                if len(seg) > 1:
                    ax.plot(t[seg], y[seg], pen=pg.mkPen(color="#e9aabc", width=1))

            ax.setXRange(0, 10, padding=0)
            mn = np.nanmin(y)
            mx = np.nanmax(y)
            pad = (mx - mn) * 0.1 or 0.1
            ax.setYRange(mn - pad, mx + pad, padding=0)

        if self._explanation_attributes is not None:
            self._draw_explanation()

    def _get_valid_segments(self, y):
        valid_idx = np.where(~np.isnan(y))[0]
        if len(valid_idx) <= 1:
            return []
        return np.split(valid_idx, np.where(np.diff(valid_idx) > 1)[0] + 1)

    def set_explanation(self, attr_ecg):
        self._explanation_attributes = attr_ecg
        self._draw_explanation()

    def clear_explanation(self):
        self._remove_explanation_items()
        self._explanation_attributes = None

    def _remove_explanation_items(self):
        for ax, item in self._explanation_items:
            with suppress(RuntimeError):
                ax.removeItem(item)
        self._explanation_items.clear()

    def _draw_explanation(self):
        # Draw signed occlusion effects as a colored overlay.
        self._remove_explanation_items()
        if self._ecg_data is None or self._explanation_attributes is None:
            return

        attr = self._explanation_attributes
        if attr.ndim == 1:
            attr = attr[np.newaxis, :]

        global_vmax = np.nanmax(np.abs(attr))
        if global_vmax == 0:
            return
        global_vmax = float(global_vmax)
        max_stripes = 500

        for lead_idx, ax in enumerate(self._plots):
            if lead_idx >= attr.shape[0]:
                continue

            lead_attr = attr[lead_idx].astype(float)
            n_ecg = self._ecg_data.shape[1]
            if lead_attr.shape[0] != n_ecg:
                lead_attr = np.interp(
                    np.linspace(0, len(lead_attr) - 1, n_ecg),
                    np.arange(len(lead_attr)),
                    lead_attr,
                )

            n = len(lead_attr)
            step = max(1, n // max_stripes)

            for i in range(0, n - step, step):
                chunk = lead_attr[i : i + step]
                val = float(np.nanmean(chunk))

                r, g, b = _seismic_color(val, global_vmax)

                strength = min(abs(val) / global_vmax, 1.0) ** 0.35
                alpha = int(40 + strength * 180)

                start_t = i / self._freq
                end_t = (i + step) / self._freq
                brush = pg.mkBrush(int(r * 255), int(g * 255), int(b * 255), alpha)

                region = pg.LinearRegionItem(
                    values=[start_t, end_t],
                    orientation="vertical",
                    movable=False,
                    brush=brush,
                )
                region.setZValue(-10)
                region.lines[0].setPen(pg.mkPen(None))
                region.lines[1].setPen(pg.mkPen(None))
                ax.addItem(region)
                self._explanation_items.append((ax, region))


class DiagnosisWidget(QWidget):
    """Displays predicted ECG diagnoses."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        self.table = QTableWidget()
        self.table.setColumnCount(2)
        self.table.setHorizontalHeaderLabels(["Diagnosis", "Probability"])
        horizontal_header = self.table.horizontalHeader()
        if horizontal_header is None:
            raise RuntimeError("Diagnosis table has no horizontal header.")
        horizontal_header.setSectionResizeMode(0, QHeaderView.Stretch)
        horizontal_header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        vertical_header = self.table.verticalHeader()
        if vertical_header is None:
            raise RuntimeError("Diagnosis table has no vertical header.")
        vertical_header.setVisible(False)
        self.table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.table)

    def set_diagnoses(self, diagnoses: dict):
        self.table.setRowCount(0)
        for row, (name, prob) in enumerate(
            sorted(diagnoses.items(), key=lambda x: x[1], reverse=True)
        ):
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(name))
            self.table.setItem(row, 1, QTableWidgetItem(f"{prob * 100:.1f}%"))

    def clear_diagnoses(self):
        self.table.setRowCount(0)

    def show_error(self, message: str):
        self.table.setRowCount(1)
        self.table.setItem(0, 0, QTableWidgetItem("Error"))
        self.table.setItem(0, 1, QTableWidgetItem(message))


class ECGWidget(QWidget):
    """Main widget for ECG visualization and prediction."""

    def __init__(
        self,
        current_data,
        model_service,
        explainability_service,
        parent=None,
    ):
        super().__init__(parent)
        self.current_data = current_data
        self.patient = None
        self.model_service = model_service
        self.pred_controller = PredictionController(
            current_data=current_data,
            model_service=self.model_service,
            explainability_service=explainability_service,
            parent=self,
        )
        self.pred_controller.result_ready.connect(self.result)
        self.pred_controller.loading_changed.connect(self._on_prediction_loading)
        self.pred_controller.error.connect(self._show_prediction_error)
        self.btn_s = []

        main_layout = QHBoxLayout()
        self.setLayout(main_layout)

        self.canvas = MplCanvas(model_service.model_loader.config["ecg_leads"], self)
        self.button = QVBoxLayout()
        main_layout.addWidget(self.canvas, stretch=3)

        right_layout = QVBoxLayout()

        self.btn_calc = QPushButton("Start Calculation")
        self.btn_calc.setMinimumHeight(45)
        self.btn_calc.clicked.connect(self.start_calc)

        self.explanation_button = QPushButton("Show ECG Explanation")
        self.explanation_button.setCheckable(True)
        self.explanation_button.setMinimumHeight(45)
        self.explanation_button.clicked.connect(self.toggle_ecg_explanation)
        right_layout.addWidget(self.explanation_button)

        right_layout.addWidget(self.btn_calc)

        self.diagnosis_widget = DiagnosisWidget()
        right_layout.addWidget(self.diagnosis_widget, 1)

        right_layout.addLayout(self.button)

        right_widget = QWidget()
        right_widget.setLayout(right_layout)
        right_widget.setFixedWidth(340)

        main_layout.addWidget(right_widget, stretch=2)
        self.button.addStretch()

        self.controller = ECGController(
            current_data=current_data,
            explainability_service=explainability_service,
            parent=self,
        )
        self.controller.ecg_ready.connect(self.display_ecg)
        self.controller.reset_measurement_requested.connect(self.reset_measurement_info)
        self.controller.diagnoses_ready.connect(self.set_diagnoses)
        self.controller.prediction_loading_changed.connect(self._on_prediction_loading)
        self.controller.explanation_loading_changed.connect(
            self.set_explanation_loading
        )
        self.controller.explanation_checked_changed.connect(
            self.set_explanation_checked
        )
        self.controller.explanation_ready.connect(self.set_explanation)
        self.controller.clear_explanation_requested.connect(self.clear_explanation)

    def toggle_ecg_explanation(self, checked):
        self.controller.toggle_ecg_explanation(checked)

    def _show_prediction_error(self, message: str):
        self.diagnosis_widget.show_error(message)

    def _on_prediction_loading(self, loading: bool):
        self.btn_calc.setEnabled(not loading)
        self.btn_calc.setText("Calculating..." if loading else "Start Calculation")

    def start_calc(self):
        self._prediction_request_patient = self.patient
        self.pred_controller.start_prediction(ppm=False)

    def result(self, worker_output):
        if self._prediction_request_patient is not self.patient:
            return
        _result, _pm, diagnosis_dict = worker_output
        try:
            probabilities = diagnosis_dict[0]["probabilities"]
            self.set_diagnoses(probabilities)
        except (IndexError, KeyError, TypeError) as error:
            LOGGER.error("Invalid ECG diagnosis result: %s", error)
            self.diagnosis_widget.show_error("Invalid diagnosis result")

    def set_explanation_loading(self, loading: bool):
        self.explanation_button.setEnabled(not loading)
        self.explanation_button.setText(
            "Loading analysis..." if loading else "Show ECG Explanation"
        )

    def set_explanation_checked(self, checked: bool):
        self.explanation_button.blockSignals(True)
        self.explanation_button.setChecked(checked)
        self.explanation_button.blockSignals(False)

    def display_ecg(self, ecg, freq):
        self.canvas.plot_ecg(ecg, freq)

    def reset_measurement_info(self):
        self.canvas._cursor_x.clear()
        self.canvas._cursors.clear()
        self.canvas._cursor_lead.clear()
        self.canvas._info_label.setText("Right-click to set a measurement line")

    def set_explanation(self, attr):
        self.canvas.set_explanation(attr)

    def clear_explanation(self):
        self.canvas.clear_explanation()

    def set_diagnoses(self, diagnoses: dict):
        self.diagnosis_widget.set_diagnoses(diagnoses)

    def clear_diagnoses(self):
        self.diagnosis_widget.clear_diagnoses()

    def select(self, clicked_btn, callback):
        for btn in self.btn_s:
            btn.setChecked(False)
        clicked_btn.setChecked(True)
        callback()

    def on_patient_loaded(self, patient):
        self.patient = patient
        self.controller.on_patient_loaded(patient)
        self.clear_diagnoses()
