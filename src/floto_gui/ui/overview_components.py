"""Reusable widgets composing the main FLOTO overview."""

import logging
import random

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtCore import QByteArray, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtWidgets import (
    QBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from floto_gui.controllers.prediction_controller import PredictionController
from floto_gui.resource_paths import resource_path

LOGGER = logging.getLogger(__name__)


class TypeBox(QWidget):
    """Lets the user select the training model."""

    def __init__(self, on_btn1, on_btn2, on_btn3):
        super().__init__()
        self._compact = False
        self.setObjectName("trainingCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self._layout = QBoxLayout(QBoxLayout.TopToBottom, self)
        self._layout.setContentsMargins(14, 14, 14, 14)
        self._layout.setSpacing(10)

        heading_widget = QWidget()
        heading_layout = QVBoxLayout(heading_widget)
        heading_layout.setContentsMargins(0, 0, 0, 0)
        heading_layout.setSpacing(6)
        heading = QLabel("Training Strategy")
        heading.setProperty("role", "sectionTitle")
        subtitle = QLabel("Select the model used for prediction")
        subtitle.setProperty("role", "secondaryText")
        subtitle.setWordWrap(True)
        heading_layout.addWidget(heading)
        heading_layout.addWidget(subtitle)
        heading_layout.addStretch()

        options_widget = QWidget()
        self._options_layout = QBoxLayout(QBoxLayout.TopToBottom, options_widget)
        self._options_layout.setContentsMargins(0, 0, 0, 0)
        self._options_layout.setSpacing(8)

        self._layout.addWidget(heading_widget)
        self._layout.addWidget(options_widget, 1)
        self.heading = heading
        self._heading_widget = heading_widget
        self.btn_s = []
        btn1 = QToolButton()
        btn2 = QToolButton()
        btn3 = QToolButton()
        btn1.setText("Single-Site\nMünchen")
        btn2.setText("Single-Site\nGöttingen")
        btn3.setText("Multi-Site Training")
        btn1.setIcon(QIcon(QPixmap(resource_path("images/floto_map_munich.png"))))
        btn2.setIcon(QIcon(QPixmap(resource_path("images/floto_map_goettingen.png"))))
        btn3.setIcon(QIcon(QPixmap(resource_path("images/floto_map_multi_site.png"))))
        btn1.clicked.connect(lambda: self.select(btn1, on_btn1))
        btn2.clicked.connect(lambda: self.select(btn2, on_btn2))
        btn3.clicked.connect(lambda: self.select(btn3, on_btn3))
        for btn in [btn1, btn2, btn3]:
            btn.setProperty("role", "selectionCard")
            btn.setIconSize(QSize(84, 84))
            btn.setCheckable(True)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            btn.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            btn.setMinimumHeight(112)
            self._options_layout.addWidget(btn)
            self.btn_s.append(btn)

    def set_compact_mode(self, compact: bool):
        """Arrange the model choices in one readable horizontal row."""
        if self._compact == compact:
            return
        self._compact = compact
        direction = QBoxLayout.LeftToRight if compact else QBoxLayout.TopToBottom
        self._layout.setDirection(direction)
        self._options_layout.setDirection(direction)
        self._heading_widget.setMinimumWidth(145 if compact else 0)
        self._heading_widget.setMaximumWidth(165 if compact else 16777215)
        icon_size = QSize(58, 58) if compact else QSize(84, 84)
        minimum_height = 104 if compact else 112
        for btn in self.btn_s:
            btn.setIconSize(icon_size)
            btn.setMinimumHeight(minimum_height)

    def select(self, clicked_btn, callback):
        # Keep only one training option selected.
        for btn in self.btn_s:
            btn.setChecked(False)
        clicked_btn.setChecked(True)
        if callback is not None:
            callback()

    def set_selected_index(self, selected_index: int):
        """Highlight a model selected through application state."""
        for index, btn in enumerate(self.btn_s):
            btn.setChecked(index == selected_index)

    def clear_selection(self):
        for btn in self.btn_s:
            btn.setChecked(False)


class PredictionBox(QWidget):
    """Starts and displays the TAVI pacemaker prediction."""

    def __init__(
        self, current_data, graph_widget, model_service, explainability_service
    ):
        super().__init__()
        self._compact = False
        self.setObjectName("predictionCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.graph_widget = graph_widget
        self.current_data = current_data

        # The controller handles prediction logic and background execution.
        self.controller = PredictionController(
            current_data=current_data,
            model_service=model_service,
            explainability_service=explainability_service,
        )
        self.controller.loading_changed.connect(self._on_loading)
        self.controller.result_ready.connect(self.result)
        self.controller.error.connect(self.show_error)
        self.controller.modality_contributions_ready.connect(
            self.graph_widget.set_modality_contributions
        )
        self.controller.modality_contributions_error.connect(self.show_error)
        self.controller.modality_contributions_loading_changed.connect(
            self._on_modality_contributions_loading
        )

        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._layout = QBoxLayout(QBoxLayout.TopToBottom, self)
        self._layout.setContentsMargins(16, 16, 16, 16)
        self._layout.setSpacing(12)

        action_widget = QWidget()
        action_layout = QVBoxLayout(action_widget)
        action_layout.setContentsMargins(0, 0, 0, 0)
        action_layout.setSpacing(6)
        heading = QLabel("Prediction for TAVI")
        heading.setProperty("role", "sectionTitle")
        subtitle = QLabel("Permanent pacemaker requirement")
        subtitle.setProperty("role", "secondaryText")
        subtitle.setWordWrap(True)
        self.btn_calc = QPushButton("Start Calculation")
        self.btn_calc.clicked.connect(self.start_calc)
        self.btn_calc.setMinimumHeight(42)
        action_layout.addWidget(heading)
        action_layout.addWidget(subtitle)
        action_layout.addStretch()
        action_layout.addWidget(self.btn_calc)

        self.result_label = QLabel("PPM YES/NO ?")
        self.result_label.setProperty("role", "resultPanel")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setWordWrap(True)
        self.result_label.setMinimumHeight(160)
        self.result_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self._layout.addWidget(action_widget)
        self._layout.addWidget(self.result_label, 1)
        self._action_widget = action_widget

    def set_compact_mode(self, compact: bool):
        """Use a horizontal presentation when the card is below the diagram."""
        if self._compact == compact:
            return
        self._compact = compact
        direction = QBoxLayout.LeftToRight if compact else QBoxLayout.TopToBottom
        self._layout.setDirection(direction)
        self._action_widget.setMinimumWidth(190 if compact else 0)
        self._action_widget.setMaximumWidth(260 if compact else 16777215)
        self.result_label.setMinimumHeight(104 if compact else 160)
        result_policy = QSizePolicy.Expanding if compact else QSizePolicy.Preferred
        vertical_policy = QSizePolicy.Expanding if compact else QSizePolicy.Fixed
        self.result_label.setSizePolicy(result_policy, vertical_policy)

    def _on_modality_contributions_loading(self, loading: bool):
        self.graph_widget.set_modality_contributions_loading(loading)

    def start_calc(self):
        # Forward the prediction request to the controller.
        self.controller.start_prediction(ppm=True)

    def _on_loading(self, loading: bool):
        # Update the UI while the prediction is running.
        self.btn_calc.setEnabled(not loading)
        if loading:
            self.result_label.setText("Calculating prediction...\nPlease wait.")

    def result(self, worker_output):
        # Display the prediction result returned by the controller.
        result, pm, _diagnosis_dict = worker_output
        try:
            patient = self.current_data.get_patient()
            pred = "Yes" if pm == 1.0 else "No"
            ground_truth = "Yes" if patient.get_discharge_pm() == 1 else "No"

            self.result_label.setText(
                f"Confidence score:\t{result}\n\n"
                f"Predicted label:\t{pred}\n\n"
                f"Ground truth:\t{ground_truth}"
            )
            self.graph_widget.set_result(result, pm)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
            LOGGER.error("Could not display prediction result: %s", error)
            self.show_error("Error displaying results")

    def show_error(self, message: str):
        self.result_label.setText(message)

    def clear_pred(self):
        self.result_label.setText("PPM YES/NO ?")
        self.graph_widget.clear_result()
        self.controller.reset()


class VerticalExplanationLabel(QWidget):
    """Clickable explanation prompt rendered vertically in its own column."""

    clicked = pyqtSignal()

    def __init__(self, text: str):
        super().__init__()
        self._text = text
        text_without_last_word, last_word = text.rsplit(" ", 1)
        self._display_text = f"{text_without_last_word}\n{last_word}".replace(
            " - ", " -\n", 1
        )
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Ignored)
        self.setFixedWidth(self.sizeHint().width())

    def text(self):
        return self._text

    def sizeHint(self):
        metrics = self.fontMetrics()
        lines = self._display_text.splitlines()
        return QSize(
            metrics.height() * len(lines) + 12,
            max(metrics.horizontalAdvance(line) for line in lines) + 12,
        )

    def minimumSizeHint(self):
        return self.sizeHint()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.TextAntialiasing)
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.translate(0, self.height())
        painter.rotate(-90)
        painter.drawText(
            QRectF(0, 0, self.height(), self.width()),
            Qt.AlignCenter,
            self._display_text,
        )
        painter.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class SmallCanvas(FigureCanvasQTAgg):
    """Small Matplotlib canvas used by the preview widgets."""

    clicked = pyqtSignal()

    def __init__(self, figsize=(3.5, 2.2)):
        self.fig = Figure(figsize=figsize, dpi=70)
        self.fig.patch.set_facecolor("white")
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background-color: white;")

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class CTPreview(QWidget):
    """Shows one CT slice in the patient overview."""

    clicked = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.setStyleSheet("background-color: white;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        # A slightly taller canvas gives the square CT slice more visual weight
        # without changing the width of the complete preview column.
        self.canvas = SmallCanvas(figsize=(3.2, 2.4))
        self.canvas.clicked.connect(self.clicked.emit)
        layout.addWidget(self.canvas)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def display_slice(self, slice_2d):
        # Replace the current preview with the selected CT slice.
        self.canvas.fig.clear()
        ax = self.canvas.fig.add_subplot(111)

        if slice_2d is None:
            ax.text(0.5, 0.5, "No CT", ha="center", va="center", fontsize=8)
            ax.axis("off")
            self.canvas.draw()
            return

        ax.imshow(slice_2d, cmap="gray")
        ax.axis("off")
        self.canvas.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.canvas.draw()

    def clear(self):
        self.canvas.fig.clear()
        self.canvas.draw()


class ECGPreview(QWidget):
    """Shows all twelve ECG leads in the patient overview."""

    clicked = pyqtSignal()

    def __init__(self, lead_names):
        super().__init__()
        self.lead_names = lead_names
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.setStyleSheet("background-color: white;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.canvas = SmallCanvas()
        self.canvas.clicked.connect(self.clicked.emit)
        layout.addWidget(self.canvas)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def display_ecg(self, ecg, freq):
        # Build a time axis from the sampling frequency and plot all leads.
        self.canvas.fig.clear()

        if ecg is None:
            ax = self.canvas.fig.add_subplot(111)
            ax.text(0.5, 0.5, "No ECG", ha="center", va="center", fontsize=8)
            ax.axis("off")
            self.canvas.draw()
            return
        t = np.arange(ecg.shape[1]) / freq
        for i in range(12):
            ax = self.canvas.fig.add_subplot(12, 1, i + 1)
            ax.plot(t, ecg[i], linewidth=0.35, color="#2d3748")
            ax.set_xlim(0, 10)
            ax.set_yticks([])
            ax.set_xticks([])
            ax.set_ylabel(self.lead_names[i], rotation=0, labelpad=8, fontsize=5)
            for spine in ax.spines.values():
                spine.set_linewidth(0.25)
        self.canvas.fig.subplots_adjust(
            left=0.13, right=0.98, top=0.98, bottom=0.02, hspace=0.05
        )
        self.canvas.draw()

    def clear(self):
        self.canvas.fig.clear()
        self.canvas.draw()


class ModalitiesBox(QWidget):
    """Displays anonymized demographic patient data."""

    clicked = pyqtSignal()

    def __init__(self, current_data):
        super().__init__()
        self.current_data = current_data
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.setStyleSheet("background-color: white;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.label = QLabel("")
        self.label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.label.setWordWrap(True)
        layout.addWidget(self.label)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def anonymize(self, modalities):
        radius = 3
        random.seed(42)
        offset = random.randint(0, radius)
        modalities = modalities.copy()
        for name in ("height", "weight", "age"):
            value = modalities[name]
            modalities[name] = f"{value - radius + offset} - {value + radius + offset}"
        return modalities

    def load_patient(self, patient):
        modalities = self.anonymize(patient.get_modalities())
        patient_id = self.current_data.get_patient().get_patient_id()
        self.label.setText(
            f"Patient: \t{patient_id}\n"
            f"Height: \t{modalities['height']} cm\n"
            f"Weight: \t{modalities['weight']} kg\n"
            f"Sex: \t{modalities['sex']}\n"
            f"Age: \t{modalities['age']}"
        )

    def clear(self):
        self.label.setText("")


class ProsthesisBox(QWidget):
    """Displays the selected prosthesis and size."""

    def __init__(self, current_data):
        super().__init__()
        self.current_data = current_data
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.setStyleSheet("background-color: white;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.label = QLabel("")
        self.label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.label.setWordWrap(True)
        layout.addWidget(self.label)

    def update_data(self):
        self.label.setText(
            f"The patient received a {self.current_data.get_prosthesis()} "
            f"with size {self.current_data.get_size()} mm "
            "at University Hospital Heidelberg"
        )

    def clear(self):
        self.label.setText("")


class MultimodalGraphic(QWidget):
    """Displays the multimodal model diagram and prediction result."""

    # The source SVG contains an unused strip on its right. Excluding it from
    # layout calculations lets the useful diagram occupy more horizontal space.
    SVG_NATIVE_WIDTH = 1086
    NATIVE_WIDTH = 980
    NATIVE_HEIGHT = 957

    def __init__(self):
        super().__init__()
        self._modality_contributions = None
        self._modality_contributions_loading = False
        self._baseline_logit = None
        self._patient_logit = None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background-color: white;")
        with open(resource_path("images/multimodal_architecture.svg"), "rb") as f:
            self._svg_bytes = f.read()
        self._confidence = None
        self._pm = None
        self._renderer = QSvgRenderer(QByteArray(self._svg_bytes))
        self._svg_native_w = self.NATIVE_WIDTH
        self._svg_native_h = self.NATIVE_HEIGHT

    def sizeHint(self):
        return QSize(self.NATIVE_WIDTH, self.NATIVE_HEIGHT)

    def set_modality_contributions(self, result):
        self._modality_contributions = result["contributions"]
        self._baseline_logit = result["baseline_logit"]
        self._patient_logit = result["patient_logit"]
        self._modality_contributions_loading = False
        self.update()

    def set_modality_contributions_loading(self, loading):
        self._modality_contributions_loading = loading
        if loading:
            self._modality_contributions = None
            self._baseline_logit = None
            self._patient_logit = None
        self.update()

    @staticmethod
    def _format_modality_contribution(value):
        return f"Shapley: {value:+.2f}"

    @staticmethod
    def _format_logit(label, value):
        return f"{label} logit: {value:+.2f}"

    def clear_result(self):
        self._confidence = None
        self._pm = None
        self._modality_contributions = None
        self._modality_contributions_loading = False
        self._baseline_logit = None
        self._patient_logit = None
        self.update()

    def set_result(self, confidence, pm):
        self._confidence = confidence
        self._pm = pm
        self.update()

    def _render_rect(self):
        """Return centered bounds that preserve the SVG's native aspect ratio."""
        scale = min(
            self.width() / self._svg_native_w,
            self.height() / self._svg_native_h,
        )
        width = self._svg_native_w * scale
        height = self._svg_native_h * scale
        return QRectF(
            (self.width() - width) / 2,
            (self.height() - height) / 2,
            width,
            height,
        )

    def _scale(self, value, axis="x"):
        render_rect = self._render_rect()
        if axis == "x":
            return int(value * render_rect.width() / self._svg_native_w)
        return int(value * render_rect.height() / self._svg_native_h)

    def _position(self, value, axis="x"):
        render_rect = self._render_rect()
        if axis == "x":
            return int(render_rect.x() + self._scale(value, axis))
        return int(render_rect.y() + self._scale(value, axis))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(255, 255, 255))
        render_rect = self._render_rect()
        scale = render_rect.height() / self.NATIVE_HEIGHT
        painter.save()
        painter.setClipRect(render_rect)
        self._renderer.render(
            painter,
            QRectF(
                render_rect.x(),
                render_rect.y(),
                self.SVG_NATIVE_WIDTH * scale,
                self.NATIVE_HEIGHT * scale,
            ),
        )
        painter.restore()

        if self._pm is not None:
            if self._pm == 1.0:
                x, y, w, h = 748, 641, 58, 15
            else:
                x, y, w, h = 825, 641, 85, 15

            sx = self._position(x, "x")
            sy = self._position(y, "y")
            sw = self._scale(w, "x")
            sh = self._scale(h, "y")

            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(197, 63, 92, 130))
            painter.drawRect(sx, sy, sw, sh)

        if self._confidence is not None:
            painter.setPen(QColor(0, 0, 0))
            font_size = max(6, self._scale(10, "y"))
            painter.setFont(QFont("sans-serif", font_size))
            painter.drawText(
                self._position(750, "x"),
                self._position(y + 30, "y"),
                self._scale(220, "x"),
                self._scale(20, "y"),
                Qt.AlignLeft,
                f"Confidence Score: {self._confidence:.2f}",
            )
        if self._baseline_logit is not None and self._patient_logit is not None:
            painter.setPen(QColor(0, 0, 0))
            font_size = max(6, self._scale(9, "y"))
            painter.setFont(QFont("sans-serif", font_size))
            for label, value, y_position in (
                ("All-missing", self._baseline_logit, 705),
                ("Patient", self._patient_logit, 730),
            ):
                painter.drawText(
                    self._position(748, "x"),
                    self._position(y_position, "y"),
                    self._scale(220, "x"),
                    self._scale(20, "y"),
                    Qt.AlignLeft,
                    self._format_logit(label, value),
                )
        contribution_positions = {
            "CT": (450, 77),
            "ECG": (450, 321),
            "Demographics": (450, 569),
            "Prosthesis": (450, 805),
        }
        if self._modality_contributions_loading:
            painter.setPen(QColor(120, 120, 120))
            font_size = max(6, self._scale(10, "y"))
            painter.setFont(QFont("sans-serif", font_size))
            for _key, (x, y) in contribution_positions.items():
                painter.drawText(
                    self._position(x, "x"),
                    self._position(y, "y"),
                    self._scale(150, "x"),
                    self._scale(20, "y"),
                    Qt.AlignLeft,
                    "Shapley: …",
                )
        if self._modality_contributions is not None:
            painter.setPen(QColor(0, 0, 0))
            font_size = max(6, self._scale(10, "y"))
            painter.setFont(QFont("sans-serif", font_size))
            for key, value in self._modality_contributions.items():
                if key not in contribution_positions:
                    continue
                x, y = contribution_positions[key]
                painter.drawText(
                    self._position(x, "x"),
                    self._position(y, "y"),
                    self._scale(150, "x"),
                    self._scale(20, "y"),
                    Qt.AlignLeft,
                    self._format_modality_contribution(value),
                )

        painter.end()
