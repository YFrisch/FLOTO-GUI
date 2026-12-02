"""Main FLOTO patient overview window."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication,
    QBoxLayout,
    QFrame,
    QGridLayout,
    QLabel,
    QMainWindow,
    QScrollArea,
    QSizePolicy,
    QWidget,
)

from floto_gui.controllers.floto_controller import FlotoController
from floto_gui.domain.fm_type import FMType
from floto_gui.domain.prosthesis import Prosthesis
from floto_gui.ui.explainability_viewer import ExplainabilityViewer
from floto_gui.ui.left_bar import LeftBar
from floto_gui.ui.overview_components import (
    CTPreview,
    ECGPreview,
    ModalitiesBox,
    MultimodalGraphic,
    PredictionBox,
    ProsthesisBox,
    TypeBox,
    VerticalExplanationLabel,
)
from floto_gui.ui.patient_dialog import PatientDialog


class _VisualizationWidget(QWidget):
    """Keeps patient previews and their model rows centered and aligned."""

    PREVIEW_NATIVE_WIDTH = 330
    CARD_PADDING = 6

    def __init__(self, preview_widget, graph_widget):
        super().__init__()
        self.setObjectName("visualizationCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self._preview_widget = preview_widget
        self._graph_widget = graph_widget
        self._preview_widget.setParent(self)
        self._graph_widget.setParent(self)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._preview_width = self.PREVIEW_NATIVE_WIDTH

    def set_compact_mode(self, compact: bool):
        """Give the diagram more width without breaking row alignment."""
        self._preview_width = 300 if compact else self.PREVIEW_NATIVE_WIDTH
        self._preview_widget.setMinimumWidth(self._preview_width)
        self.updateGeometry()

    def resizeEvent(self, event):
        available_width = max(0, self.width() - 2 * self.CARD_PADDING)
        available_height = max(0, self.height() - 2 * self.CARD_PADDING)
        native_width = MultimodalGraphic.NATIVE_WIDTH
        native_height = MultimodalGraphic.NATIVE_HEIGHT

        # Scale the complete preview/diagram composition up together. On smaller
        # windows, keep the text column readable and use the remainder for the SVG.
        shared_scale = min(
            available_width / (self._preview_width + native_width),
            available_height / native_height,
        )
        if shared_scale >= 1:
            preview_width = round(self._preview_width * shared_scale)
            graph_scale = shared_scale
        else:
            preview_width = min(self._preview_width, available_width)
            graph_scale = min(
                max(0, available_width - preview_width) / native_width,
                available_height / native_height,
            )

        graph_width = round(native_width * graph_scale)
        visualization_height = round(native_height * graph_scale)
        visualization_width = preview_width + graph_width
        x = self.CARD_PADDING + (available_width - visualization_width) // 2
        y = self.CARD_PADDING + (available_height - visualization_height) // 2

        self._preview_widget.setGeometry(x, y, preview_width, visualization_height)
        self._graph_widget.setGeometry(
            x + preview_width,
            y,
            graph_width,
            visualization_height,
        )
        super().resizeEvent(event)


class _AspectRatioPreview(QWidget):
    """Centers a preview without distorting its intended aspect ratio."""

    def __init__(
        self,
        preview,
        aspect_ratio: float,
        scale: float = 1.0,
        align_right: bool = False,
    ):
        super().__init__()
        self._preview = preview
        self._aspect_ratio = aspect_ratio
        self._scale = scale
        self._align_right = align_right
        self._preview.setParent(self)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)

    def resizeEvent(self, event):
        width = min(self.width(), round(self.height() * self._aspect_ratio))
        height = min(self.height(), round(width / self._aspect_ratio))
        width = round(width * self._scale)
        height = round(height * self._scale)
        x = self.width() - width if self._align_right else (self.width() - width) // 2
        y = (self.height() - height) // 2
        self._preview.setGeometry(x, y, width, height)
        super().resizeEvent(event)


class FlotoWidget(QMainWindow):
    """Main overview window of the FLOTO application."""

    def __init__(
        self, current_data, patient_service, model_service, explainability_service
    ):
        super().__init__()
        self.model_service = model_service
        self.current_data = current_data
        self.patient_dialog = None
        self.patient_service = patient_service
        self.explainability_service = explainability_service

        central_widget = QWidget()
        central_widget.setObjectName("overviewPage")
        self.setCentralWidget(central_widget)
        main_layout = QGridLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        central_widget.setLayout(main_layout)

        # Build the patient and prosthesis selection panel.
        self.left_bar = LeftBar(
            on_select_patient=self.button1_clicked,
            on_btn2=self.button2_clicked,
            on_btn3=self.button3_clicked,
            on_btn4=self.button4_clicked,
            on_btn5=self.button5_clicked,
            on_btn6=self.button6_clicked,
            on_btn2_size=self._on_size_selected,
            on_btn3_size=self._on_size_selected,
            on_btn4_size=self._on_size_selected,
            on_btn5_size=self._on_size_selected,
            on_btn6_size=self._on_size_selected,
            current_data=self.current_data,
        )
        left_widget = QWidget()
        left_widget.setObjectName("prosthesisSidebar")
        left_widget.setAttribute(Qt.WA_StyledBackground, True)
        left_widget.setLayout(self.left_bar)
        left_widget.setMinimumWidth(274)
        left_widget.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

        left_scroll = QScrollArea()
        left_scroll.setObjectName("prosthesisSidebarScroll")
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left_widget)
        left_scroll.setFixedWidth(284)
        left_scroll.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)

        # Create the patient data preview widgets.
        config = self.model_service.model_loader.config
        self.ct_preview = CTPreview()
        self.ecg_preview = ECGPreview(config["ecg_leads"])
        self.modalities_box = ModalitiesBox(self.current_data)
        self.prosthesis_box = ProsthesisBox(self.current_data)

        preview_layout = QGridLayout()
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setHorizontalSpacing(10)
        preview_layout.setVerticalSpacing(0)

        explanation_specs = (
            ("CT - Click to view explanation", self.ct_preview),
            ("ECG - Click to view explanation", self.ecg_preview),
            ("Demographics - Click to view explanation", self.modalities_box),
        )
        self.explanation_labels = []
        for row, (text, preview) in enumerate(explanation_specs):
            explanation_label = VerticalExplanationLabel(text)
            explanation_label.clicked.connect(preview.clicked.emit)
            preview_layout.addWidget(explanation_label, row, 0)
            self.explanation_labels.append(explanation_label)

        self._ct_preview_container = _AspectRatioPreview(
            self.ct_preview,
            1.0,
            scale=0.92,
            align_right=True,
        )
        self._ecg_preview_container = _AspectRatioPreview(
            self.ecg_preview, 3.5 / 2.2
        )
        preview_layout.addWidget(self._ct_preview_container, 0, 1)
        preview_layout.addWidget(self._ecg_preview_container, 1, 1)
        preview_layout.addWidget(self.modalities_box, 2, 1)
        preview_layout.addWidget(self.prosthesis_box, 3, 1)
        for row in range(4):
            preview_layout.setRowStretch(row, 1)
        preview_layout.setColumnStretch(0, 0)
        preview_layout.setColumnStretch(1, 1)

        preview_widget = QWidget()
        preview_widget.setLayout(preview_layout)
        preview_widget.setMinimumWidth(_VisualizationWidget.PREVIEW_NATIVE_WIDTH)

        # Create the prediction and model selection area.
        self.graph_widget = MultimodalGraphic()
        self.prediction_box = PredictionBox(
            current_data=self.current_data,
            graph_widget=self.graph_widget,
            model_service=self.model_service,
            explainability_service=explainability_service,
        )
        self.training_type_box = TypeBox(
            self._button1_clicked, self._button2_clicked, self._button3_clicked
        )
        if hasattr(self.current_data, "type_changed"):
            self.current_data.type_changed.connect(self.set_training_selection)
        self.set_training_selection(self.current_data.get_type())

        self._right_panel_layout = QBoxLayout(QBoxLayout.TopToBottom)
        self._right_panel_layout.setContentsMargins(0, 0, 0, 0)
        self._right_panel_layout.setSpacing(14)
        self._right_panel_layout.addWidget(self.prediction_box, 2)
        self._right_panel_layout.addWidget(self.training_type_box, 1)
        right_panel = QWidget()
        right_panel.setObjectName("rightPanel")
        right_panel.setLayout(self._right_panel_layout)
        right_panel.setFixedWidth(316)

        visualization_widget = _VisualizationWidget(preview_widget, self.graph_widget)

        self._content_layout = QBoxLayout(QBoxLayout.LeftToRight)
        self._content_layout.setContentsMargins(14, 14, 14, 14)
        self._content_layout.setSpacing(16)
        self._content_layout.addWidget(visualization_widget, 1)
        self._content_layout.addWidget(right_panel)
        content_widget = QWidget()
        content_widget.setLayout(self._content_layout)
        self._right_panel = right_panel
        self._visualization_widget = visualization_widget
        self._horizontal_controls = False

        # Overlay loading messages on the content so showing them does not
        # change the layout and move the visualization or prediction panel.
        self.loading_label = QLabel("")
        self.loading_label.setProperty("role", "statusBanner")
        self.loading_label.setAlignment(Qt.AlignCenter)
        self.loading_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.loading_label.setVisible(False)
        root_layout = QGridLayout()
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(content_widget, 0, 0)
        root_layout.addWidget(
            self.loading_label, 0, 0, alignment=Qt.AlignTop | Qt.AlignHCenter
        )

        wrapper = QWidget()
        wrapper.setLayout(root_layout)
        main_layout.addWidget(left_scroll, 0, 0)
        main_layout.addWidget(wrapper, 0, 1)
        main_layout.setColumnStretch(0, 0)
        main_layout.setColumnStretch(1, 1)
        self.setMinimumSize(1080, 700)

        # Connect controller signals with the GUI.
        self.controller = FlotoController(
            patient_service=self.patient_service,
            current_data=self.current_data,
            parent=self,
        )
        self.controller.loading_requested.connect(self.show_loading)
        self.controller.hide_loading_requested.connect(self.hide_loading)
        self.controller.close_patient_dialog_requested.connect(
            self.close_patient_dialog
        )
        self.controller.preview_data_ready.connect(self.update_previews)
        self.controller.active_prosthesis_changed.connect(self.set_active_prosthesis)
        self.controller.prosthesis_update_requested.connect(self.update_prosthesis_box)
        self.controller.prediction_clear_requested.connect(self.clear_prediction)
        self.controller.left_bar_reload_requested.connect(self.clear_left_bar_and_load)
        self.controller.training_selection_clear_requested.connect(
            self.clear_training_selection
        )
        self.controller.explainability_viewer_setup_requested.connect(
            self.setup_explainability_viewer
        )
        self._set_horizontal_control_layout()

    def _set_horizontal_control_layout(self):
        """Keep controls below the visualization at every window size."""
        if self._horizontal_controls:
            return
        self._horizontal_controls = True
        self.prediction_box.set_compact_mode(True)
        self.training_type_box.set_compact_mode(True)
        self._visualization_widget.set_compact_mode(True)

        self._content_layout.setDirection(QBoxLayout.TopToBottom)
        self._right_panel_layout.setDirection(QBoxLayout.LeftToRight)
        self._right_panel_layout.setStretch(0, 6)
        self._right_panel_layout.setStretch(1, 7)
        self._right_panel.setMinimumWidth(0)
        self._right_panel.setMaximumWidth(16777215)
        self._right_panel.setFixedHeight(180)

    def show_loading(self, text):
        self.loading_label.setText(text)
        self.loading_label.setVisible(True)
        QApplication.processEvents()

    def hide_loading(self):
        self.loading_label.setVisible(False)
        self.loading_label.setText("")

    def load_patient(self, patient_id):
        self.controller.load_patient(patient_id)

    def on_patient_loaded(self, patient):
        self.controller.on_patient_loaded(patient)

    def close_patient_dialog(self):
        if self.patient_dialog is not None:
            self.patient_dialog.close()
            self.patient_dialog = None

    def update_previews(self, patient, ct_slice, ecg, ecg_freq):
        self.ct_preview.display_slice(ct_slice)
        self.ecg_preview.display_ecg(ecg, ecg_freq)
        self.modalities_box.load_patient(patient)

    def set_active_prosthesis(self, prosthesis_index):
        self.left_bar.set_active_prosthesis(prosthesis_index)

    def update_prosthesis_box(self):
        self.prosthesis_box.update_data()

    def clear_prediction(self):
        self.prediction_box.clear_pred()

    def clear_left_bar_and_load(self):
        self.left_bar.clear_and_load()

    def clear_training_selection(self):
        self.training_type_box.clear_selection()

    def set_training_selection(self, model_type):
        model_indices = {
            FMType.SINGLE_SITE_TRAINING_MUNICH: 0,
            FMType.SINGLE_SITE_TRAINING_GOTTINGEN: 1,
            FMType.MULTI_SITE_TRAINING: 2,
        }
        selected_index = model_indices.get(model_type)
        if selected_index is None:
            self.training_type_box.clear_selection()
            return
        self.training_type_box.set_selected_index(selected_index)

    def setup_explainability_viewer(self):
        # Connect each preview with its explanation view.
        self.explainability_viewer = ExplainabilityViewer(
            self.explainability_service, parent=self
        )

        try:
            self.ct_preview.clicked.disconnect()
            self.ecg_preview.clicked.disconnect()
            self.modalities_box.clicked.disconnect()
        except TypeError:
            pass

        self.ct_preview.clicked.connect(self.explainability_viewer.show_ct_explanation)
        self.ecg_preview.clicked.connect(
            self.explainability_viewer.show_ecg_explanation
        )
        self.modalities_box.clicked.connect(
            self.explainability_viewer.show_demo_explanation
        )

    def button1_clicked(self):
        if self.patient_dialog is not None:
            self.patient_dialog.raise_()
            self.patient_dialog.activateWindow()
            return
        patient_ids = self.patient_service.get_available_patient_ids()
        dialog = PatientDialog(patient_ids, self.load_patient, parent=self)
        self.patient_dialog = dialog
        dialog.finished.connect(lambda: setattr(self, "patient_dialog", None))
        dialog.show()

    def button2_clicked(self):
        self.controller.select_prosthesis(Prosthesis.EDWARDS_SAPIEN.value)

    def button3_clicked(self):
        self.controller.select_prosthesis(Prosthesis.MEDTRONIC_COREVALVE_EVOLUT.value)

    def button4_clicked(self):
        self.controller.select_prosthesis(Prosthesis.BOSTON_SCIENTIFIC_LOTUS.value)

    def button5_clicked(self):
        self.controller.select_prosthesis(Prosthesis.BOSTON_SCIENTIFIC_ACURATE.value)

    def button6_clicked(self):
        self.controller.select_prosthesis(Prosthesis.ABBOTT_PORTICO.value)

    def _button1_clicked(self):
        self.controller.select_type(FMType.SINGLE_SITE_TRAINING_MUNICH)

    def _button2_clicked(self):
        self.controller.select_type(FMType.SINGLE_SITE_TRAINING_GOTTINGEN)

    def _button3_clicked(self):
        self.controller.select_type(FMType.MULTI_SITE_TRAINING)

    def _on_size_selected(self, size):
        self.controller.select_size(size)
        self.prosthesis_box.update_data()
