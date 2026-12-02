import multiprocessing
import sys

from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QIcon, QKeySequence
from PyQt5.QtWidgets import QApplication, QMainWindow, QShortcut, QTabWidget

from floto_gui.config import load_config
from floto_gui.console_progress import ConsoleSpinner, ProgressCallback
from floto_gui.device import select_application_device
from floto_gui.domain.current_data import CurrentData
from floto_gui.domain.fm_type import FMType
from floto_gui.resource_paths import resource_path
from floto_gui.services.explainability_service import ExplainabilityService
from floto_gui.services.model_service import ModelService
from floto_gui.services.patient_service import PatientService
from floto_gui.ui.ct_widget import CTWidget
from floto_gui.ui.ecg_widget import ECGWidget
from floto_gui.ui.federated_learning_widget import FederatedLearningWidget
from floto_gui.ui.floto_widget import FlotoWidget
from floto_gui.ui.info_widget import InfoWidget
from floto_gui.ui.stylesheet import FLOTO_style, get_stylesheet

APP_TITLE = "FLOTO GUI"


def application_icon() -> QIcon:
    """Return the red-heart icon shared by application windows."""
    # A raster source is used because some window managers cannot create the
    # small native title-bar icon from an SVG-backed QIcon.
    return QIcon(resource_path("images/red_heart.png"))


class FullscreenController:
    """Manage cross-platform fullscreen shortcuts for a main window."""

    def __init__(self, window: QMainWindow):
        self.window = window
        self._was_maximized = False

        self.toggle_shortcut = QShortcut(QKeySequence("F11"), window)
        self.toggle_shortcut.activated.connect(self.toggle)

        self.exit_shortcut = QShortcut(QKeySequence("Escape"), window)
        self.exit_shortcut.activated.connect(self.exit)
        self.exit_shortcut.setEnabled(False)

    def toggle(self):
        """Enter fullscreen, or restore the preceding window state."""
        if self.window.isFullScreen():
            self.exit()
            return

        self._was_maximized = self.window.isMaximized()
        self.window.showFullScreen()
        self.exit_shortcut.setEnabled(True)

    def exit(self):
        """Leave fullscreen without changing an already normal window."""
        if not self.window.isFullScreen():
            return

        if self._was_maximized:
            self.window.showMaximized()
        else:
            self.window.showNormal()
        self.exit_shortcut.setEnabled(False)


class MainWindow(QMainWindow):
    def __init__(
        self,
        progress: ProgressCallback | None = None,
        *,
        config=None,
        device=None,
    ):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self._window_icon = application_icon()
        self.setWindowIcon(self._window_icon)
        self.fullscreen_controller = FullscreenController(self)
        self._report_progress = progress or (lambda _message: None)
        self._report_progress("Initializing application services")
        self._resize_timer = QTimer()
        self._resize_timer.setSingleShot(True)
        self._resize_timer.timeout.connect(self._apply_font_size)
        self.current_data = CurrentData()
        self.current_data.set_type(FMType.MULTI_SITE_TRAINING)
        self.model_service = ModelService(
            self.current_data, config=config, device=device
        )
        self.model_service.load_models(progress=self._report_progress)

        self._report_progress("Initializing patient and explainability services")
        loader = self.model_service.model_loader
        if loader is None:
            raise RuntimeError("Model resources were not initialized.")
        self.patient_service = PatientService(
            self.current_data,
            dataset_path=loader.dataset_path,
            demographics=loader.demographics,
        )
        self.explainability_service = ExplainabilityService(
            self.current_data, self.model_service
        )

        app_config = config if config is not None else loader.config
        visualization_config = app_config.get("visualization", {})
        if not isinstance(visualization_config, dict):
            visualization_config = {}
        ct_visualization_config = visualization_config.get("ct", {})
        if not isinstance(ct_visualization_config, dict):
            ct_visualization_config = {}
        max_3d_dimension = int(ct_visualization_config.get("max_3d_dimension", 192))

        self._report_progress("Building ECG and CT views")
        self.ecg_widget = ECGWidget(
            current_data=self.current_data,
            model_service=self.model_service,
            explainability_service=self.explainability_service,
        )
        self.ct_widget = CTWidget(
            current_data=self.current_data,
            explainability_service=self.explainability_service,
            parent=self,
            max_3d_dimension=max_3d_dimension,
        )
        self.overview_widget = FlotoWidget(
            patient_service=self.patient_service,
            current_data=self.current_data,
            model_service=self.model_service,
            explainability_service=self.explainability_service,
        )

        self._report_progress("Connecting application components")
        # One patient signal updates every interested application component.
        self.patient_service.patient_loaded.connect(
            self.overview_widget.on_patient_loaded
        )
        self.patient_service.patient_loaded.connect(self.ecg_widget.on_patient_loaded)
        self.patient_service.patient_loaded.connect(self.ct_widget.on_patient_loaded)
        self.patient_service.patient_loaded.connect(
            self.explainability_service.on_patient_loaded
        )

        self.tabs = QTabWidget()
        self.tabs.addTab(self.overview_widget, "FLOTO")
        self.tabs.addTab(self.ecg_widget, "ECG")
        self.tabs.addTab(self.ct_widget, "CT")
        self.tabs.addTab(FederatedLearningWidget(), "Federated Learning")
        self.tabs.addTab(InfoWidget(), "Information")

        self._report_progress("Displaying the main window")
        self.setCentralWidget(self.tabs)
        self.show()
        # Reapply the icon to the native window after its platform handle has
        # been created. This specifically controls the title-bar icon rather
        # than only the taskbar/application icon.
        window_handle = self.windowHandle()
        if window_handle is not None:
            window_handle.setIcon(self._window_icon)
        self._apply_font_size()

    def resizeEvent(self, event):
        self._resize_timer.start(150)
        super().resizeEvent(event)

    def _apply_font_size(self):
        self.setStyleSheet(get_stylesheet(self.width()))


def main() -> int:
    """Start the FLOTO desktop application."""
    multiprocessing.freeze_support()
    config = load_config()
    device = select_application_device(config)
    print(f"FLOTO compute device: {device}", file=sys.stderr, flush=True)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)
    app.setApplicationDisplayName(APP_TITLE)
    app.setWindowIcon(application_icon())
    with ConsoleSpinner("Starting FLOTO GUI") as startup:
        startup.update("Applying application style")
        FLOTO_style(app)
        _window = MainWindow(progress=startup.update, config=config, device=device)
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
