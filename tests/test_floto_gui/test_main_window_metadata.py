from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QMainWindow

from floto_gui.main import APP_TITLE, FullscreenController, application_icon


def test_application_title_and_icon_metadata(qapp):
    assert APP_TITLE == "FLOTO GUI"
    icon = application_icon()
    assert not icon.isNull()
    assert not icon.pixmap(16, 16).isNull()


def test_f11_toggles_fullscreen_and_escape_restores_window(qtbot):
    window = QMainWindow()
    qtbot.addWidget(window)
    controller = FullscreenController(window)
    window.show()
    qtbot.waitExposed(window)

    assert controller.toggle_shortcut.key() == QKeySequence("F11")
    assert controller.exit_shortcut.key() == QKeySequence("Escape")

    controller.toggle_shortcut.activated.emit()
    assert window.isFullScreen()
    assert controller.exit_shortcut.isEnabled()

    controller.exit_shortcut.activated.emit()
    assert not window.isFullScreen()
    assert not controller.exit_shortcut.isEnabled()


def test_fullscreen_restores_maximized_state(qtbot):
    window = QMainWindow()
    qtbot.addWidget(window)
    controller = FullscreenController(window)
    window.showMaximized()
    qtbot.waitExposed(window)

    controller.toggle()
    assert window.isFullScreen()

    controller.toggle()
    assert window.isMaximized()
