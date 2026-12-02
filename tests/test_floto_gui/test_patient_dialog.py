from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QPushButton

from floto_gui.ui.patient_dialog import PatientDialog


def test_patient_dialog_displays_and_selects_anonymized_ids(qtbot):
    selected = []
    dialog = PatientDialog(["ANON-002", "ANON-010"], selected.append)
    qtbot.addWidget(dialog)

    buttons = dialog.findChildren(QPushButton)

    assert [button.text() for button in buttons] == ["ANON-002", "ANON-010"]
    qtbot.mouseClick(buttons[1], Qt.LeftButton)
    assert selected == ["ANON-010"]
