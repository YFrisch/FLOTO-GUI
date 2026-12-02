from PyQt5.QtWidgets import QDialog, QLabel, QPushButton, QVBoxLayout


class PatientDialog(QDialog):
    def __init__(self, patient_ids, on_select, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Select Patient")
        layout = QVBoxLayout()
        layout.addWidget(QLabel("Select Patient:"))
        for patient_id in patient_ids:
            btn = QPushButton(patient_id)
            btn.clicked.connect(lambda checked, value=patient_id: on_select(value))
            layout.addWidget(btn)

        self.setLayout(layout)
