from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QLabel, QVBoxLayout, QWidget

from floto_gui.resource_paths import resource_path


class InfoWidget(QWidget):
    def __init__(self):
        super().__init__()

        self.image_path = resource_path("images/information.png")
        self.title = "Information"
        self.setWindowTitle(self.title)

        label = QLabel(self)
        pixmap = QPixmap(self.image_path)

        label.setPixmap(pixmap)
        label.setScaledContents(True)
        layout = QVBoxLayout()
        layout.addWidget(label)
        self.setLayout(layout)
