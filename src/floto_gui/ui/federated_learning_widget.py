from pathlib import Path

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QImage, QMovie
from PyQt5.QtWidgets import QLabel, QVBoxLayout, QWidget

from floto_gui.resource_paths import resource_path


class FederatedLearningWidget(QWidget):
    def __init__(self):

        super().__init__()

        file_path = Path(resource_path("images/federated_learning.gif")).resolve()

        self._layout = QVBoxLayout(self)

        self.video_widget = QLabel()
        self.video_widget.setStyleSheet("background-color: white;")
        self.video_widget.setAlignment(Qt.AlignCenter)  # Centers the GIF

        self.movie = None
        self.original_gif_size = None

        self._layout.addWidget(self.video_widget)

        if file_path.exists():
            self.movie = QMovie(str(file_path))
            self.original_gif_size = QImage(str(file_path)).size()
            self.video_widget.setMovie(self.movie)
            self.movie.start()
        else:
            self.video_widget.setText(f"Resource not found: {file_path}")

    def resizeEvent(self, event):
        """Resize the GIF to 90% of the available widget size."""
        super().resizeEvent(event)

        if (
            self.movie
            and self.original_gif_size
            and not self.original_gif_size.isNull()
        ):
            target_width = int(self.width() * 0.9)
            target_height = int(self.height() * 0.9)

            new_size = QSize(
                self.original_gif_size.width(), self.original_gif_size.height()
            )

            new_size.scale(target_width, target_height, Qt.KeepAspectRatio)

            self.movie.setScaledSize(new_size)
