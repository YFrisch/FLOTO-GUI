import logging

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from floto_gui.resource_paths import resource_path

LOGGER = logging.getLogger(__name__)


class LeftBar(QVBoxLayout):
    def __init__(
        self,
        on_select_patient,
        on_btn2,
        on_btn3,
        on_btn4,
        on_btn5,
        on_btn6,
        on_btn2_size=None,
        on_btn3_size=None,
        on_btn4_size=None,
        on_btn5_size=None,
        on_btn6_size=None,
        current_data=None,
    ):
        super().__init__()
        self.setContentsMargins(12, 14, 12, 14)
        self.setSpacing(12)
        self.setAlignment(Qt.AlignTop)
        icon_size = 68

        self.prosthesis_buttons = []
        self.current_data = current_data

        self.btn2 = QToolButton()
        self.btn3 = QToolButton()
        self.btn4 = QToolButton()
        self.btn5 = QToolButton()
        self.btn6 = QToolButton()

        self.edwards_sizes = [20, 23, 26, 29]
        self.evolut_sizes = [23, 26, 29, 34]
        self.lotus_sizes = [23, 25, 27]
        self.acurate_sizes = [23, 25, 27]
        self.portico_sizes = [25, 29]

        btn1 = QPushButton("Select Patient")
        btn1.setMinimumHeight(40)
        self.btn2.setText("Edwards SAPIEN 3")
        self.btn3.setText("Medtronic CoreValve\nEvolut R")
        self.btn4.setText("Boston Scientific\nLotus")
        self.btn5.setText("Boston Scientific\nAcurate")
        self.btn6.setText("Abbott Portico")

        self.btn2.setIcon(
            QIcon(QPixmap(resource_path("images/prostheses/edwards_sapien.webp")))
        )
        self.btn3.setIcon(
            QIcon(
                QPixmap(
                    resource_path("images/prostheses/medtronic_core_valve_evolut.png")
                )
            )
        )
        self.btn4.setIcon(
            QIcon(
                QPixmap(resource_path("images/prostheses/boston_scientific_lotus.png"))
            )
        )
        self.btn5.setIcon(
            QIcon(
                QPixmap(
                    resource_path("images/prostheses/boston_scientific_acurate.png")
                )
            )
        )
        self.btn6.setIcon(
            QIcon(QPixmap(resource_path("images/prostheses/abbott_portico.png")))
        )

        btn1.clicked.connect(on_select_patient)
        self.btn2.clicked.connect(lambda: self.select(self.btn2, on_btn2))
        self.btn3.clicked.connect(lambda: self.select(self.btn3, on_btn3))
        self.btn4.clicked.connect(lambda: self.select(self.btn4, on_btn4))
        self.btn5.clicked.connect(lambda: self.select(self.btn5, on_btn5))
        self.btn6.clicked.connect(lambda: self.select(self.btn6, on_btn6))

        for btn in [self.btn2, self.btn3, self.btn4, self.btn5, self.btn6]:
            btn.setProperty("role", "selectionCard")
            btn.setIconSize(QSize(icon_size, icon_size))
            btn.setMinimumHeight(108)
            btn.setCheckable(True)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            self.prosthesis_buttons.append(btn)

        self._size_container2, self._size_group2 = self._make_size_buttons(
            self.edwards_sizes, on_btn2_size
        )
        self._size_container3, self._size_group3 = self._make_size_buttons(
            self.evolut_sizes, on_btn3_size
        )
        self._size_container4, self._size_group4 = self._make_size_buttons(
            self.lotus_sizes, on_btn4_size
        )
        self._size_container5, self._size_group5 = self._make_size_buttons(
            self.acurate_sizes, on_btn5_size
        )
        self._size_container6, self._size_group6 = self._make_size_buttons(
            self.portico_sizes, on_btn6_size
        )

        self._prosthesis_map = {
            2: (self._size_container2, self._size_group2),
            3: (self._size_container3, self._size_group3),
            4: (self._size_container4, self._size_group4),
            5: (self._size_container5, self._size_group5),
            6: (self._size_container6, self._size_group6),
        }

        label = QLabel("Select Prosthesis")
        label.setProperty("role", "sectionTitle")
        label.setAlignment(Qt.AlignHCenter)

        prosthesis_panel = QWidget()
        prosthesis_panel.setObjectName("prosthesisSelectionCard")
        prosthesis_panel.setAttribute(Qt.WA_StyledBackground, True)
        prosthesis_layout = QVBoxLayout(prosthesis_panel)
        prosthesis_layout.setContentsMargins(10, 12, 10, 12)
        prosthesis_layout.setSpacing(6)
        prosthesis_layout.setAlignment(Qt.AlignTop)
        prosthesis_layout.addWidget(label)
        prosthesis_layout.addSpacing(4)
        prosthesis_layout.addWidget(self.btn2)
        prosthesis_layout.addWidget(self._size_container2)
        prosthesis_layout.addWidget(self.btn3)
        prosthesis_layout.addWidget(self._size_container3)
        prosthesis_layout.addWidget(self.btn4)
        prosthesis_layout.addWidget(self._size_container4)
        prosthesis_layout.addWidget(self.btn5)
        prosthesis_layout.addWidget(self._size_container5)
        prosthesis_layout.addWidget(self.btn6)
        prosthesis_layout.addWidget(self._size_container6)

        self.addWidget(btn1)
        self.addWidget(prosthesis_panel)
        self.prosthesis_panel = prosthesis_panel

        self._disable_all_size_containers()

    def _make_size_buttons(self, sizes, on_size_select):
        container = QWidget()
        container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout = QHBoxLayout(container)
        layout.setContentsMargins(4, 2, 4, 6)
        layout.setSpacing(4)

        group = QButtonGroup(container)
        group.setExclusive(True)

        for size in sizes:
            label = f"{size} mm" if isinstance(size, int) else str(size)
            btn = QPushButton(label)
            btn.setProperty("sizeOption", True)
            btn.setCheckable(True)
            btn.setFixedHeight(26)

            btn.clicked.connect(
                lambda checked, s=size, b=btn, g=group, cb=on_size_select: (
                    self._on_size_clicked(s, b, g, cb)
                )
            )
            group.addButton(btn)
            layout.addWidget(btn)

        return container, group

    def _on_size_clicked(self, size, clicked_btn, group, callback):
        if not clicked_btn.isChecked():
            group.setExclusive(False)
            clicked_btn.setChecked(False)
            group.setExclusive(True)
            if callback:
                callback(None)
        else:
            if callback:
                callback(size)

    def _disable_all_size_containers(self):
        for idx in self._prosthesis_map:
            container, group = self._prosthesis_map[idx]
            container.setEnabled(False)
            container.setVisible(False)
            group.setExclusive(False)
            for btn in group.buttons():
                btn.setChecked(False)
            group.setExclusive(True)

    def set_active_prosthesis(self, prosthesis_index: int):
        for idx, (container, group) in self._prosthesis_map.items():
            if idx == prosthesis_index:
                container.setEnabled(True)
                container.setVisible(True)
            else:
                container.setEnabled(False)
                container.setVisible(False)
                group.setExclusive(False)
                for btn in group.buttons():
                    btn.setChecked(False)
                group.setExclusive(True)

    def select(self, clicked_btn, callback):
        for btn in self.prosthesis_buttons:
            btn.setChecked(False)
        clicked_btn.setChecked(True)
        callback()

    def clear_and_load(self):
        for btn in self.prosthesis_buttons:
            btn.setChecked(False)

        self._disable_all_size_containers()
        prosthesis = self.current_data.get_prosthesis()
        size = self.current_data.get_size()

        match prosthesis:
            case "Edwards Sapien 3":
                self.btn2.click()
                group = self._size_group2
            case "Medtronic Corevalue Evolut R" | "Evolut R":
                self.btn3.click()
                group = self._size_group3
            case "Boston Scientific Lotus":
                self.btn4.click()
                group = self._size_group4
            case "Bosten Scientific Acurate" | "Boston Scientific Acurate":
                self.btn5.click()
                group = self._size_group5
            case "Abbott Portico":
                self.btn6.click()
                group = self._size_group6
            case _:
                LOGGER.warning("No matching prosthesis found: %s", prosthesis)
                return

        if size is None:
            return

        for btn in group.buttons():
            if btn.text() == f"{int(size)} mm":
                btn.click()
                break
