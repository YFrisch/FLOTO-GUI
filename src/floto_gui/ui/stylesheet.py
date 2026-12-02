from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import QApplication


def _build_stylesheet(font_size: int, small_font_size: int) -> str:
    return f"""
        /* ── FLOTO design tokens ──
           Ink: #2d3748 | Accent: #c53f5c | Canvas: #f7faff */
        * {{
            font-size: {font_size}pt;
        }}

        QMainWindow,
        QWidget#overviewPage {{
            background-color: #f7faff;
            color: #2d3748;
        }}

        QWidget#prosthesisSidebar {{
            background-color: #f7faff;
        }}

        QScrollArea#prosthesisSidebarScroll,
        QScrollArea#prosthesisSidebarScroll > QWidget > QWidget {{
            background-color: #f7faff;
            border: none;
        }}

        QWidget#rightPanel {{
            background: transparent;
        }}

        QWidget#predictionCard,
        QWidget#trainingCard,
        QWidget#prosthesisSelectionCard,
        QWidget#visualizationCard {{
            background-color: #ffffff;
            border: 1px solid #e7edf5;
            border-radius: 12px;
        }}

        QLabel[role="sectionTitle"] {{
            color: #2d3748;
            font-size: {font_size + 1}pt;
            font-weight: 600;
        }}

        QLabel[role="secondaryText"] {{
            color: #718096;
            font-size: {small_font_size}pt;
        }}

        QLabel[role="resultPanel"] {{
            background-color: #f7faff;
            border: 1px solid #e7edf5;
            border-radius: 10px;
            color: #2d3748;
            padding: 16px;
        }}

        QLabel[role="statusBanner"] {{
            background-color: #ffffff;
            border: 1px solid #e7edf5;
            border-radius: 8px;
            color: #2d3748;
            font-weight: 600;
            padding: 8px 16px;
        }}

        /* ── Menu bar ── */
        QMenuBar {{
            background-color: #ffffff;
            color: #2d3748;
            border-bottom: 1px solid #e7edf5;
        }}
        QMenuBar::item {{
            padding: 6px 12px;
            border-radius: 6px;
        }}
        QMenuBar::item:selected {{
            background: #f7faff;
            color: #2d3748;
        }}

        /* ── Menus ── */
        QMenu {{
            background-color: #ffffff;
            color: #2d3748;
            border: 1px solid #e7edf5;
            border-radius: 8px;
            padding: 6px;
        }}
        QMenu::item {{
            padding: 7px 24px;
            border-radius: 6px;
        }}
        QMenu::item:selected {{
            background-color: #f7faff;
            color: #2d3748;
        }}

        /* ── Tabs ── */
        QTabWidget {{
            background-color: #f7faff;
        }}
        QTabBar {{
            background-color: #ffffff;
            border-bottom: 1px solid #e7edf5;
        }}
        QTabBar::tab {{
            background: #ffffff;
            color: #718096;
            min-width: 150px;
            padding: 11px 24px 9px 24px;
            border-radius: 0px;
            font-weight: 400;
            border: none;
            border-bottom: 2px solid transparent;
        }}
        QTabBar::tab:selected {{
            background: #ffffff;
            color: #c53f5c;
            font-weight: 600;
            border-bottom: 2px solid #c53f5c;
        }}
        QTabBar::tab:hover:!selected {{
            background: #f7faff;
            color: #2d3748;
            border-bottom: 2px solid #e9aabc;
        }}
        QTabWidget::pane {{
            background: #ffffff;
            border: none;
        }}

        /* ── Inputs ── */
        QLineEdit,
        QTextEdit,
        QPlainTextEdit,
        QSpinBox,
        QDoubleSpinBox,
        QComboBox {{
            background-color: #f7faff;
            color: #2d3748;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 7px 10px;
            selection-background-color: #c53f5c;
            selection-color: #ffffff;
        }}
        QLineEdit:focus,
        QTextEdit:focus,
        QPlainTextEdit:focus,
        QSpinBox:focus,
        QDoubleSpinBox:focus,
        QComboBox:focus {{
            border: 1px solid #c53f5c;
            outline: none;
        }}

        /* ── Labels and groups ── */
        QLabel {{
            background-color: transparent;
            color: #2d3748;
        }}
        QGroupBox {{
            background-color: #ffffff;
            color: #2d3748;
            border: 1px solid #e7edf5;
            border-radius: 12px;
            margin-top: 14px;
            padding-top: 12px;
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            subcontrol-position: top left;
            left: 12px;
            padding: 0 6px;
            color: #2d3748;
            font-weight: 600;
        }}

        /* ── Buttons ── */
        QPushButton {{
            min-height: 20px;
            padding: 8px 20px;
            background: #c53f5c;
            color: #ffffff;
            border: none;
            border-radius: 8px;
            font-weight: 600;
        }}
        QPushButton:hover {{
            background: #a8324c;
        }}
        QPushButton:pressed {{
            background: #8f2740;
        }}
        QPushButton:disabled {{
            background: #edf2f7;
            color: #a0aec0;
        }}

        QPushButton:focus {{
            border: 2px solid #e9aabc;
            padding: 6px 18px;
        }}

        QPushButton[sizeOption="true"] {{
            min-height: 18px;
            padding: 3px 7px;
            background: #f7faff;
            color: #526381;
            border: 1px solid transparent;
            border-radius: 6px;
            font-size: {small_font_size}pt;
            font-weight: 400;
        }}
        QPushButton[sizeOption="true"]:hover:!disabled {{
            background: #ffffff;
            border: 1px solid #e9aabc;
            color: #2d3748;
        }}
        QPushButton[sizeOption="true"]:checked {{
            background: #c53f5c;
            border: 1px solid #c53f5c;
            color: #ffffff;
        }}
        QPushButton[sizeOption="true"]:disabled {{
            background: #f7faff;
            color: #a0aec0;
        }}

        /* ── Tool buttons and selectable cards ── */
        QToolButton {{
            padding: 5px 8px;
            font-size: {small_font_size}pt;
            background: #f7faff;
            color: #2d3748;
            border: 1px solid transparent;
            border-radius: 8px;
            font-weight: 400;
        }}
        QToolButton:hover {{
            background: #ffffff;
            border: 1px solid #e9aabc;
        }}
        QToolButton:checked {{
            background: #fcedf1;
            color: #2d3748;
            border: 2px solid #c53f5c;
            font-weight: 600;
        }}

        QToolButton[role="selectionCard"] {{
            background: #f7faff;
            border: 1px solid #edf2f7;
            border-radius: 10px;
            padding: 8px;
            font-size: {font_size}pt;
        }}
        QToolButton[role="selectionCard"]:hover {{
            background: #ffffff;
            border: 1px solid #e9aabc;
        }}
        QToolButton[role="selectionCard"]:checked {{
            background: #fcedf1;
            color: #2d3748;
            border: 2px solid #c53f5c;
            padding: 7px;
        }}

        /* ── Tables ── */
        QTableWidget {{
            background-color: #ffffff;
            color: #2d3748;
            border: none;
            gridline-color: #f7faff;
        }}
        QTableWidget::item {{
            border: none;
            padding: 4px 8px;
        }}
        QTableWidget::item:selected {{
            background-color: #f7faff;
            color: #2d3748;
        }}
        QHeaderView::section {{
            background-color: #ffffff;
            color: #2d3748;
            border: none;
            border-bottom: 2px solid #f7faff;
            padding: 6px 8px;
            font-weight: 600;
        }}

        /* ── Scroll bars ── */
        QScrollBar:vertical, QScrollBar:horizontal {{
            background: transparent;
            border: none;
            border-radius: 4px;
        }}
        QScrollBar:vertical {{ width: 8px; margin: 2px; }}
        QScrollBar:horizontal {{ height: 8px; margin: 2px; }}
        QScrollBar::handle:vertical,
        QScrollBar::handle:horizontal {{
            background: #aab7c8;
            border-radius: 4px;
            min-height: 24px;
            min-width: 24px;
        }}
        QScrollBar::handle:vertical:hover,
        QScrollBar::handle:horizontal:hover {{
            background: #c53f5c;
        }}
        QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
        QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

        QToolTip {{
            background-color: #2d3748;
            color: #ffffff;
            border: none;
            border-radius: 6px;
            padding: 6px 8px;
        }}
    """


def FLOTO_style(app: QApplication) -> None:
    """Setzt Fusion-Style und Palette.
    Das Stylesheet selbst wird vom Fenster über get_stylesheet() gesetzt,
    damit beim Resize immer die aktuelle Fensterbreite genutzt wird.
    """
    app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#f7faff"))
    palette.setColor(QPalette.WindowText, QColor("#2d3748"))
    palette.setColor(QPalette.Base, QColor("#ffffff"))
    palette.setColor(QPalette.Text, QColor("#2d3748"))
    palette.setColor(QPalette.Button, QColor("#ffffff"))
    palette.setColor(QPalette.ButtonText, QColor("#2d3748"))
    palette.setColor(QPalette.Highlight, QColor("#c53f5c"))
    palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.Disabled, QPalette.WindowText, QColor("#a0aec0"))
    palette.setColor(QPalette.Disabled, QPalette.Text, QColor("#a0aec0"))
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#a0aec0"))
    app.setPalette(palette)


def get_stylesheet(width: int) -> str:
    """Gibt das Stylesheet als String zurück (z. B. für einzelne Widgets)."""
    # Keep text stable while still adapting slightly to very large displays.
    font_size = max(9, min(11, round(width / 180)))
    small_font_size = max(8, font_size - 2)
    return _build_stylesheet(font_size, small_font_size)
