from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QBoxLayout

from floto_gui.domain.current_data import CurrentData
from floto_gui.domain.fm_type import FMType
from floto_gui.ui.floto_widget import FlotoWidget
from floto_gui.ui.left_bar import LeftBar
from floto_gui.ui.overview_components import (
    MultimodalGraphic,
    VerticalExplanationLabel,
)


class FakeModelLoader:
    config = {"ecg_leads": [f"lead-{index}" for index in range(12)]}

    def get_ds(self):
        return None


class FakeModelService:
    model_loader = FakeModelLoader()

    def get_active_model(self):
        return None


class FakePatientService:
    def get_available_patient_ids(self):
        return []


def test_multimodal_graphic_formats_and_resets_signed_contributions(qtbot):
    graphic = MultimodalGraphic()
    qtbot.addWidget(graphic)

    assert graphic._format_modality_contribution(0.421) == "Shapley: +0.42"
    assert graphic._format_modality_contribution(-0.184) == "Shapley: -0.18"
    assert graphic._format_logit("Baseline", -2.0) == "Baseline logit: -2.00"
    assert graphic._format_logit("Patient", -0.73) == "Patient logit: -0.73"

    graphic.set_modality_contributions(
        {
            "contributions": {"CT": 0.421, "ECG": -0.184},
            "baseline_logit": -2.0,
            "patient_logit": -0.73,
        }
    )
    assert graphic._modality_contributions == {"CT": 0.421, "ECG": -0.184}
    assert graphic._baseline_logit == -2.0
    assert graphic._patient_logit == -0.73
    assert not graphic._modality_contributions_loading

    graphic.set_modality_contributions_loading(True)
    assert graphic._modality_contributions is None
    assert graphic._baseline_logit is None
    assert graphic._patient_logit is None
    assert graphic._modality_contributions_loading

    graphic.clear_result()
    assert graphic._modality_contributions is None
    assert graphic._baseline_logit is None
    assert graphic._patient_logit is None
    assert not graphic._modality_contributions_loading


def _make_left_bar(current_data):
    return LeftBar(
        on_select_patient=lambda: None,
        on_btn2=lambda: None,
        on_btn3=lambda: None,
        on_btn4=lambda: None,
        on_btn5=lambda: None,
        on_btn6=lambda: None,
        current_data=current_data,
    )


def test_left_bar_keeps_names_readable_and_only_shows_active_sizes(qtbot, current_data):
    left_bar = _make_left_bar(current_data)

    assert left_bar.prosthesis_panel.objectName() == "prosthesisSelectionCard"
    assert "\n" in left_bar.btn3.text()
    assert all(
        container.isHidden() for container, _group in left_bar._prosthesis_map.values()
    )

    left_bar.set_active_prosthesis(3)

    assert not left_bar._size_container3.isHidden()
    assert all(
        container.isHidden()
        for index, (container, _group) in left_bar._prosthesis_map.items()
        if index != 3
    )


def test_overview_switches_to_bottom_controls_on_compact_window(qtbot, current_data):
    widget = FlotoWidget(
        current_data=current_data,
        patient_service=FakePatientService(),
        model_service=FakeModelService(),
        explainability_service=object(),
    )
    qtbot.addWidget(widget)
    widget.resize(1280, 800)
    widget.show()
    qtbot.waitExposed(widget)

    assert widget._horizontal_controls
    assert widget._content_layout.direction() == QBoxLayout.TopToBottom
    assert widget._right_panel_layout.direction() == QBoxLayout.LeftToRight
    assert widget.prediction_box._layout.direction() == QBoxLayout.LeftToRight
    assert (
        widget.training_type_box._options_layout.direction() == QBoxLayout.LeftToRight
    )

    preview_geometry = widget._visualization_widget._preview_widget.geometry()
    graph_geometry = widget.graph_widget.geometry()
    assert preview_geometry.y() == graph_geometry.y()
    assert preview_geometry.height() == graph_geometry.height()

    visualization_geometry = widget._visualization_widget.geometry()
    widget.prediction_box._on_loading(True)
    qtbot.wait(1)
    assert widget._visualization_widget.geometry() == visualization_geometry


def test_overview_keeps_bottom_controls_on_large_window(qtbot):
    current_data = CurrentData(type=FMType.MULTI_SITE_TRAINING)
    widget = FlotoWidget(
        current_data=current_data,
        patient_service=FakePatientService(),
        model_service=FakeModelService(),
        explainability_service=object(),
    )
    qtbot.addWidget(widget)
    widget.resize(1700, 900)
    widget.show()
    qtbot.waitExposed(widget)

    assert widget._horizontal_controls
    assert widget._content_layout.direction() == QBoxLayout.TopToBottom
    assert widget._right_panel_layout.direction() == QBoxLayout.LeftToRight
    assert widget._right_panel.maximumHeight() == 180
    assert widget._right_panel.minimumHeight() == 180
    assert widget.training_type_box.heading.text() == "Training Strategy"
    assert widget.training_type_box.btn_s[2].isChecked()

    current_data.set_type(FMType.SINGLE_SITE_TRAINING_MUNICH)

    assert widget.training_type_box.btn_s[0].isChecked()
    assert not widget.training_type_box.btn_s[2].isChecked()


def test_modality_prompts_are_vertical_and_separate_from_previews(qtbot, current_data):
    widget = FlotoWidget(
        current_data=current_data,
        patient_service=FakePatientService(),
        model_service=FakeModelService(),
        explainability_service=object(),
    )
    qtbot.addWidget(widget)
    widget.resize(1700, 900)
    widget.show()
    qtbot.waitExposed(widget)

    labels = widget.explanation_labels
    assert [label.text() for label in labels] == [
        "CT - Click to view explanation",
        "ECG - Click to view explanation",
        "Demographics - Click to view explanation",
    ]
    assert all(isinstance(label, VerticalExplanationLabel) for label in labels)
    assert all(label.width() < label.height() for label in labels)
    assert all(label._display_text.count("\n") == 2 for label in labels)

    for label, preview in zip(
        labels,
        (widget.ct_preview, widget.ecg_preview, widget.modalities_box),
        strict=True,
    ):
        label_right = label.mapTo(widget, label.rect().topRight()).x()
        preview_left = preview.mapTo(widget, preview.rect().topLeft()).x()
        assert preview_left - label_right >= 10

    assert abs(widget.ct_preview.width() / widget.ct_preview.height() - 1.0) < 0.02
    assert (
        abs(widget.ecg_preview.width() / widget.ecg_preview.height() - 3.5 / 2.2) < 0.02
    )

    height_line = "Height: 160.0 - 166.0 cm"
    height_line_width = widget.modalities_box.label.fontMetrics().horizontalAdvance(
        height_line
    )
    assert widget.modalities_box.width() >= height_line_width
    assert widget.modalities_box.label.alignment() & Qt.AlignRight
    assert widget.prosthesis_box.label.alignment() & Qt.AlignRight

    visualization = widget._visualization_widget
    ct_right = widget.ct_preview.mapTo(
        visualization, widget.ct_preview.rect().topRight()
    ).x()
    demographics_right = widget.modalities_box.mapTo(
        visualization, widget.modalities_box.rect().topRight()
    ).x()
    prosthesis_right = widget.prosthesis_box.mapTo(
        visualization, widget.prosthesis_box.rect().topRight()
    ).x()
    assert ct_right == demographics_right == prosthesis_right

    graph_geometry = widget.graph_widget.geometry()
    previews = (
        widget.ct_preview,
        widget.ecg_preview,
        widget.modalities_box,
        widget.prosthesis_box,
    )
    for row, preview in enumerate(previews):
        preview_center = preview.mapTo(
            widget._visualization_widget, preview.rect().center()
        )
        expected_y = graph_geometry.y() + graph_geometry.height() * (2 * row + 1) / 8
        assert abs(preview_center.y() - expected_y) <= 3
