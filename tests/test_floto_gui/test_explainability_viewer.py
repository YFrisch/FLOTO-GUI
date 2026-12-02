import matplotlib.pyplot as plt
import numpy as np
import pytest

from floto_gui.ui.explainability_viewer import ExplainabilityViewer


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("sex", 1.0, "Sex: 1"),
        ("admission_lvef", 3.0, "LVEF: 3"),
        (
            "admission_preoperative_renal_replacement_therapy",
            2.0,
            "Preoperative renal replacement therapy: 2",
        ),
        ("admission_pci", float("nan"), "PCI: missing"),
    ],
)
def test_demographic_label_is_readable_and_includes_value(name, value, expected):
    assert ExplainabilityViewer._demographic_label(name, value) == expected


def test_demographic_bar_color_represents_attribution_direction():
    assert (
        ExplainabilityViewer._demographic_bar_color(0.2)
        == ExplainabilityViewer.POSITIVE_ATTRIBUTION_COLOR
    )
    assert (
        ExplainabilityViewer._demographic_bar_color(-0.2)
        == ExplainabilityViewer.NEGATIVE_ATTRIBUTION_COLOR
    )
    assert (
        ExplainabilityViewer._demographic_bar_color(0.0)
        == ExplainabilityViewer.ZERO_ATTRIBUTION_COLOR
    )


def test_significant_demographic_indices_exclude_zero_and_negligible_values():
    attributions = np.array([0.0, 0.001, 0.1, -0.2, np.nan])

    indices = ExplainabilityViewer._significant_demographic_indices(attributions)

    assert indices.tolist() == [2, 3]


def test_significant_demographic_indices_can_return_empty_selection():
    indices = ExplainabilityViewer._significant_demographic_indices(np.zeros(4))

    assert indices.size == 0


def test_ct_center_slice_indices_ignore_attribution_peak():
    attribution = np.zeros((9, 11, 13))
    attribution[1, 2, 3] = 1.0

    indices = ExplainabilityViewer._ct_center_slice_indices(attribution)

    assert indices == (4, 5, 6)


def test_ct_center_slice_indices_require_3d_volume():
    with pytest.raises(ValueError, match="Expected a 3D CT volume"):
        ExplainabilityViewer._ct_center_slice_indices(np.zeros((9, 11)))


def test_ct_plot_contains_only_original_and_overlay_rows(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    viewer = ExplainabilityViewer(explainability_service=None)

    viewer._plot_ct(
        {
            "ct": np.zeros((5, 5, 5)),
            "attr": np.ones((5, 5, 5)),
        }
    )

    figure = plt.gcf()
    assert figure.get_label() == "FLOTO GUI – CT Explainability"
    titles = [axis.get_title() for axis in figure.axes if axis.get_title()]
    assert titles == [
        "Original – Coronal",
        "Original – Sagittal",
        "Original – Axial",
        "Overlay – Coronal",
        "Overlay – Sagittal",
        "Overlay – Axial",
    ]
    assert figure.get_size_inches()[1] == pytest.approx(7.5)
    plt.close(figure)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("demo", "FLOTO GUI – Demographic Explainability"),
        ("ct", "FLOTO GUI – CT Explainability"),
        ("ecg", "FLOTO GUI – ECG Explainability"),
    ],
)
def test_figure_window_titles_are_descriptive(monkeypatch, mode, expected):
    figure = plt.figure()
    set_window_title = []
    monkeypatch.setattr(
        figure.canvas.manager,
        "set_window_title",
        set_window_title.append,
    )

    ExplainabilityViewer._set_figure_window_title(figure, mode)

    assert figure.get_label() == expected
    assert set_window_title == [expected]
    plt.close(figure)
