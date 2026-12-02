import numpy as np

from floto_gui.ui.ct_widget import CtSliceWidget


def test_hidden_segmentation_does_not_build_slice_overlays(qtbot, monkeypatch):
    widget = CtSliceWidget(axis=1)
    qtbot.addWidget(widget)
    ct = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    mask = np.ones(ct.shape, dtype=np.int16)
    overlay_calls = []
    original = widget._mask_to_rgba

    def record_overlay(mask_slice):
        overlay_calls.append(mask_slice.shape)
        return original(mask_slice)

    monkeypatch.setattr(widget, "_mask_to_rgba", record_overlay)
    widget.load_ct_data(ct, mask, (1.0, 1.0, 1.0), (200.0, 100.0))

    widget.slider.setValue(3)
    assert overlay_calls == []

    widget.toggle_btn.setChecked(True)
    assert overlay_calls == [(6, 7)]

    widget.slider.setValue(4)
    assert overlay_calls == [(6, 7), (6, 7)]

    widget.toggle_btn.setChecked(False)
    widget.slider.setValue(1)
    assert overlay_calls == [(6, 7), (6, 7)]
