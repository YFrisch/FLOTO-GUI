import logging

import matplotlib.pyplot as plt
import numpy as np
from PyQt5.QtCore import QObject, QThread, pyqtSignal
from PyQt5.QtWidgets import QApplication, QMessageBox

LOGGER = logging.getLogger(__name__)


class ExplainabilityWorker(QObject):
    """Runs an ExplainabilityService request in a background thread."""

    finished = pyqtSignal(str, object)

    def __init__(self, explainability_service, mode):
        super().__init__()
        self.explainability_service = explainability_service
        self.mode = mode

    def run(self):
        try:
            if self.mode == "demo":
                data = self.explainability_service.get_demo_explanation()
            elif self.mode == "ct":
                data = self.explainability_service.get_ct_explanation()
            elif self.mode == "ecg":
                data = self.explainability_service.get_ecg_explanation()
            else:
                raise ValueError(f"Unknown explanation mode: {self.mode}")

            self.finished.emit(self.mode, data)

        except Exception as error:
            self.finished.emit(self.mode, error)


class ExplainabilityViewer:
    """Displays results provided by the shared explainability service."""

    WINDOW_TITLES = {
        "demo": "FLOTO GUI – Demographic Explainability",
        "ct": "FLOTO GUI – CT Explainability",
        "ecg": "FLOTO GUI – ECG Explainability",
    }
    POSITIVE_ATTRIBUTION_COLOR = "#D55E00"
    NEGATIVE_ATTRIBUTION_COLOR = "#0072B2"
    ZERO_ATTRIBUTION_COLOR = "#7F8C8D"
    DEMOGRAPHIC_RELATIVE_ATTRIBUTION_THRESHOLD = 0.01
    DEMOGRAPHIC_ABSOLUTE_ATTRIBUTION_THRESHOLD = 1e-8
    DEMOGRAPHIC_TOP_PADDING_ROWS = 2
    DEMOGRAPHIC_ABBREVIATIONS = {
        "asa": "ASA",
        "avk": "AVK",
        "lvef": "LVEF",
        "nyhae": "NYHA",
        "pci": "PCI",
    }

    def __init__(self, explainability_service, parent=None):
        self.explainability_service = explainability_service
        self.parent = parent

        self.thread = None
        self.worker = None
        self.loading_box = None

    def _start(self, mode):
        if self.thread is not None and self.thread.isRunning():
            return

        self.loading_box = QMessageBox(self.parent)
        self.loading_box.setWindowTitle(f"{self.WINDOW_TITLES[mode]} – Loading")
        self.loading_box.setText(f"Loading {mode.upper()} explanation...\nPlease wait.")
        self.loading_box.setStandardButtons(QMessageBox.NoButton)
        self.loading_box.show()

        self.thread = QThread()
        self.worker = ExplainabilityWorker(self.explainability_service, mode)
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self._handle_result)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self._clear_thread)

        self.thread.start()

    def _clear_thread(self):
        self.thread = None
        self.worker = None

    def _handle_result(self, mode, data):
        if self.loading_box is not None:
            self.loading_box.done(0)
            self.loading_box.close()
            self.loading_box.deleteLater()
            self.loading_box = None
            QApplication.processEvents()

        if isinstance(data, Exception):
            QMessageBox.critical(self.parent, "Explanation Error", str(data))
            return

        if mode == "demo":
            self._plot_demo(data)
        elif mode == "ct":
            self._plot_ct(data)
        elif mode == "ecg":
            self._plot_ecg(data)

    def show_demo_explanation(self):
        self._start("demo")

    def show_ct_explanation(self):
        self._start("ct")

    def show_ecg_explanation(self):
        self._start("ecg")

    @classmethod
    def _set_figure_window_title(cls, figure, mode):
        """Give a Matplotlib window a stable, descriptive application title."""
        title = cls.WINDOW_TITLES[mode]
        figure.set_label(title)
        manager = getattr(figure.canvas, "manager", None)
        if manager is not None:
            manager.set_window_title(title)

    @classmethod
    def _demographic_label(cls, name, value):
        words = str(name).removeprefix("admission_").split("_")
        readable_name = " ".join(
            cls.DEMOGRAPHIC_ABBREVIATIONS.get(word, word) for word in words
        )
        readable_name = readable_name[:1].upper() + readable_name[1:]
        numeric_value = float(value)
        value_text = "missing" if np.isnan(numeric_value) else f"{numeric_value:.3g}"
        return f"{readable_name}: {value_text}"

    @classmethod
    def _demographic_bar_color(cls, attribution):
        if attribution > 0:
            return cls.POSITIVE_ATTRIBUTION_COLOR
        if attribution < 0:
            return cls.NEGATIVE_ATTRIBUTION_COLOR
        return cls.ZERO_ATTRIBUTION_COLOR

    @classmethod
    def _significant_demographic_indices(cls, attributions):
        absolute = np.abs(np.asarray(attributions, dtype=float).reshape(-1))
        absolute[~np.isfinite(absolute)] = 0.0
        maximum = absolute.max(initial=0.0)
        threshold = max(
            cls.DEMOGRAPHIC_ABSOLUTE_ATTRIBUTION_THRESHOLD,
            maximum * cls.DEMOGRAPHIC_RELATIVE_ATTRIBUTION_THRESHOLD,
        )
        return np.flatnonzero(absolute > threshold)

    def _plot_demo(self, data):
        values = np.asarray(data["values"]).reshape(-1)
        attr = np.asarray(data["attr"]).reshape(-1)
        names = data.get("names")

        if names is None:
            names = [f"Feature {index}" for index in range(len(attr))]

        if len(values) != len(attr) or len(names) != len(attr):
            raise ValueError(
                "Demographic names, values, and attributions must have equal lengths."
            )

        significant = self._significant_demographic_indices(attr)
        order = significant[np.argsort(np.abs(attr[significant]))]
        sorted_attr = attr[order]
        sorted_values = values[order]
        sorted_labels = [
            self._demographic_label(names[index], sorted_values[position])
            for position, index in enumerate(order)
        ]

        n = len(sorted_attr)
        fig_height = max(
            3.5,
            min(9.0, 1.5 + (n + self.DEMOGRAPHIC_TOP_PADDING_ROWS) * 0.4),
        )
        fig, ax = plt.subplots(figsize=(13, fig_height), constrained_layout=True)
        self._set_figure_window_title(fig, "demo")

        if n == 0:
            ax.text(
                0.5,
                0.5,
                "No demographic contributions above the display threshold.",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.axis("off")
            plt.show()
            return

        colors = [self._demographic_bar_color(value) for value in sorted_attr]

        ax.barh(
            range(len(sorted_attr)),
            sorted_attr,
            color=colors,
            edgecolor="#333333",
            linewidth=0.4,
            height=0.7,
        )

        max_abs = np.abs(sorted_attr).max() or 1e-8
        offset = max_abs * 0.025

        for i, attr_value in enumerate(sorted_attr):
            horizontal_alignment = "left" if attr_value >= 0 else "right"
            ax.text(
                attr_value + (offset if attr_value >= 0 else -offset),
                i,
                f"{attr_value:+.4f}",
                va="center",
                ha=horizontal_alignment,
                fontsize=8,
                clip_on=False,
            )

        ax.set_yticks(range(len(sorted_attr)))
        ax.set_yticklabels(sorted_labels, fontsize=9)
        ax.set_ylim(
            -0.5,
            n - 0.5 + self.DEMOGRAPHIC_TOP_PADDING_ROWS,
        )
        ax.tick_params(axis="y", pad=6)
        ax.axvline(0, color="black", linewidth=1.0)
        ax.set_xlabel("Logit effect when feature is present")
        ax.set_title(
            "Feature Occlusion – Demographics\n"
            "Orange supports and blue opposes the patient logit",
            fontweight="bold",
        )

        x_low, x_high = ax.get_xlim()
        margin = (x_high - x_low) * 0.15
        ax.set_xlim(x_low - margin, x_high + margin)

        plt.show()

    @staticmethod
    def _ct_center_slice_indices(volume):
        if volume.ndim != 3:
            raise ValueError(f"Expected a 3D CT volume, received shape {volume.shape}.")
        return tuple(size // 2 for size in volume.shape)

    def _plot_ct(self, data):
        ct_np = data["ct"]
        attr_ct_np = data["attr"]

        coronal, sagittal, axial = self._ct_center_slice_indices(attr_ct_np)
        LOGGER.info(
            "CT explanation center slices: shape=%s, coronal=%d, sagittal=%d, axial=%d",
            attr_ct_np.shape,
            coronal,
            sagittal,
            axial,
        )

        slices_ct = [
            ct_np[coronal, :, :],
            ct_np[:, sagittal, :],
            ct_np[:, :, axial],
        ]

        slices_attr = [
            attr_ct_np[coronal, :, :],
            attr_ct_np[:, sagittal, :],
            attr_ct_np[:, :, axial],
        ]

        titles = ["Coronal", "Sagittal", "Axial"]
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
        self._set_figure_window_title(fig, "ct")

        for column, (ct_slice, attr_slice, title) in enumerate(
            zip(slices_ct, slices_attr, titles, strict=True)
        ):
            ct_slice = np.rot90(ct_slice)
            attr_slice = np.rot90(attr_slice)
            vmax = np.abs(attr_slice).max() or 1e-8

            axes[0, column].imshow(ct_slice, cmap="gray")
            axes[0, column].set_title(f"Original – {title}")
            axes[0, column].axis("off")

            axes[1, column].imshow(ct_slice, cmap="gray")
            overlay_image = axes[1, column].imshow(
                attr_slice,
                cmap="seismic",
                vmin=-vmax,
                vmax=vmax,
                alpha=0.5,
            )
            axes[1, column].set_title(f"Overlay – {title}")
            axes[1, column].axis("off")
            fig.colorbar(
                overlay_image,
                ax=axes[1, column],
                fraction=0.046,
                pad=0.03,
            )

        fig.suptitle(
            "Patch Occlusion – CT Volume\n"
            "Red regions support and blue regions oppose the patient logit",
            fontweight="bold",
        )

        plt.show()

    def _plot_ecg(self, data):
        ecg_np = data["ecg"]
        attr_ecg_np = data["attr"]

        lead_names = [
            "I",
            "II",
            "III",
            "aVR",
            "aVL",
            "aVF",
            "V1",
            "V2",
            "V3",
            "V4",
            "V5",
            "V6",
        ]

        if attr_ecg_np.ndim == 1:
            attr_ecg_np = attr_ecg_np[np.newaxis, :]
            ecg_np = ecg_np[np.newaxis, :]

        number_of_leads = min(attr_ecg_np.shape[0], len(lead_names))
        global_vmax = np.abs(attr_ecg_np).max() or 1e-8

        fig, axes = plt.subplots(
            number_of_leads,
            1,
            figsize=(14, 10),
            sharex=True,
            constrained_layout=True,
        )
        self._set_figure_window_title(fig, "ecg")

        if number_of_leads == 1:
            axes = [axes]

        for lead_index, axis in enumerate(axes):
            signal = ecg_np[lead_index]
            attribution = attr_ecg_np[lead_index]
            time_points = np.arange(len(signal))

            y_min = np.nanmin(signal)
            y_max = np.nanmax(signal)
            y_padding = (y_max - y_min) * 0.15 or 1.0

            axis.imshow(
                attribution[np.newaxis, :],
                aspect="auto",
                cmap="seismic",
                vmin=-global_vmax,
                vmax=global_vmax,
                extent=[
                    time_points[0],
                    time_points[-1],
                    y_min - y_padding,
                    y_max + y_padding,
                ],
                alpha=0.45,
                origin="lower",
            )

            axis.plot(time_points, signal, color="black", linewidth=0.7)
            axis.set_ylim(y_min - y_padding, y_max + y_padding)
            axis.set_ylabel(
                lead_names[lead_index],
                rotation=0,
                labelpad=22,
                va="center",
                fontsize=9,
            )
            axis.set_yticks([])
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.tick_params(left=False)

        axes[-1].set_xlabel("Time points")

        fig.suptitle(
            "Window Occlusion – ECG\n"
            "Red regions support and blue regions oppose the patient logit",
            fontweight="bold",
        )

        scalar_mappable = plt.cm.ScalarMappable(
            cmap="seismic",
            norm=plt.Normalize(vmin=-global_vmax, vmax=global_vmax),
        )
        scalar_mappable.set_array([])

        fig.colorbar(
            scalar_mappable,
            ax=axes,
            fraction=0.015,
            pad=0.02,
            label="Occlusion effect on logit",
        )

        plt.show()
