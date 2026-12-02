import io

import pytest

from floto_gui.console_progress import ConsoleSpinner


def test_noninteractive_spinner_reports_each_stage():
    output = io.StringIO()

    with ConsoleSpinner("Starting", stream=output) as spinner:
        spinner.update("Loading configuration")
        spinner.update("Loading models")

    lines = output.getvalue().splitlines()
    assert lines[:3] == [
        "[....] Starting",
        "[....] Loading configuration",
        "[....] Loading models",
    ]
    assert lines[3].startswith("[ OK ] FLOTO GUI ready (")


def test_spinner_reports_failure_without_suppressing_exception():
    output = io.StringIO()

    with (
        pytest.raises(RuntimeError, match="broken checkpoint"),
        ConsoleSpinner("Starting", stream=output),
    ):
        raise RuntimeError("broken checkpoint")

    assert "[FAIL] FLOTO GUI failed" in output.getvalue()
