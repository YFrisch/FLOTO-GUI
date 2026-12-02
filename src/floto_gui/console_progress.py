"""Small dependency-free terminal progress indicator for application startup."""

import sys
import threading
import time
from collections.abc import Callable
from types import TracebackType
from typing import Literal, TextIO

ProgressCallback = Callable[[str], None]


class ConsoleSpinner:
    """Display an animated spinner on terminals and line-based progress elsewhere."""

    _FRAMES = ("◐", "◓", "◑", "◒")

    def __init__(
        self,
        message: str,
        *,
        stream: TextIO | None = None,
        interval: float = 0.12,
    ):
        self._message = message
        self._stream = stream or sys.stderr
        self._interval = interval
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._started_at = 0.0
        self._last_width = 0
        self._interactive = self._stream.isatty()

    def __enter__(self):
        self._started_at = time.monotonic()
        if self._interactive:
            self._thread = threading.Thread(target=self._animate, daemon=True)
            self._thread.start()
        else:
            self._write_line(f"[....] {self._message}")
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        _exception: BaseException | None,
        _traceback: TracebackType | None,
    ) -> Literal[False]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()

        elapsed = time.monotonic() - self._started_at
        marker = " OK " if exception_type is None else "FAIL"
        suffix = "ready" if exception_type is None else "failed"
        self._finish_line(f"[{marker}] FLOTO GUI {suffix} ({elapsed:.1f}s)")
        return False

    def update(self, message: str) -> None:
        """Replace the current terminal message or emit the next progress line."""
        with self._lock:
            self._message = message
        if not self._interactive:
            self._write_line(f"[....] {message}")

    def _animate(self) -> None:
        frame_index = 0
        while not self._stop_event.is_set():
            with self._lock:
                message = self._message
            self._write_status(f"{self._FRAMES[frame_index]} {message}")
            frame_index = (frame_index + 1) % len(self._FRAMES)
            self._stop_event.wait(self._interval)

    def _write_status(self, text: str) -> None:
        padding = " " * max(0, self._last_width - len(text))
        self._stream.write(f"\r{text}{padding}")
        self._stream.flush()
        self._last_width = len(text)

    def _write_line(self, text: str) -> None:
        self._stream.write(f"{text}\n")
        self._stream.flush()

    def _finish_line(self, text: str) -> None:
        if self._interactive:
            self._write_status(text)
            self._stream.write("\n")
            self._stream.flush()
        else:
            self._write_line(text)
