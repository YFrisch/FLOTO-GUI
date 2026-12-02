from PyQt5.QtCore import QObject, QThread, pyqtSignal


class Worker(QObject):
    """Executes a function inside a background thread."""

    finished = pyqtSignal(object)

    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs

    def run(self):
        # Execute the task and emit the result.
        try:
            result = self.func(*self.args, **self.kwargs)
            self.finished.emit(result)
        except Exception as e:
            self.finished.emit(e)


class ThreadService:
    """Runs long tasks without blocking the GUI."""

    def __init__(self, parent=None):
        self.parent = parent
        self.thread = None
        self.worker = None

    def is_running(self):
        return self.thread is not None and self.thread.isRunning()

    def run(self, func, on_finished, *args, **kwargs):
        # Start a new Qt worker thread.
        if self.is_running():
            return False

        self.thread = QThread(self.parent)
        self.worker = Worker(func, *args, **kwargs)
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(on_finished)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self._clear)

        self.thread.start()
        return True

    def _clear(self):
        # Release thread references after completion.
        self.thread = None
        self.worker = None
