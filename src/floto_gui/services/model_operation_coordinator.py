"""Process-local coordination for operations that mutate model device state."""

from contextlib import contextmanager
from threading import RLock


class ModelOperationCoordinator:
    """Serialize model use and device transitions across application services.

    The lock is re-entrant because a high-level operation (for example an
    explanation) may call a ``ModelService`` method that also protects its own
    device transition.  Keeping one coordinator on ``ModelService`` makes those
    nested calls safe while preventing predictions and attributions from
    moving a model out from under one another.
    """

    def __init__(self):
        self._lock = RLock()

    @contextmanager
    def operation(self):
        """Hold exclusive access to model/device resources for one operation."""
        with self._lock:
            yield
