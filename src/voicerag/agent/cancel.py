from threading import Event

class CancelToken:
    """Cooperative cancellation only; cannot force-stop native inference."""
    def __init__(self):
        self._event = Event()

    def cancel(self) -> None:
        self._event.set()

    def wait(self, timeout: float) -> bool:
        """Wait for cancellation in demo fixtures and cooperative workers."""
        return self._event.wait(timeout)

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()
