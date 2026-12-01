from threading import Event

class CancelToken:
    """Cooperative cancellation only; cannot force-stop native inference."""
    def __init__(self):
        self._event = Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()
