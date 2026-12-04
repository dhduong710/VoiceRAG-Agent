"""Write timing/error metadata without storing raw audio or chat text."""
import json
from pathlib import Path
from time import time


class TurnLog:
    def __init__(self, path, mode):
        self.path = Path(path)
        self.mode = mode

    def write(self, turn, status, elapsed_ms, error=None, *, channel):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": time(),
            "request_id": turn.request_id,
            "mode": self.mode,
            "channel": channel,
            "status": status,
            "error": error,
            "route": turn.route,
            "stage_timings_ms": turn.timings,
            "elapsed_ms": round(elapsed_ms, 3),
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
