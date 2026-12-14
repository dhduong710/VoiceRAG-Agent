"""Warm up the TV3 retrieval service in the background and report its state.

TV3 owns retrieval. This adapter only calls its public ``retrieve`` and
``check_ready`` so that the first document question does not pay for loading
the E5 model and FAISS index, and so ``/api/health`` can show whether the
index is usable.
"""
from __future__ import annotations

import logging
from threading import Thread
from time import perf_counter

log = logging.getLogger(__name__)


class RealRAG:
    def __init__(self, retrieve=None, check_ready=None):
        if retrieve is None or check_ready is None:
            from voicerag.rag import service

            retrieve = retrieve or service.retrieve
            check_ready = check_ready or service.check_ready
        self._retrieve = retrieve
        self._check_ready = check_ready
        self.state = "idle"
        self.warmup_ms: float | None = None
        self.rows: int | None = None
        self.error = ""

    def retrieve(self, query, top_k):
        return self._retrieve(query, top_k)

    def warmup(self):
        self.state = "loading"
        start = perf_counter()
        try:
            report = self._check_ready(warm_model=True)
        except Exception as exc:  # noqa: BLE001 - startup must not crash the app
            self.state = "failed"
            self.error = str(exc)
            log.warning("RAG warm-up failed: %s", exc)
            return
        self.rows = report.get("rows") if isinstance(report, dict) else None
        self.warmup_ms = round((perf_counter() - start) * 1000, 3)
        self.state = "ready"

    def start_warmup(self) -> Thread:
        thread = Thread(target=self.warmup, name="voicerag-rag-warmup", daemon=True)
        self.state = "loading"
        thread.start()
        return thread

    def status(self) -> dict:
        return {"backend": "faiss-e5", "state": self.state, "rows": self.rows,
                "warmup_ms": self.warmup_ms, "error": self.error}
