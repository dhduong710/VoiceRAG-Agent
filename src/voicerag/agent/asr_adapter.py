"""Connect the TV2 ASR service to the app without changing the TV2 module.

The adapter loads the Whisper model in the background when the app starts,
reports the loading state for the UI and gives Vietnamese messages for the
three ASR error codes. TV2 owns recognition itself.
"""
from __future__ import annotations

import logging
from pathlib import Path
from threading import Lock, Thread
from time import perf_counter

from voicerag.common.errors import ErrorCode, VoiceRAGError

log = logging.getLogger(__name__)

MESSAGES = {
    ErrorCode.BAD_AUDIO: "Âm thanh ghi được không hợp lệ. Hãy thử ghi âm lại.",
    ErrorCode.NO_SPEECH: "Không nghe rõ lời nói. Hãy nói gần micro hơn rồi thử lại.",
    ErrorCode.MODEL_UNAVAILABLE: "Mô hình nhận dạng giọng nói chưa sẵn sàng. Hãy kiểm tra cài đặt ASR rồi thử lại.",
}


class RealASR:
    """Wrap ``voicerag.asr.service.ASRService`` for the integrated app."""

    def __init__(self, config_path: Path | None = None, service=None):
        self.config_path = Path(config_path) if config_path else None
        self._service = service
        self._lock = Lock()
        self.state = "idle"
        self.warmup_ms: float | None = None
        self.model_id = ""
        self.error = ""

    def _get_service(self):
        with self._lock:
            if self._service is None:
                try:
                    from voicerag.asr.service import ASRService
                    from voicerag.asr.whisper_backend import ASRConfig
                except ImportError as exc:
                    raise VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE,
                                        'Install the ASR extra: pip install -e ".[asr]"') from exc
                config = ASRConfig.from_yaml(self.config_path) if self.config_path else ASRConfig()
                self._service = ASRService(config)
            if not self.model_id:
                config = getattr(self._service, "_config", None)
                self.model_id = getattr(config, "model", "") or type(self._service).__name__
            return self._service

    def warmup(self):
        """Load the model and decode a short silent clip. Safe to call once at startup."""
        self.state = "loading"
        start = perf_counter()
        try:
            service = self._get_service()
            backend = getattr(service, "_backend", None)
            if backend is not None and hasattr(backend, "transcribe"):
                import numpy as np

                language = getattr(getattr(service, "_config", None), "language", "vi")
                backend.transcribe(np.zeros(16_000, dtype=np.float32), language)
            elif hasattr(service, "warmup"):
                service.warmup()
        except Exception as exc:  # noqa: BLE001 - startup must not crash the app
            self.state = "failed"
            self.error = str(exc)
            log.warning("ASR warm-up failed: %s", exc)
            return
        self.warmup_ms = round((perf_counter() - start) * 1000, 3)
        self.state = "ready"

    def start_warmup(self) -> Thread:
        """Warm up on a separate thread so text chat can run meanwhile."""
        thread = Thread(target=self.warmup, name="voicerag-asr-warmup", daemon=True)
        self.state = "loading"
        thread.start()
        return thread

    def status(self) -> dict:
        return {"backend": "whisper", "state": self.state, "model": self.model_id,
                "warmup_ms": self.warmup_ms}

    def transcribe(self, segment, language_hint="vi"):
        try:
            return self._get_service().transcribe(segment, language_hint)
        except VoiceRAGError as exc:
            if exc.code in MESSAGES:
                raise VoiceRAGError(exc.code, MESSAGES[exc.code]) from exc
            raise
        except Exception as exc:
            raise VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE, MESSAGES[ErrorCode.MODEL_UNAVAILABLE]) from exc
