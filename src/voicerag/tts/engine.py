"""Lazy Piper adapter, retaining the voice's native WAV format."""

from __future__ import annotations

import os
import threading
import time
import wave
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Sequence

from .errors import TTSError
from .quality_pronunciation import prepare_speech
from .voices import VOICE_ID, VOICE_REVISION


class PiperEngine:
    """Lớp bọc Piper: nạp voice khi cần lần đầu và tạo WAV đúng định dạng gốc của voice."""

    def __init__(self, model_dir: Path, *, voice_id: str = VOICE_ID):
        """Ghi nhớ đường dẫn model; chưa nạp model để khởi động nhanh."""
        self.model_dir = Path(model_dir).resolve()
        self.voice_id = voice_id
        self.voice_version = VOICE_REVISION
        self.model_path = self.model_dir / f"{voice_id}.onnx"
        self.config_path = self.model_dir / f"{voice_id}.onnx.json"
        self._voice = None
        self._lock = threading.Lock()
        self.model_load_ms: float | None = None
        try:
            self.engine_version = version("piper-tts")
        except PackageNotFoundError:
            self.engine_version = "not-installed"

    def health(self) -> dict:
        """Trạng thái engine: phiên bản, model đã có/đã nạp chưa, thời gian nạp."""
        return {
            "engine": "piper",
            "engine_version": self.engine_version,
            "voice_id": self.voice_id,
            "voice_version": self.voice_version,
            "model_available": self.model_path.is_file() and self.config_path.is_file(),
            "model_loaded": self._voice is not None,
            "model_load_ms": self.model_load_ms,
        }

    def _load_locked(self) -> None:
        if self._voice is not None:
            return
        if not self.model_path.is_file() or not self.config_path.is_file():
            raise TTSError(
                "MODEL_NOT_FOUND",
                "Chưa có voice tiếng Việt. Chạy: python -m voicerag.tts download-voice",
            )
        started = time.perf_counter()
        try:
            from piper import PiperVoice

            self._voice = PiperVoice.load(str(self.model_path), config_path=str(self.config_path))
        except ImportError as exc:
            raise TTSError(
                "ENGINE_UNAVAILABLE", "Chưa cài Piper. Chạy: pip install -e .[tts]"
            ) from exc
        except Exception as exc:
            raise TTSError("ENGINE_UNAVAILABLE", f"Không nạp được Piper/voice: {exc}") from exc
        self.model_load_ms = (time.perf_counter() - started) * 1000

    def synthesize(self, chunks: Sequence[str], output_path: Path, *, length_scale: float) -> None:
        """Đọc lần lượt các đoạn text và ghi chung vào một file WAV tại ``output_path``."""
        # Piper keeps phonemizer/model state; serialize access to one loaded voice.
        with self._lock:
            self._load_locked()
            try:
                from piper import SynthesisConfig

                config = SynthesisConfig(length_scale=length_scale)
                with wave.open(str(output_path), "wb") as wav_file:
                    initialized = False
                    for text in chunks:
                        if os.environ.get("VOICERAG_TTS_QUALITY") == "1":
                            text = prepare_speech(text)
                        for audio in self._voice.synthesize(text, syn_config=config):
                            if not initialized:
                                wav_file.setnchannels(audio.sample_channels)
                                wav_file.setsampwidth(audio.sample_width)
                                wav_file.setframerate(audio.sample_rate)
                                initialized = True
                            elif (
                                wav_file.getnchannels() != audio.sample_channels
                                or wav_file.getsampwidth() != audio.sample_width
                                or wav_file.getframerate() != audio.sample_rate
                            ):
                                raise ValueError("Piper changed audio format between chunks")
                            wav_file.writeframesraw(audio.audio_int16_bytes)
                    if not initialized:
                        raise ValueError("Piper returned no audio")
            except TTSError:
                raise
            except Exception as exc:
                raise TTSError("SYNTHESIS_FAILED", f"Không tổng hợp được audio: {exc}") from exc
