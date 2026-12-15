"""Lazy, reusable faster-whisper backend."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from voicerag.common.errors import ErrorCode, VoiceRAGError

if TYPE_CHECKING:
    import numpy as np
    from faster_whisper import WhisperModel
    from numpy.typing import NDArray


@dataclass(frozen=True)
class ASRConfig:
    model: str = "base"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "vi"
    beam_size: int = 5
    revision: str | None = None
    hotwords: str | None = None

    @classmethod
    def from_yaml(cls, path: Path) -> ASRConfig:
        import yaml

        with path.open(encoding="utf-8") as config_file:
            options = yaml.safe_load(config_file)
        if not isinstance(options, dict) or options.pop("backend", "faster-whisper") != "faster-whisper":
            raise ValueError(f"Expected faster-whisper configuration in {path}")
        return cls(**options)

    def decoding_parameters(self, language: str) -> dict:
        return {
            "language": language,
            "task": "transcribe",
            "beam_size": self.beam_size,
            "vad_filter": False,
            "condition_on_previous_text": False,
            **({"hotwords": self.hotwords} if self.hotwords else {}),
        }


class WhisperBackend:
    def __init__(self, config: ASRConfig):
        self.config = config
        self._model: WhisperModel | None = None
        self._load_lock = Lock()

    def _get_model(self) -> WhisperModel:
        with self._load_lock:
            if self._model is None:
                try:
                    from faster_whisper import WhisperModel

                    self._model = WhisperModel(
                        self.config.model,
                        device=self.config.device,
                        compute_type=self.config.compute_type,
                        revision=self.config.revision,
                    )
                except Exception as error:
                    raise VoiceRAGError(
                        ErrorCode.MODEL_UNAVAILABLE,
                        f"Could not load Whisper model {self.config.model!r}: {error}",
                    ) from error
            return self._model

    def transcribe(self, waveform: NDArray[np.float32], language: str) -> tuple[str, list[dict]]:
        model = self._get_model()
        try:
            segments, info = model.transcribe(waveform, **self.config.decoding_parameters(language))
            # Inference also runs while consuming the generator.
            result = []
            for segment in segments:
                text = segment.text.strip()
                if text:
                    result.append({
                        "start_ms": round(segment.start * 1000),
                        "end_ms": round(segment.end * 1000),
                        "text": text,
                        "avg_logprob": segment.avg_logprob,
                        "no_speech_prob": segment.no_speech_prob,
                        "temperature": segment.temperature,
                    })
        except (OSError, RuntimeError) as error:
            raise VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE, "Whisper inference failed") from error
        return info.language, result
