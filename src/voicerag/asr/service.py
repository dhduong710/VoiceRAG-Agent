"""Public ASR service for a completed speech segment."""

from voicerag.asr.transcribe import pcm16_to_waveform
from voicerag.asr.whisper_backend import ASRConfig, WhisperBackend
from voicerag.common.errors import ErrorCode, VoiceRAGError
from voicerag.common.schemas import ASRResult, SpeechSegment


class ASRService:
    def __init__(self, config: ASRConfig = ASRConfig()):
        self._config = config
        self._backend = WhisperBackend(config)

    def transcribe(self, segment: SpeechSegment, language_hint: str | None = None) -> ASRResult:
        waveform = pcm16_to_waveform(segment)
        language, segments = self._backend.transcribe(waveform, language_hint or self._config.language)
        if not segments:
            raise VoiceRAGError(ErrorCode.NO_SPEECH, "Whisper returned no speech")

        return ASRResult(
            transcript=" ".join(part["text"] for part in segments),
            language=language,
            segments=segments,
            duration_ms=len(waveform) * 1000 / segment.sr_hz,
        )


_default_service = ASRService()


def transcribe(segment: SpeechSegment, language_hint: str = "vi") -> ASRResult:
    return _default_service.transcribe(segment, language_hint)
