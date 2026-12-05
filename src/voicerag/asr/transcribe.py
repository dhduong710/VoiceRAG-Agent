"""Prepare a VAD speech segment for the Whisper backend."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import TYPE_CHECKING

from voicerag.common.errors import ErrorCode, VoiceRAGError
from voicerag.common.schemas import SpeechSegment

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


SAMPLE_RATE = 16_000


def read_wav(path: Path) -> SpeechSegment:
    """Read a mono 16 kHz PCM16 WAV as one speech segment."""
    try:
        with wave.open(str(path), "rb") as source:
            if source.getnchannels() != 1 or source.getsampwidth() != 2 or source.getframerate() != SAMPLE_RATE:
                raise VoiceRAGError(ErrorCode.BAD_AUDIO, "Expected a mono 16 kHz PCM16 WAV")
            frames = source.getnframes()
            pcm16 = source.readframes(frames)
    except (OSError, EOFError, wave.Error) as error:
        raise VoiceRAGError(ErrorCode.BAD_AUDIO, f"Could not read WAV file {path}: {error}") from error
    if len(pcm16) != frames * 2:
        raise VoiceRAGError(ErrorCode.BAD_AUDIO, "WAV ended before the declared frame count")
    return SpeechSegment(pcm16, SAMPLE_RATE, 0, round(frames * 1000 / SAMPLE_RATE))


def pcm16_to_waveform(segment: SpeechSegment) -> NDArray[np.float32]:
    """Convert raw little-endian mono PCM16 to float samples in [-1, 1)."""
    if segment.sr_hz != SAMPLE_RATE or len(segment.pcm16) % 2:
        raise VoiceRAGError(ErrorCode.BAD_AUDIO, "Expected mono 16 kHz PCM16 audio")
    if not segment.pcm16:
        raise VoiceRAGError(ErrorCode.NO_SPEECH, "The speech segment is empty")
    if segment.start_ms < 0 or segment.end_ms <= segment.start_ms:
        raise VoiceRAGError(ErrorCode.BAD_AUDIO, "Invalid speech segment timestamps")

    try:
        import numpy as np
    except ImportError as error:
        raise VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE, "Install the ASR dependencies") from error

    samples = np.frombuffer(segment.pcm16, dtype="<i2")
    if not samples.any():
        raise VoiceRAGError(ErrorCode.NO_SPEECH, "The speech segment contains only silence")
    return samples.astype(np.float32) / 32768.0
