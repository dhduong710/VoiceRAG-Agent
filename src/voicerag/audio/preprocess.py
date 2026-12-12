from math import gcd

import numpy as np
from scipy.signal import resample_poly

from voicerag.common.errors import ErrorCode, VoiceRAGError

SAMPLE_RATE = 16000


def normalize_pcm16(pcm: bytes, sample_rate: int, channels: int = 1) -> bytes:
    if sample_rate <= 0 or channels <= 0 or not pcm or len(pcm) % (2 * channels):
        raise VoiceRAGError(ErrorCode.BAD_AUDIO, "Invalid PCM16 audio")

    if sample_rate == SAMPLE_RATE and channels == 1:
        return pcm

    samples = np.frombuffer(pcm, dtype="<i2").reshape(-1, channels)
    mono = samples.astype(np.float64).mean(axis=1)

    if sample_rate != SAMPLE_RATE:
        divisor = gcd(sample_rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, sample_rate // divisor)

    return np.clip(np.rint(mono), -32768, 32767).astype("<i2").tobytes()


def clipping_ratio(pcm: bytes) -> float:
    if not pcm or len(pcm) % 2:
        raise VoiceRAGError(ErrorCode.BAD_AUDIO, "Invalid PCM16 audio")

    samples = np.frombuffer(pcm, dtype="<i2")
    return float(np.mean((samples == -32768) | (samples == 32767)))


class PCMBuffer:
    def __init__(self, window_samples: int = 512):
        if window_samples <= 0:
            raise ValueError("window_samples must be positive")
        self.window_bytes = window_samples * 2
        self._buffer = bytearray()

    def feed(self, pcm: bytes) -> list[bytes]:
        if len(pcm) % 2:
            raise VoiceRAGError(ErrorCode.BAD_AUDIO, "Invalid PCM16 frame")

        self._buffer.extend(pcm)
        end = len(self._buffer) // self.window_bytes * self.window_bytes
        windows = [bytes(self._buffer[i:i + self.window_bytes])
                   for i in range(0, end, self.window_bytes)]
        del self._buffer[:end]
        return windows

    def reset(self) -> None:
        self._buffer.clear()
