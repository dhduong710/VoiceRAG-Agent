from math import ceil

from voicerag.common.errors import ErrorCode, VoiceRAGError

WINDOW_MS = 32


class BargeInDetector:
    def __init__(self, threshold: float = 0.5, min_speech_ms: int = 300):
        if not 0 < threshold < 1 or min_speech_ms <= 0:
            raise ValueError("Invalid barge-in configuration")

        self.threshold = threshold
        self._required_windows = ceil(min_speech_ms / WINDOW_MS)
        self.reset()

    def reset(self) -> None:
        self._speech_count = 0
        self._triggered = False

    def feed(self, probability: float, is_playing: bool) -> bool:
        if not 0 <= probability <= 1:
            raise VoiceRAGError(ErrorCode.BAD_AUDIO, "Invalid VAD probability")

        if not is_playing:
            self.reset()
            return False

        if self._triggered:
            return False

        self._speech_count = self._speech_count + 1 if probability >= self.threshold else 0

        if self._speech_count < self._required_windows:
            return False

        self._triggered = True
        return True
