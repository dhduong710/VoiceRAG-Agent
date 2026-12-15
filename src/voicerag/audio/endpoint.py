from collections import deque
from math import ceil

from voicerag.common.errors import ErrorCode, VoiceRAGError
from voicerag.common.schemas import SpeechSegment, VADEvent

WINDOW_MS = 32
WINDOW_BYTES = 1024
SAMPLE_RATE = 16000


class EndpointDetector:
    def __init__(self, session_id: str, threshold: float = 0.5,
                 pre_roll_ms: int = 250, min_speech_ms: int = 128,
                 silence_ms: int = 600, tail_ms: int = 128,
                 max_segment_ms: int = 32000):
        self.session_id = session_id
        self.threshold = threshold
        self._start_windows = ceil(min_speech_ms / WINDOW_MS)
        self._end_windows = ceil(silence_ms / WINDOW_MS)
        self._tail_windows = ceil(tail_ms / WINDOW_MS)
        self._max_windows = max_segment_ms // WINDOW_MS
        history_size = ceil(pre_roll_ms / WINDOW_MS) + self._start_windows

        if (not 0 < threshold < 1 or min_speech_ms <= 0 or pre_roll_ms < 0
                or silence_ms <= 0 or not 0 <= tail_ms < silence_ms
                or self._max_windows <= history_size):
            raise ValueError("Invalid endpoint configuration")

        self._history = deque(maxlen=history_size)
        self.reset()

    def reset(self) -> None:
        self._history.clear()
        self._frames: list[bytes] = []
        self._elapsed_ms = 0
        self._start_ms = 0
        self._speech_count = 0
        self._silence_count = 0

    def feed(self, pcm: bytes, probability: float) -> list[VADEvent]:
        if len(pcm) != WINDOW_BYTES or not 0 <= probability <= 1:
            raise VoiceRAGError(
                ErrorCode.BAD_AUDIO,
                "Invalid VAD window or probability"
            )

        self._elapsed_ms += WINDOW_MS
        is_speech = probability >= self.threshold

        if not self._frames:
            self._history.append(pcm)
            self._speech_count = self._speech_count + 1 if is_speech else 0

            if self._speech_count < self._start_windows:
                return []

            self._frames = list(self._history)
            self._history.clear()
            self._start_ms = self._elapsed_ms - len(self._frames) * WINDOW_MS
            self._silence_count = 0

            return [VADEvent("speech_start", self.session_id)]

        self._frames.append(pcm)
        self._silence_count = 0 if is_speech else self._silence_count + 1

        if (self._silence_count < self._end_windows
                and len(self._frames) < self._max_windows):
            return []

        trim = max(0, self._silence_count - self._tail_windows)
        frames = self._frames[:-trim] if trim else self._frames

        segment = SpeechSegment(
            pcm16=b"".join(frames),
            sr_hz=SAMPLE_RATE,
            start_ms=self._start_ms,
            end_ms=self._start_ms + len(frames) * WINDOW_MS,
        )

        if trim:
            self._history.extend(self._frames[-trim:])

        self._frames = []
        self._speech_count = 0
        self._silence_count = 0

        return [VADEvent("speech_end", self.session_id, segment)]
