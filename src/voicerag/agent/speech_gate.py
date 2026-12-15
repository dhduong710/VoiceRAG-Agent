"""Energy-based speech gate used by TV6 until the TV1 VAD is handed over.

The mock VAD keeps only loud frames, which removes quiet consonants and pauses.
For real ASR the gate keeps everything from the first voiced frame to the last
one, plus a short margin, so Whisper receives the whole utterance.
"""
from array import array
from math import sqrt

from voicerag.common.schemas import SpeechSegment, VADEvent

FRAME_MS = 20


class EnergySpeechGate:
    def __init__(self, threshold_rms: float = 300.0, end_silence_ms: int = 800,
                 margin_ms: int = 200, min_speech_ms: int = 100):
        self.threshold_rms = threshold_rms
        self.end_silence_ms = end_silence_ms
        self.margin_ms = margin_ms
        self.min_speech_ms = min_speech_ms
        self.session_id = None
        self._reset()

    def _reset(self):
        self.pre = []
        self.frames = []
        self.voiced_ms = 0
        self.silence_ms = 0
        self.position_ms = 0
        self.start_ms = 0

    @staticmethod
    def rms(pcm_frame: bytes) -> float:
        samples = array("h")
        samples.frombytes(pcm_frame[: len(pcm_frame) - len(pcm_frame) % 2])
        if not samples:
            return 0.0
        return sqrt(sum(s * s for s in samples) / len(samples))

    def feed(self, pcm_frame: bytes, sample_rate: int, session_id: str) -> list[VADEvent]:
        if session_id != self.session_id:
            self.session_id = session_id
            self._reset()
        frame_ms = len(pcm_frame) * 500 // sample_rate
        voiced = self.rms(pcm_frame) >= self.threshold_rms
        self.position_ms += frame_ms
        margin_frames = max(1, self.margin_ms // max(frame_ms, 1))
        if not self.frames:
            if not voiced:
                self.pre = [*self.pre, pcm_frame][-margin_frames:]
                return []
            self.start_ms = self.position_ms - frame_ms * (len(self.pre) + 1)
            self.frames = [*self.pre, pcm_frame]
            self.pre = []
            self.voiced_ms, self.silence_ms = frame_ms, 0
            return []
        self.frames.append(pcm_frame)
        if voiced:
            self.voiced_ms += frame_ms
            self.silence_ms = 0
            return []
        self.silence_ms += frame_ms
        if self.silence_ms < self.end_silence_ms:
            return []
        # Keep a short margin after the last voiced frame.
        trailing = max(0, (self.silence_ms - self.margin_ms) // max(frame_ms, 1))
        kept = self.frames[: len(self.frames) - trailing]
        voiced_ms = self.voiced_ms
        start_ms = max(0, self.start_ms)
        self.frames, self.voiced_ms, self.silence_ms = [], 0, 0
        if voiced_ms < self.min_speech_ms:
            return []
        pcm = b"".join(kept)
        segment = SpeechSegment(pcm, sample_rate, start_ms, start_ms + len(pcm) * 500 // sample_rate)
        return [VADEvent("speech_end", session_id, segment)]
