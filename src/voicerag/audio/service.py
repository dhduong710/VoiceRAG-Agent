from threading import Lock

from voicerag.audio.barge_in import BargeInDetector
from voicerag.audio.config import load_audio_config
from voicerag.audio.endpoint import EndpointDetector
from voicerag.audio.preprocess import PCMBuffer, normalize_pcm16
from voicerag.audio.vad import SileroVAD
from voicerag.common.errors import ErrorCode, VoiceRAGError
from voicerag.common.schemas import VADEvent

SAMPLE_RATE = 16000


class AudioSession:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.buffer = PCMBuffer()
        self.vad = SileroVAD()
        config = load_audio_config()
        self.endpoint = EndpointDetector(
            session_id,
            threshold=config["speech_threshold"],
            pre_roll_ms=config["pre_roll_ms"],
            min_speech_ms=config["min_speech_ms"],
            silence_ms=config["silence_ms"],
            tail_ms=config["tail_ms"],
            max_segment_ms=config["max_segment_ms"],
        )
        self.barge_in = BargeInDetector(
            threshold=config["barge_in_threshold"],
            min_speech_ms=config["barge_in_min_speech_ms"],
        )
        self.is_playing = False
        self.interrupted = False

    def reset_detection(self) -> None:
        self.buffer.reset()
        self.vad.reset()
        self.endpoint.reset()
        self.barge_in.reset()
        self.interrupted = False

    def set_playback(self, is_playing: bool) -> None:
        if self.is_playing == is_playing:
            return

        if is_playing or not self.interrupted:
            self.reset_detection()
        else:
            self.barge_in.reset()
            self.interrupted = False

        self.is_playing = is_playing

    def feed(self, pcm: bytes) -> list[VADEvent]:
        events = []

        for window in self.buffer.feed(pcm):
            probability = self.vad.probability(window)
            endpoint_events = self.endpoint.feed(window, probability)

            if self.is_playing and not self.interrupted:
                if self.barge_in.feed(probability, True):
                    self.interrupted = True
                    events.append(VADEvent("barge_in", self.session_id))
                    events.append(VADEvent("speech_start", self.session_id))
                    events.extend(
                        event for event in endpoint_events
                        if event.type == "speech_end"
                    )
            else:
                events.extend(endpoint_events)

        return events


_sessions: dict[str, AudioSession] = {}
_lock = Lock()


def _get_session(session_id: str) -> AudioSession:
    if not session_id:
        raise VoiceRAGError(ErrorCode.BAD_AUDIO, "Missing session ID")

    if session_id not in _sessions:
        _sessions[session_id] = AudioSession(session_id)

    return _sessions[session_id]


def feed(pcm_frame: bytes, sample_rate: int,
         session_id: str) -> list[VADEvent]:
    if sample_rate != SAMPLE_RATE:
        raise VoiceRAGError(ErrorCode.BAD_AUDIO, "Expected 16000 Hz audio")

    pcm = normalize_pcm16(pcm_frame, sample_rate)

    with _lock:
        return _get_session(session_id).feed(pcm)


def set_playback(session_id: str, is_playing: bool) -> None:
    with _lock:
        _get_session(session_id).set_playback(is_playing)


def reset_session(session_id: str) -> None:
    with _lock:
        _sessions.pop(session_id, None)
