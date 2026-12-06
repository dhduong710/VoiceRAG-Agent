import pytest

from voicerag.audio.endpoint import EndpointDetector
from voicerag.common.errors import ErrorCode, VoiceRAGError

SILENCE = bytes(1024)
SPEECH = b"\x01\x00" * 512


def test_speech_endpoint_and_padding():
    detector = EndpointDetector("test")

    for _ in range(10):
        assert detector.feed(SILENCE, 0.0) == []

    for _ in range(3):
        assert detector.feed(SPEECH, 0.9) == []

    events = detector.feed(SPEECH, 0.9)
    assert [event.type for event in events] == ["speech_start"]
    assert events[0].session_id == "test"

    for _ in range(6):
        assert detector.feed(SPEECH, 0.9) == []

    for _ in range(18):
        assert detector.feed(SILENCE, 0.0) == []

    event, = detector.feed(SILENCE, 0.0)
    assert event.type == "speech_end"

    segment = event.segment
    assert segment.sr_hz == 16000
    assert segment.start_ms == 64
    assert segment.end_ms == 768
    assert segment.pcm16 == SILENCE * 8 + SPEECH * 10 + SILENCE * 4


def test_short_noise_and_pause():
    detector = EndpointDetector("test")

    for _ in range(3):
        assert detector.feed(SPEECH, 0.9) == []

    assert detector.feed(SILENCE, 0.0) == []

    for _ in range(4):
        events = detector.feed(SPEECH, 0.9)

    assert events[0].type == "speech_start"

    for _ in range(10):
        assert detector.feed(SILENCE, 0.0) == []

    assert detector.feed(SPEECH, 0.9) == []

    for _ in range(18):
        assert detector.feed(SILENCE, 0.0) == []

    assert detector.feed(SILENCE, 0.0)[0].type == "speech_end"


def test_reset_and_max_duration():
    detector = EndpointDetector("test", max_segment_ms=640)

    for _ in range(4):
        detector.feed(SPEECH, 0.9)

    detector.reset()

    for _ in range(20):
        assert detector.feed(SILENCE, 0.0) == []

    events = []

    for _ in range(12):
        events.extend(detector.feed(SPEECH, 0.9))

    assert [event.type for event in events] == ["speech_start", "speech_end"]
    assert len(events[-1].segment.pcm16) == 20 * 1024


def test_invalid_window():
    detector = EndpointDetector("test")

    with pytest.raises(VoiceRAGError) as exc:
        detector.feed(b"x", 0.9)

    assert exc.value.code == ErrorCode.BAD_AUDIO
