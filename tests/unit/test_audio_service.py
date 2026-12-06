import pytest

from voicerag.audio import service
from voicerag.common.errors import ErrorCode, VoiceRAGError

SPEECH = b"\x01\x00" * 512
SILENCE = bytes(1024)


class FakeVAD:
    def probability(self, pcm):
        return 0.9 if any(pcm) else 0.0

    def reset(self):
        pass


@pytest.fixture(autouse=True)
def mock_vad(monkeypatch):
    monkeypatch.setattr(service, "SileroVAD", FakeVAD)

    yield

    for session_id in ("a", "b"):
        service.reset_session(session_id)


def send(pcm, count, session_id="a"):
    events = []

    for _ in range(count):
        events.extend(service.feed(pcm, 16000, session_id))

    return events


def test_complete_speech_segment():
    assert send(SILENCE, 10) == []

    events = send(SPEECH, 10)
    assert [event.type for event in events] == ["speech_start"]

    event, = send(SILENCE, 19)
    assert event.type == "speech_end"
    assert event.segment.sr_hz == 16000
    assert event.segment.pcm16 == SILENCE * 8 + SPEECH * 10 + SILENCE * 4


def test_frame_buffering():
    pcm = SPEECH * 10
    events = []

    for offset in range(0, len(pcm), 640):
        events.extend(
            service.feed(pcm[offset:offset + 640], 16000, "a")
        )

    assert [event.type for event in events] == ["speech_start"]


def test_session_isolation():
    assert send(SPEECH, 2, "a") == []
    assert send(SPEECH, 2, "b") == []

    assert send(SPEECH, 2, "a")[0].type == "speech_start"
    assert send(SILENCE, 20, "b") == []


def test_barge_in():
    service.set_playback("a", True)

    assert send(SILENCE, 10) == []
    assert send(SPEECH, 9) == []

    events = send(SPEECH, 1)
    assert [event.type for event in events] == [
        "barge_in", "speech_start"
    ]

    service.set_playback("a", False)

    assert send(SPEECH, 5) == []

    event, = send(SILENCE, 19)
    assert event.type == "speech_end"
    assert event.segment.pcm16 == SILENCE * 8 + SPEECH * 15 + SILENCE * 4


def test_playback_without_interruption():
    service.set_playback("a", True)

    assert send(SPEECH, 9) == []

    service.set_playback("a", False)

    assert send(SILENCE, 20) == []


def test_reset_session():
    send(SPEECH, 4)
    service.reset_session("a")

    assert send(SILENCE, 20) == []


def test_invalid_sample_rate():
    with pytest.raises(VoiceRAGError) as exc:
        service.feed(SPEECH, 48000, "a")

    assert exc.value.code == ErrorCode.BAD_AUDIO
