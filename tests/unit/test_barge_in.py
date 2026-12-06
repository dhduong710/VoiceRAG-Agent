import pytest

from voicerag.audio.barge_in import BargeInDetector
from voicerag.common.errors import ErrorCode, VoiceRAGError


def test_sustained_speech_triggers_once():
    detector = BargeInDetector()
    assert [detector.feed(0.9, True) for _ in range(10)] == [False] * 9 + [True]
    assert not detector.feed(0.9, True)
    assert not detector.feed(0.0, True)
    assert not detector.feed(0.9, True)


def test_short_noise_and_silence():
    detector = BargeInDetector()

    for _ in range(9):
        assert not detector.feed(0.9, True)

    assert not detector.feed(0.0, True)

    for _ in range(9):
        assert not detector.feed(0.9, True)

    assert detector.feed(0.9, True)


def test_playback_and_reset():
    detector = BargeInDetector()

    for _ in range(20):
        assert not detector.feed(0.9, False)

    for _ in range(10):
        detector.feed(0.9, True)

    assert not detector.feed(0.9, False)
    assert [detector.feed(0.9, True) for _ in range(10)] == [False] * 9 + [True]

    detector.reset()
    assert not detector.feed(0.9, True)


def test_invalid_probability():
    detector = BargeInDetector()

    with pytest.raises(VoiceRAGError) as exc:
        detector.feed(1.1, True)

    assert exc.value.code == ErrorCode.BAD_AUDIO
