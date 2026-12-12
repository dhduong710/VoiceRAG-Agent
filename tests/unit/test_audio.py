import struct

import pytest

from voicerag.audio.preprocess import PCMBuffer, clipping_ratio, normalize_pcm16
from voicerag.common.errors import ErrorCode, VoiceRAGError


def test_normalize_pcm16():
    pcm = struct.pack("<2h", -1000, 1000)
    assert normalize_pcm16(pcm, 16000) == pcm

    stereo = struct.pack("<4h", 1000, 3000, -1000, -3000)
    assert normalize_pcm16(stereo, 16000, 2) == struct.pack("<2h", 2000, -2000)

    assert len(normalize_pcm16(bytes(96000), 48000)) == 32000


@pytest.mark.parametrize("pcm,rate,channels", [
    (b"", 16000, 1),
    (b"x", 16000, 1),
    (b"xx", 0, 1),
    (b"xx", 16000, 2),
    (b"xx", 16000, 0),
])
def test_invalid_pcm(pcm, rate, channels):
    with pytest.raises(VoiceRAGError) as exc:
        normalize_pcm16(pcm, rate, channels)

    assert exc.value.code == ErrorCode.BAD_AUDIO


def test_clipping_ratio():
    pcm = struct.pack("<4h", -32768, 32767, 0, 100)
    assert clipping_ratio(pcm) == 0.5
    assert clipping_ratio(bytes(640)) == 0.0


def test_buffer():
    buffer = PCMBuffer()
    pcm = bytes(range(256)) * 20
    windows = []

    for i in range(0, len(pcm), 640):
        windows.extend(buffer.feed(pcm[i:i + 640]))

    assert len(windows) == 5
    assert all(len(window) == 1024 for window in windows)
    assert b"".join(windows) == pcm

    assert buffer.feed(bytes(640)) == []
    buffer.reset()
    assert buffer.feed(bytes(640)) == []

    with pytest.raises(VoiceRAGError):
        buffer.feed(b"x")
