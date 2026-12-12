from collections.abc import Iterator

from voicerag.common.errors import ErrorCode, VoiceRAGError

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2


def iter_pcm_frames(pcm: bytes) -> Iterator[bytes]:
    if not pcm or len(pcm) % 2:
        raise VoiceRAGError(ErrorCode.BAD_AUDIO, "Invalid PCM16 audio")

    for offset in range(0, len(pcm), FRAME_BYTES):
        yield pcm[offset:offset + FRAME_BYTES]
