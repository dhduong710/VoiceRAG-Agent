from collections.abc import Iterator
from voicerag.common.schemas import AudioChunk
from voicerag.agent.cancel import CancelToken

def synthesize(text: str, voice_id: str, response_id: str, cancel_token: CancelToken) -> Iterator[AudioChunk]:
    raise NotImplementedError("TV5: implement TTS and segment streaming")
