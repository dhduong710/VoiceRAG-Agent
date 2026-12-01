from voicerag.common.schemas import VADEvent

def feed(pcm_frame: bytes, sample_rate: int, session_id: str) -> list[VADEvent]:
    raise NotImplementedError("TV1: implement audio buffering and VAD")
