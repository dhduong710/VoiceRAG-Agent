from voicerag.common.schemas import ChatMessage, PreparedQuery, Passage, Answer
from voicerag.agent.cancel import CancelToken

def prepare_query(transcript: str, history: list[ChatMessage], confidence_proxy: float | None = None) -> PreparedQuery:
    raise NotImplementedError("TV4: implement routing and query repair")

def respond(query: str, history: list[ChatMessage], passages: list[Passage], cancel_token: CancelToken) -> Answer:
    raise NotImplementedError("TV4: implement answer generation")
