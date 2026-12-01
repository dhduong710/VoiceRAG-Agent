"""Proposed W1 shared contracts; TV6 coordinates revisions before API freeze."""
from dataclasses import dataclass, field
from typing import Literal

Route = Literal["general", "document", "clarify"]
Action = Literal["answer", "clarify", "abstain"]

@dataclass
class SpeechSegment:
    pcm16: bytes
    sr_hz: int
    start_ms: int
    end_ms: int

@dataclass
class VADEvent:
    type: str
    session_id: str
    segment: SpeechSegment | None = None

@dataclass
class ASRResult:
    transcript: str
    language: str
    segments: list[dict] = field(default_factory=list)
    duration_ms: float = 0.0
    confidence_proxy: float | None = None
    status: str = "ok"

@dataclass
class Passage:
    chunk_id: str
    doc_id: str
    page: int
    text: str
    score: float

@dataclass
class PreparedQuery:
    transcript: str
    query: str
    route: Route
    action: Action = "answer"

@dataclass
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str
    status: Literal["completed", "interrupted"] = "completed"

@dataclass
class Answer:
    text: str
    citations: list[Passage] = field(default_factory=list)
    action: Action = "answer"

@dataclass
class AudioChunk:
    audio: bytes
    format: str
    sr_hz: int
    duration_ms: float
    response_id: str
    segment_id: str
    sequence: int
    text: str = ""
