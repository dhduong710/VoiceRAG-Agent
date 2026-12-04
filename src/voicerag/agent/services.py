"""Load the module owners' public entry points or deterministic demo services."""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Services:
    feed: Callable
    transcribe: Callable
    retrieve: Callable
    prepare_query: Callable
    respond: Callable
    synthesize: Callable


def load_services(mode: str) -> Services:
    if mode == "mock":
        from voicerag.agent.mock import MockServices

        demo = MockServices()
        return Services(demo.feed, demo.transcribe, demo.retrieve, demo.prepare_query,
                        demo.respond, demo.synthesize)
    if mode == "real":
        from voicerag.asr.service import transcribe
        from voicerag.audio.service import feed
        from voicerag.llm.service import prepare_query, respond
        from voicerag.rag.service import retrieve
        from voicerag.tts.service import synthesize

        return Services(feed, transcribe, retrieve, prepare_query, respond, synthesize)
    raise ValueError(f"Unknown service mode: {mode}")
