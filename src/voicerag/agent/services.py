"""Wire the selected module entry points without modifying their implementations."""
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Callable


MODES = ("mock", "pilot", "real")


@dataclass(frozen=True)
class Services:
    feed: Callable
    transcribe: Callable
    retrieve: Callable
    prepare_query: Callable
    respond_prepared: Callable
    synthesize: Callable
    repair_query: Callable | None = None


def load_services(mode: str, *, llm_config: Path = Path("configs/llm.yaml"),
                  llm_url: str | None = None) -> Services:
    if mode not in MODES:
        raise ValueError(f"Unknown service mode: {mode}")
    if mode in {"mock", "pilot"}:
        from voicerag.agent.mock import MockServices

        demo = MockServices()
    if mode == "mock":
        return Services(demo.feed, demo.transcribe, demo.retrieve, demo.prepare_query,
                        demo.respond_prepared, demo.synthesize, repair_query=demo.prepare_query)

    from voicerag.llm.backend import LLMConfig, LocalLLMBackend
    from voicerag.llm.service import prepare_query, respond_prepared
    from voicerag.tts.service import synthesize

    config = LLMConfig.from_yaml(llm_config)
    if llm_url is not None:
        config = replace(config, base_url=llm_url)
    qa = partial(respond_prepared, backend=LocalLLMBackend(config))
    if mode == "pilot":
        # TV4/TV5 inference with fixture input transcript and passages.
        return Services(demo.feed, demo.transcribe, demo.retrieve, prepare_query, qa, synthesize)

    from voicerag.asr.service import transcribe
    from voicerag.audio.service import feed
    from voicerag.rag.service import retrieve

    return Services(feed, transcribe, retrieve, prepare_query, qa, synthesize)
