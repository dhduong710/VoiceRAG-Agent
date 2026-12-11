"""Wire the selected module entry points without modifying their implementations."""
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Callable

from voicerag.common.schemas import Answer

MODES = ("mock", "pilot", "real")
ASR_BACKENDS = ("mock", "real")
DOCUMENTS_PENDING = ("Phần hỏi đáp theo tài liệu môn học đang được hoàn thiện. "
                     "Bạn có thể hỏi các câu hỏi chung trong lúc chờ nhé.")


@dataclass(frozen=True)
class Services:
    feed: Callable
    transcribe: Callable
    retrieve: Callable
    prepare_query: Callable
    respond_prepared: Callable
    synthesize: Callable
    repair_query: Callable | None = None
    asr: object | None = None  # RealASR when TV2 Whisper is used; exposes warm-up status


def _real_asr(asr_config, asr):
    from voicerag.agent.asr_adapter import RealASR

    return asr or RealASR(asr_config)


def without_documents(services: Services) -> Services:
    """Answer document questions with a notice until TV3 hands over retrieval.

    Used by the public demo, where the fixture lecture passages must not pose
    as real course material. General questions still reach the LLM.
    """
    respond = services.respond_prepared

    def respond_prepared(prepared, history, passages, cancel_token):
        if prepared.route == "document":
            return Answer(DOCUMENTS_PENDING, action="abstain")
        return respond(prepared, history, passages, cancel_token)

    return replace(services, retrieve=lambda query, top_k: [], respond_prepared=respond_prepared)


def load_services(mode: str, *, llm_config: Path = Path("configs/llm.yaml"),
                  llm_url: str | None = None, asr_backend: str = "mock",
                  asr_config: Path | None = None, asr=None, documents: bool = True) -> Services:
    services = _load_services(mode, llm_config=llm_config, llm_url=llm_url,
                              asr_backend=asr_backend, asr_config=asr_config, asr=asr)
    return services if documents else without_documents(services)


def _load_services(mode: str, *, llm_config: Path, llm_url: str | None, asr_backend: str,
                   asr_config: Path | None, asr) -> Services:
    """Select module entry points.

    ``asr_backend="real"`` replaces the fixed mock transcript with TV2 Whisper in
    mock and pilot modes. Until TV1 hands over VAD, real ASR receives speech from
    the TV6 energy gate. Real mode always uses TV2 ASR.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown service mode: {mode}")
    if asr_backend not in ASR_BACKENDS:
        raise ValueError(f"Unknown ASR backend: {asr_backend}")
    real_asr = None
    if mode in {"mock", "pilot"}:
        from voicerag.agent.mock import MockServices

        demo = MockServices()
        feed, transcribe = demo.feed, demo.transcribe
        if asr_backend == "real":
            from voicerag.agent.speech_gate import EnergySpeechGate

            real_asr = _real_asr(asr_config, asr)
            feed, transcribe = EnergySpeechGate().feed, real_asr.transcribe
    if mode == "mock":
        return Services(feed, transcribe, demo.retrieve, demo.prepare_query,
                        demo.respond_prepared, demo.synthesize, repair_query=demo.prepare_query,
                        asr=real_asr)

    from voicerag.llm.backend import LLMConfig, LocalLLMBackend
    from voicerag.llm.service import prepare_query, respond_prepared
    from voicerag.tts.service import synthesize

    config = LLMConfig.from_yaml(llm_config)
    if llm_url is not None:
        config = replace(config, base_url=llm_url)
    qa = partial(respond_prepared, backend=LocalLLMBackend(config))
    if mode == "pilot":
        # TV4/TV5 inference with fixture input transcript and passages.
        return Services(feed, transcribe, demo.retrieve, prepare_query, qa, synthesize, asr=real_asr)

    from voicerag.audio.service import feed
    from voicerag.rag.service import retrieve

    real_asr = _real_asr(asr_config, asr)
    return Services(feed, real_asr.transcribe, retrieve, prepare_query, qa, synthesize, asr=real_asr)
