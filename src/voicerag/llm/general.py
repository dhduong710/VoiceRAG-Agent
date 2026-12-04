"""Standalone General Q&A, explicitly selected by the caller (not a router)."""
from voicerag.agent.cancel import CancelToken
from voicerag.llm.backend import GenerationResult, LocalLLMBackend
from voicerag.llm.prompts import build_general_prompt


def answer_general(query: str, backend: LocalLLMBackend,
                   profile: str = "general_v2",
                   cancel_token: CancelToken | None = None) -> GenerationResult:
    return backend.generate(build_general_prompt(query, profile), cancel_token=cancel_token)
