"""Multi-turn General QA, no database writes or global conversation state."""
from voicerag.llm.backend import LocalLLMBackend, GenerationResult
from voicerag.llm.memory import MemoryPolicy, ContextSelection, build_context
from voicerag.llm.prompts import DEFAULT_PROFILE
from voicerag.common.schemas import ChatMessage
from voicerag.agent.cancel import CancelToken
from dataclasses import dataclass

@dataclass(frozen=True)
class ConversationResult:
    generation: GenerationResult
    context: ContextSelection


def answer_conversation(query: str, history: list[ChatMessage], backend: LocalLLMBackend,
                        policy: MemoryPolicy = MemoryPolicy(), profile: str = DEFAULT_PROFILE,
                        cancel_token: CancelToken | None = None, *, mark_interrupted: bool = False) -> ConversationResult:
    selection = build_context(query, history,
                              lambda messages: backend.count_prompt_tokens(messages, cancel_token),
                              backend.config.max_tokens, policy, profile, mark_interrupted=mark_interrupted)
    generation = backend.generate(selection.messages, cancel_token=cancel_token)
    # The estimated template count is verified against actual server usage for safety.
    if (generation.prompt_tokens is None or generation.prompt_tokens + backend.config.max_tokens
            > policy.context_size):
        raise ValueError('Actual prompt token count unavailable or exceeds context budget')
    return ConversationResult(generation, selection)
