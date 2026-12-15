"""Explicit Document QA entry point. No retrieval, no implicit General fallback."""
from concurrent.futures import CancelledError
from dataclasses import dataclass
import json
from voicerag.agent.cancel import CancelToken
from voicerag.common.schemas import Answer, ChatMessage, Passage
from voicerag.llm.backend import GenerationResult, LocalLLMBackend
from voicerag.llm.grounding import abstain, parse_grounded_answer, validate_passages
from voicerag.llm.memory import ContextSelection, MemoryPolicy, select_context
from voicerag.llm.prompt_templates.document import DOCUMENT_V1


@dataclass(frozen=True)
class DocumentResult:
    answer: Answer
    reason: str
    generation: GenerationResult | None = None
    context: ContextSelection | None = None


def _check_cancel(token: CancelToken | None):
    if token is not None and token.cancelled:
        raise CancelledError('Document QA cancelled')


def build_document_prompt(query: str, evidence: dict[str, Passage]) -> list[dict[str, str]]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError('Question must not be empty')
    # Escaping literal angle brackets also prevents known chat special-token
    # spellings from appearing verbatim in this untrusted payload. Not a full
    # prompt-injection defense; semantic support is separately evaluated.
    data = json.dumps({'question': query, 'EVIDENCE': [
        {'id': key, 'text': p.text} for key, p in evidence.items()]}, ensure_ascii=False)
    data = data.replace('<', r'\u003c').replace('>', r'\u003e')
    return [{'role': 'system', 'content': DOCUMENT_V1}, {'role': 'user', 'content': data}]


def answer_document(query: str, history: list[ChatMessage], passages: list[Passage],
                    backend: LocalLLMBackend, policy: MemoryPolicy = MemoryPolicy(),
                    cancel_token: CancelToken | None = None, *, mark_interrupted: bool = False) -> DocumentResult:
    _check_cancel(cancel_token)
    evidence = validate_passages(passages)
    base = build_document_prompt(query, evidence)
    if not evidence:
        return DocumentResult(abstain(), 'no_evidence')
    # Preserve evidence and current question in full; if they do not fit,
    # report the error rather than silently truncate evidence or switch route.
    context = select_context(base, history,
                             lambda m: backend.count_prompt_tokens(m, cancel_token),
                             backend.config.max_tokens, policy, mark_interrupted=mark_interrupted)
    generation = backend.generate(context.messages, cancel_token=cancel_token)
    _check_cancel(cancel_token)
    if (type(generation.prompt_tokens) is not int or generation.prompt_tokens < 1
            or generation.prompt_tokens + backend.config.max_tokens > policy.context_size):
        raise ValueError('Actual document prompt token count unavailable or exceeds context budget')
    answer, reason = parse_grounded_answer(generation.text, evidence, generation.finish_reason)
    _check_cancel(cancel_token)
    return DocumentResult(answer, reason, generation, context)
