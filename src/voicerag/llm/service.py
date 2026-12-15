"""TV4 public boundary. TV6 supplies explicit route and committed history."""
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from voicerag.common.schemas import ChatMessage, PreparedQuery, Passage, Answer, Route
from voicerag.agent.cancel import CancelToken
from voicerag.llm.backend import LLMConfig, LocalLLMBackend
from voicerag.llm.conversation import answer_conversation
from voicerag.llm.document import answer_document
from voicerag.llm.grounding import abstain, validate_passages
from voicerag.llm.guards import interrupted_recall, seed_conflict, is_question_echo
from voicerag.llm.memory import MemoryPolicy
from voicerag.llm.router import route_query, retrieval_query, clarification


@dataclass(frozen=True)
class ServiceResult:
    answer: Answer
    reason: str


def prepare_query(transcript: str, history: list[ChatMessage], confidence_proxy: float | None = None) -> PreparedQuery:
    """Preserve transcript; confidence proxy intentionally unused until Step 7."""
    if not isinstance(transcript, str): raise TypeError('Expected text transcript')
    route = route_query(transcript, history)
    return PreparedQuery(transcript, retrieval_query(transcript, history, route), route,
                         'clarify' if route == 'clarify' else 'answer')


def _cancel(token):
    if token is not None and token.cancelled: raise CancelledError('QA cancelled')


def respond_detailed(query: str, history: list[ChatMessage], passages: list[Passage],
                     cancel_token: CancelToken, *, route: Route,
                     backend: LocalLLMBackend | None = None,
                     policy: MemoryPolicy = MemoryPolicy()) -> ServiceResult:
    """Diagnostic entry point. No retrieval, writes, or silent route fallback."""
    _cancel(cancel_token)
    if route not in ('general', 'document', 'clarify'): raise ValueError('Explicit route required')
    if not isinstance(query, str): raise TypeError('Expected query string')
    if route != 'document' and passages: raise ValueError('Non-document route must not carry passages')
    if route == 'clarify':
        result = ServiceResult(Answer(clarification(query), action='clarify'), 'router_clarify')
    elif not query.strip():
        raise ValueError('Empty query must use clarify route')
    elif route == 'general' and (recalled := interrupted_recall(query, history)) is not None:
        result = ServiceResult(recalled, 'interrupted_recall_guard')
    elif route == 'document' and not validate_passages(passages):
        result = ServiceResult(abstain(), 'no_evidence')
    elif route == 'document' and seed_conflict(query, passages):
        result = ServiceResult(Answer('Tài liệu ghi các giá trị seed mâu thuẫn cho cùng thí nghiệm. Mình chưa thể xác định giá trị đúng.', action='abstain'), 'scoped_seed_conflict')
    else:
        if backend is None:
            backend = LocalLLMBackend(LLMConfig.from_yaml(Path('configs/llm.yaml')))
        if route == 'document':
            r = answer_document(query, history, passages, backend, policy, cancel_token,
                                mark_interrupted=True)
            result = ServiceResult(r.answer, r.reason)
        else:
            r = answer_conversation(query, history, backend, policy, cancel_token=cancel_token,
                                    mark_interrupted=True)
            if r.generation.finish_reason != 'stop':
                result = ServiceResult(Answer('Mình chưa tạo được câu trả lời hoàn chỉnh. Bạn thử hỏi lại nhé.', action='abstain'), 'incomplete_generation')
            else:
                result = ServiceResult(Answer(r.generation.text), 'general_generated')
        if result.answer.action == 'answer' and is_question_echo(query, result.answer.text):
            result = ServiceResult(Answer('Mình chưa tạo được câu trả lời phù hợp.', action='abstain'), 'question_echo')
    _cancel(cancel_token)
    return result


def respond(query: str, history: list[ChatMessage], passages: list[Passage],
            cancel_token: CancelToken, *, route: Route,
            backend: LocalLLMBackend | None = None) -> Answer:
    """Route is intentionally required: empty passages never imply General QA."""
    return respond_detailed(query, history, passages, cancel_token, route=route, backend=backend).answer


def respond_prepared(prepared: PreparedQuery, history: list[ChatMessage], passages: list[Passage],
                     cancel_token: CancelToken, *, backend: LocalLLMBackend | None = None) -> Answer:
    """Pass prepared.query to TV3; answer the original transcript, not the prefix."""
    if (prepared.route == 'clarify') != (prepared.action == 'clarify'):
        raise ValueError('Inconsistent prepared action and route')
    return respond(prepared.transcript, history, passages, cancel_token, route=prepared.route, backend=backend)
