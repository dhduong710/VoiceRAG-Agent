"""Structural citation validation, NOT a semantic entailment verifier."""
import json
from voicerag.common.schemas import Answer, Passage

ABSTAIN_TEXT = 'Mình chưa có đủ thông tin trong tài liệu để trả lời câu hỏi này.'


def abstain() -> Answer:
    return Answer(text=ABSTAIN_TEXT, citations=[], action='abstain')


def validate_passages(passages: list[Passage]) -> dict[str, Passage]:
    result = {}
    seen = set()
    for i, p in enumerate(passages, 1):
        if (not isinstance(p, Passage) or not isinstance(p.chunk_id, str)
                or not p.chunk_id.strip() or p.chunk_id in seen
                or not isinstance(p.doc_id, str) or not p.doc_id.strip()
                or type(p.page) is not int or p.page < 1
                or not isinstance(p.text, str) or not p.text.strip()):
            raise ValueError('Invalid or duplicate retrieved passage')
        seen.add(p.chunk_id)
        result[f'E{i}'] = p
    return result


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON field')
        result[key] = value
    return result


def parse_grounded_answer(raw: str, evidence: dict[str, Passage],
                          finish_reason: str | None) -> tuple[Answer, str]:
    """Fail closed on malformed/truncated replies or invented IDs; never repair JSON."""
    if finish_reason != 'stop':
        return abstain(), 'incomplete_generation'
    try:
        value = json.loads(raw, object_pairs_hook=_unique_keys)
        if not isinstance(value, dict) or set(value) != {'action', 'answer', 'citations'}:
            raise ValueError('Invalid schema')
        action, text, ids = value['action'], value['answer'], value['citations']
        if not isinstance(text, str) or not text.strip() or not isinstance(ids, list):
            raise ValueError('Invalid answer or citations')
        if action == 'abstain' and not ids:
            return abstain(), 'model_abstain'
        if action != 'answer' or not ids or any(not isinstance(i, str) for i in ids):
            raise ValueError('Invalid action or empty citations')
        if len(set(ids)) != len(ids) or any(i not in evidence for i in ids):
            return abstain(), 'invalid_citations'
        return Answer(text=text.strip(), citations=[evidence[i] for i in ids], action='answer'), 'accepted_structure'
    except (ValueError, TypeError):
        return abstain(), 'invalid_json_or_schema'
