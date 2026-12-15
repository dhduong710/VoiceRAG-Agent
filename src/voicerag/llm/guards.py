"""Narrow deterministic safeguards; not a general semantic verifier."""
import re
from voicerag.common.schemas import Answer, ChatMessage, Passage
from voicerag.llm.router import normalize, RECALL


def is_question_echo(query: str, answer: str) -> bool:
    def key(text):
        return re.sub(r'[^\w\s]', '', normalize(text)).strip()
    return bool(key(query)) and key(query) == key(answer)


def interrupted_recall(query: str, history: list[ChatMessage]) -> Answer | None:
    """For explicit playback-recall questions, never ask the model to guess.

    Caller must supply only committed, ACK-confirmed text. This is not audio replay.
    """
    if not RECALL.search(normalize(query)) or not history:
        return None
    latest = history[-1]
    if latest.role != 'assistant' or latest.status != 'interrupted':
        return None
    if not latest.content.strip():
        return Answer('Chưa có nội dung trả lời nào được xác nhận đã phát.', action='abstain')
    return Answer('Phần đã phát được xác nhận là: ' + latest.content.strip() +
                  ' Mình không thể xác nhận nội dung khác của lượt đã bị ngắt.', action='abstain')


# Explicit single experiment identifier, integer seed, affirmative unqualified sentence.
# Do not generalize to versioned, conditional or cross-document claims.
_QUERY = re.compile(r'^(?:theo tài liệu,?\s*)?seed của (?:cùng )?thí nghiệm ([\w-]+) (?:là )?bao nhiêu\??$')
_FACT = re.compile(r'^thí nghiệm ([\w-]+) (?:sử dụng|dùng|có) (?:random )?seed (\d+)[.!]?\s*(?:không có thông tin phiên bản\.)?$')


def seed_conflict(query: str, passages: list[Passage]) -> bool:
    q = _QUERY.fullmatch(normalize(query))
    if q is None: return False
    groups: dict[str, set[int]] = {}
    for passage in passages:
        match = _FACT.fullmatch(normalize(passage.text))
        if match and match[1] == q[1]:
            groups.setdefault(passage.doc_id, set()).add(int(match[2]))
    return any(len(values) > 1 for values in groups.values())
