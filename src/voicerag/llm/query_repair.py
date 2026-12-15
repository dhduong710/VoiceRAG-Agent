"""TV4 Step 7: conservative, deterministic document retrieval query repair.

Development candidate, not a validated ASR correction model. No labels, clean
questions, model calls, fuzzy matching or confidence calibration. Only B2 uses
this entry point; the ordinary application router stays unchanged.
"""
from dataclasses import dataclass
import re

from voicerag.common.schemas import ChatMessage, PreparedQuery
from voicerag.llm.router import normalize

METHOD_ID = "tv4_exact_alias_v1"


@dataclass(frozen=True)
class Rule:
    rule_id: str
    alias: str
    target: str
    lecture: str
    context: str = ""


# Canonical terms are from the course lectures. Aliases are synthetic hypotheses,
# not observed or independently approved ASR confusions. No QA dataset was used.
RULES = (
    Rule("R01", "đờ rốp ao", "Dropout", "L5"),
    Rule("R02", "drop out", "Dropout", "L5"),
    Rule("R03", "over fitting", "Overfitting", "L5"),
    Rule("R04", "back propagation", "Backpropagation", "L1"),
    Rule("R05", "soft max", "Softmax", "L8"),
    Rule("R06", "auto encoder", "Autoencoder", "L12"),
    Rule("R07", "word to vec", "Word2Vec", "L11"),
    Rule("R08", "word two vec", "Word2Vec", "L11"),
    Rule("R09", "batch normalisation", "Batch Normalization", "L4"),
    Rule("R10", "gradient decent", "Gradient Descent", "L1"),
    Rule("R11", "resident", "ResNet", "L2", r"\b(?:skip connection|residual (?:block|connection|learning)|mạng phần dư)\b"),
)

_CONTEXT = re.compile(r"\b(?:theo|trong) (?:các )?(?:slide|lecture|tài liệu|giáo trình)\b|\b(?:deep learning|học sâu|neural|mạng|mô hình|thuật toán|hàm|trọng số|gradient|huấn luyện|training|layer|lớp|regularization|embedding|skip connection|residual|encoder|decoder)\b")
_QUESTION = re.compile(r"\b(?:là gì|tác dụng gì|hoạt động thế nào|dùng để làm gì)\b")
_DISTINCTIVE = frozenset({"R01", "R07", "R08"})
_EXCLUDE = re.compile(r"\b(?:dịch|phiên dịch|phát âm|đánh vần|chính tả|tiếng anh của|tên riêng|tên người|kênh truyền hình|tin tức|cư dân|người cư trú|bác sĩ nội trú|resident evil|bỏ học)\b")
_PATTERNS = tuple((rule, re.compile(r"(?<!\w)" + r"\s+".join(re.escape(t) for t in rule.alias.split()) + r"(?!\w)", re.IGNORECASE)) for rule in RULES)


@dataclass(frozen=True)
class RepairResult:
    prepared: PreparedQuery
    decision: str
    reason: str
    rule_ids: tuple[str, ...] = ()


def repair_detailed(transcript: str, history: list[ChatMessage], confidence_proxy: float | None = None) -> RepairResult:
    """Document-only experiment policy. Keep ambiguous/unsupported text unchanged.

    History and confidence are accepted for the TV6 contract but intentionally
    unused: no uncalibrated confidence thresholds or history rewrites in v1.
    """
    if not isinstance(transcript, str):
        raise TypeError("Expected text transcript")
    if not transcript.strip():
        return RepairResult(PreparedQuery(transcript, transcript, "clarify", "clarify"), "clarify", "empty_transcript")
    original = PreparedQuery(transcript, transcript, "document")
    normalized = normalize(transcript)
    if _EXCLUDE.search(normalized):
        return RepairResult(original, "keep", "excluded_or_no_context")
    matches = [(m.start(), m.end(), rule) for rule, pattern in _PATTERNS
               if (_CONTEXT.search(normalized) or rule.rule_id in _DISTINCTIVE and _QUESTION.search(normalized))
               and (not rule.context or re.search(rule.context, normalized))
               for m in pattern.finditer(transcript)]
    # Only one span per turn. Multiple hypotheses require human review; do not
    # silently make multiple edits or repeatedly rewrite a canonical term.
    if len(matches) != 1:
        return RepairResult(original, "keep", "no_exact_alias" if not matches else "multiple_matches")
    start, end, rule = matches[0]
    query = transcript[:start] + rule.target + transcript[end:]
    return RepairResult(PreparedQuery(transcript, query, "document"), "repair", "exact_alias:" + rule.rule_id, (rule.rule_id,))


def repair_query(transcript: str, history: list[ChatMessage], confidence_proxy: float | None = None) -> PreparedQuery:
    return repair_detailed(transcript, history, confidence_proxy).prepared
