"""Conservative Vietnamese speech text preparation using only the standard library."""

from __future__ import annotations

import re
import unicodedata

# Expanding the meaning is more stable than relying on an engine's letter names.
_ABBREVIATIONS = {
    "AI": "trí tuệ nhân tạo",
    "GPU": "bộ xử lý đồ họa",
    "CPU": "bộ xử lý trung tâm",
    "LLM": "mô hình ngôn ngữ lớn",
    "RAG": "sinh câu trả lời có bổ sung truy xuất tài liệu",
    "ASR": "nhận dạng tiếng nói tự động",
    "TTS": "tổng hợp tiếng nói",
}
_DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")
_PROTECTED = re.compile(
    r"```[\s\S]*?```|`[^`\n]*`|\$\$[\s\S]*?\$\$|\$[^$\n]+\$"
    r"|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]"
    r"|https?://[^\s<>]+|www\.[^\s<>]+",
    re.IGNORECASE,
)
_NUMBER = r"[+-]?\d+(?:[.,]\d+)?"
_NUMBER_LEFT = r"(?<![\w.,/:+\-\u2212\u2010-\u2015])"
_PERCENT = re.compile(_NUMBER_LEFT + r"(?P<number>" + _NUMBER + r")\s*%(?!\w)")
_COUNT = re.compile(
    _NUMBER_LEFT + r"(?P<number>" + _NUMBER + r")\s+"
    r"(?P<unit>câu hỏi|người nghe|ký tự|câu|đoạn|lượt|mẫu|giây|phút|từ|người|tệp|trang)\b",
    re.IGNORECASE,
)
_EXPLICIT_CITATION = re.compile(
    r"\[(?:nguồn|source|citation|trích dẫn)\s*:?\s*[^\[\]\n]+\]",
    re.IGNORECASE,
)
_NUMERIC_CITATION = re.compile(r"\[[1-9]\d*\]")
_SOURCE_PREFIX = re.compile(
    r"(?:tài liệu|nguồn|tham khảo|trích dẫn|source|citation)\s*$", re.IGNORECASE
)
_MATH_CONTEXT = re.compile(
    r"(?:[=+*/^<>]|\b(?:vector|véc\s*tơ|mảng|ma trận|tập hợp|khoảng|chỉ số)\b)",
    re.IGNORECASE,
)
_ABBREVIATION_ENDINGS = {
    "ts.",
    "ths.",
    "pgs.",
    "gs.",
    "tp.",
    "mr.",
    "mrs.",
    "dr.",
    "v.v.",
}


def _under_thousand(value: int, *, full: bool = False) -> str:
    hundreds, rest = divmod(value, 100)
    parts: list[str] = []
    if hundreds or full:
        parts.extend((_DIGITS[hundreds], "trăm"))
        if 0 < rest < 10:
            parts.append("lẻ")
    tens, units = divmod(rest, 10)
    if tens == 1:
        parts.append("mười")
    elif tens > 1:
        parts.extend((_DIGITS[tens], "mươi"))
    if units:
        if units == 1 and tens > 1:
            parts.append("mốt")
        elif units == 5 and tens:
            parts.append("lăm")
        else:
            parts.append(_DIGITS[units])
    return " ".join(parts)


def _integer_words(value: int) -> str:
    if value == 0:
        return _DIGITS[0]
    parts: list[str] = []
    for divisor, name in ((1_000_000, "triệu"), (1_000, "nghìn"), (1, "")):
        group, value = divmod(value, divisor)
        if group:
            words = _under_thousand(group, full=bool(parts) and group < 100)
            parts.append((words + " " + name).strip())
    return " ".join(parts)


def _spoken_number(raw: str) -> str | None:
    """Return None when a numeric spelling could be an identifier/grouped number."""
    sign = ""
    unsigned = raw
    if unsigned[0] in "+-":
        sign = "âm " if unsigned[0] == "-" else "dương "
        unsigned = unsigned[1:]
    pieces = re.split(r"[.,]", unsigned)
    integer = pieces[0]
    if len(integer) > 1 and integer.startswith("0"):
        return None
    # Bound spoken output and avoid treating three-digit grouping as a decimal.
    if len(integer) > 9:
        return None
    if len(pieces) == 2 and len(pieces[1]) == 3 and integer != "0":
        return None
    result = _integer_words(int(integer))
    if len(pieces) == 2:
        result += " phẩy " + " ".join(_DIGITS[int(digit)] for digit in pieces[1])
    return sign + result


def _strip_citations(text: str) -> str:
    text = _EXPLICIT_CITATION.sub("", text)

    def replace_numeric(match: re.Match[str]) -> str:
        prefix = text[: match.start()]
        suffix = text[match.end() :]
        if _SOURCE_PREFIX.search(prefix):
            return ""
        # A bare [1] is ambiguous. Only recognize the trailing-prose convention;
        # lists, intervals, equations and a standalone [1] remain untouched.
        clause = re.split(r"[.!?;\n]", prefix)[-1]
        trailing = not suffix.strip() or bool(re.match(r"\s*[.!?](?:\s|$)", suffix))
        has_prose = len(re.findall(r"[^\W\d_]+", clause, flags=re.UNICODE)) >= 2
        separated = bool(prefix) and prefix[-1].isspace()
        if trailing and has_prose and separated and not _MATH_CONTEXT.search(clause):
            return ""
        return match.group(0)

    return _NUMERIC_CITATION.sub(replace_numeric, text)


def normalize_text(
    text: str,
    *,
    expand_numbers: bool = True,
    expand_abbreviations: bool = True,
    strip_citations: bool = True,
) -> str:
    """Prepare prose for Vietnamese TTS without guessing arbitrary numeric meaning.

    URLs, delimited code and delimited math are preserved. Only documented
    citation conventions and a small set of numeric/abbreviation contexts are
    transformed. Empty/whitespace input becomes an empty string. Non-str input
    raises TypeError; callers decide whether empty speech is an application error.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = unicodedata.normalize("NFC", text)
    protected: list[str] = []
    marker = "\ue000"
    while marker in text:
        marker += "\ue000"

    def protect(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return f"{marker}{len(protected) - 1}\ue001"

    text = _PROTECTED.sub(protect, text)
    # Only unambiguous presentation syntax; mathematical '-' and '*' stay intact.
    text = re.sub(r"(?m)^\s{0,3}#{1,6}[ \t]+", "", text)
    text = re.sub(r"(?<![\w*])\*\*(?=\S)([^*\n]+?)(?<=\S)\*\*(?![\w*])", r"\1", text)
    if strip_citations:
        text = _strip_citations(text)
    if expand_numbers:

        def replace_percent(match: re.Match[str]) -> str:
            words = _spoken_number(match.group("number"))
            return words + " phần trăm" if words is not None else match.group(0)

        def replace_count(match: re.Match[str]) -> str:
            words = _spoken_number(match.group("number"))
            return words + " " + match.group("unit") if words is not None else match.group(0)

        text = _PERCENT.sub(replace_percent, text)
        text = _COUNT.sub(replace_count, text)
    if expand_abbreviations:
        pattern = r"(?<!\w)(?:" + "|".join(_ABBREVIATIONS) + r")(?!\w|[-.]\d)"
        text = re.sub(pattern, lambda match: _ABBREVIATIONS[match.group(0)], text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r" +([,.;:!?])", r"\1", text)
    for index, value in enumerate(protected):
        text = text.replace(f"{marker}{index}\ue001", value)
    return text


def _sentence_end(token: str) -> bool:
    bare = token.rstrip("\"'”’)]}")
    return bool(re.search(r"[.!?]$", bare)) and bare.lower() not in _ABBREVIATION_ENDINGS


def split_text(text: str, max_chars: int = 350) -> list[str]:
    """Split at word boundaries, preferring completed sentences when a cut is needed.

    Whitespace between tokens becomes one space. Joining returned chunks with a
    space reproduces that whitespace-normalized input exactly. No word, URL,
    decimal or identifier is cut into characters. A single token longer than
    max_chars raises ValueError rather than silently violating the length limit.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    words = text.split()
    if any(len(word) > max_chars for word in words):
        raise ValueError(
            "a single token exceeds max_chars; shorten the input or increase the limit"
        )
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start
        length = 0
        sentence_end: int | None = None
        pause_end: int | None = None
        while end < len(words):
            added = len(words[end]) + (1 if end > start else 0)
            if length + added > max_chars:
                break
            length += added
            if _sentence_end(words[end]):
                sentence_end = end + 1
            elif words[end].endswith((",", ";", ":")):
                pause_end = end + 1
            end += 1
        if end < len(words):
            end = sentence_end or pause_end or end
        chunks.append(" ".join(words[start:end]))
        start = end
    return chunks


def split_sentences(text: str, max_chars: int = 350) -> list[str]:
    """Chia văn bản đã chuẩn hóa thành từng câu để tạo và phát lần lượt.

    Câu kết thúc bằng ``.``, ``!`` hoặc ``?`` (trừ viết tắt đã biết). Câu nào dài hơn
    ``max_chars`` được chia tiếp bằng ``split_text`` nên không mất từ nào.
    """
    sentences: list[str] = []
    current: list[str] = []
    for word in text.split():
        current.append(word)
        if _sentence_end(word):
            sentences.append(" ".join(current))
            current = []
    if current:
        sentences.append(" ".join(current))
    return [chunk for sentence in sentences for chunk in split_text(sentence, max_chars)]
