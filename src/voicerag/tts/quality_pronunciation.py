"""Opt-in speech-only lexical expansion. Never mutate display/history text."""
import re
from .normalize import _PROTECTED, _spoken_number

# Vietnamese expansions avoid guessing the English phonetics of arbitrary words.
_TERMS = {
    "CNN": "xê en en",
    "RNN": "e rờ en en",
    "LSTM": "e lờ ét tê em",
    "GRU": "giê e rờ u",
    "SGD": "hạ gradient ngẫu nhiên",
    "ReLU": "rê lu",
    "VAE": "bộ tự mã hóa biến phân",
    "GAN": "mạng đối sinh",
    "NLP": "xử lý ngôn ngữ tự nhiên",
    "Deep Learning": "học sâu",
    "zero padding": "đệm số không",
    "convolution": "phép tích chập",
    "vanishing gradient": "gradient tiêu biến",
    "overfitting": "quá khớp",
    "autoencoder": "bộ tự mã hóa",
    "forget gate": "cổng quên",
    "output gate": "cổng đầu ra",
    "feature map": "bản đồ đặc trưng",
}
# Do not modify a fragment of an identifier, URL, math block, or code.
_TERM = re.compile(r"(?<![\w./-])(?:" + "|".join(
    re.escape(k) for k in sorted(_TERMS, key=len, reverse=True)
) + r")(?![\w/-]|\.\w)")
_CASE_INSENSITIVE = {k.casefold(): v for k,v in _TERMS.items() if " " in k or k in ("convolution","overfitting","autoencoder")}
_PROSE = re.compile(r"(?<![\w./-])(?:" + "|".join(re.escape(k) for k in sorted(_CASE_INSENSITIVE,key=len,reverse=True)) + r")(?![\w/-]|\.\w)",re.I)
_DIM = re.compile(r"(?<![\w./+-])([1-9]\d{0,2})\s*[x×]\s*([1-9]\d{0,2})(?![\w/+-]|\.\w)")
# Only explicitly named technical numeric parameters; no broad number rewrite.
_PARAM = re.compile(r"(?<![\w/-])(kernel|stride|padding|batch size)\s*(?:=\s*)?([0-9]{1,3})(?![\w/×x+-]|[.,]\d)",re.I)
_PARAM_NAMES = {"kernel":"kích thước bộ lọc","stride":"bước trượt","padding":"độ rộng đệm","batch size":"kích thước lô"}

def _expand(segment):
    segment = _DIM.sub(lambda m: f"{_spoken_number(m[1])} nhân {_spoken_number(m[2])}",segment)
    segment = _PARAM.sub(lambda m: f"{_PARAM_NAMES[m[1].lower()]} {_spoken_number(m[2]) or m[2]}",segment)
    segment = _PROSE.sub(lambda m: _CASE_INSENSITIVE[m[0].casefold()], segment)
    return _TERM.sub(lambda m: _TERMS[m[0]],segment)

def prepare_speech(text: str) -> str:
    """Transform safe prose only; preserve original source and delimiters.
    Leave CNN unchanged in a segment discussing the news network.
    """
    if not isinstance(text,str):
        raise TypeError("text must be str")
    out=[]; start=0
    for match in _PROTECTED.finditer(text):
        out.append(_expand_context(text[start:match.start()]))
        out.append(match[0])
        start=match.end()
    out.append(_expand_context(text[start:]))
    return "".join(out)

def _expand_context(segment):
    # Avoid domain expansions when the sentence explicitly discusses news.
    if re.search(r"kênh|truyền hình|tin tức|Cable News Network",segment,re.I):
        return segment
    return _expand(segment)
