"""Conservative deterministic routing pilot, not ASR correction or a classifier."""
import re
import unicodedata
from voicerag.common.schemas import ChatMessage, Route


def normalize(text: str) -> str:
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())

DOC = re.compile(r'\b(?:theo (?:các )?(?:slide|lecture|tài liệu|giáo trình)|trong (?:slide|lecture|tài liệu|giáo trình)|slide\s*l?\d+|lecture\s*l?\d+)\b')
GENERAL = re.compile(r'\b(?:kênh (?:truyền hình|tin tức)|cable news network|tin tức cnn|bầu trời|thời tiết|xin chào|chào bạn|cảm ơn|tên người|tên riêng)')
DOMAIN = re.compile(r'\b(?:deep learning|học sâu|mạng (?:neural|nơ[- ]?ron|tích chập|hồi tiếp)|convolution(?:al)?|filter|resnet|lstm|gru|rnn|relu|sigmoid|softmax|sgd|optimizer|gradient|backpropagation|dropout|overfitting|batch normalization|attention(?: mechanism)?|word2vec|skip[- ]gram|autoencoder|vae|gan|pooling|encoder|decoder|transformer|learning rate)\b')
AMBIGUOUS = re.compile(r'\b(?:cnn|adam)\b')
FOLLOW = re.compile(r'^(?:nó\b|chúng\b|mô hình (?:đó|này)\b|thuật toán (?:đó|này)\b|cái (?:đó|này)\b|(?:hãy )?giải thích (?:lại|thêm|rõ|kỹ|kĩ)\b|(?:cho |lấy )?ví dụ\b|cổng quên\b|(?:ưu điểm|nhược điểm) (?:đầu tiên|thứ)\b|(?:so sánh|còn) (?:nó|cái đó)\b)')
CONFIRM = re.compile(r'^(?:đúng|đúng rồi|ừ|vâng|không|không phải|ok|ý đó)[.!? ]*$')
RECALL = re.compile(r'^(?:bạn|agent|trợ lý) (?:vừa|đã vừa) (?:đọc|nói|phát|trả lời)\b')


def last_user(history: list[ChatMessage]) -> str:
    return next((m.content for m in reversed(history[-12:]) if m.role == 'user' and m.status == 'completed' and m.content.strip()), '')


def explicit_route(text: str) -> Route | None:
    t = normalize(text)
    if DOC.search(t): return 'document'
    if GENERAL.search(t) or re.match(r"^(?:hãy )?dịch(?: câu| từ| sang| [\"“'])", t): return 'general'
    if DOMAIN.search(t): return 'document'
    return None


def route_query(query: str, history: list[ChatMessage]) -> Route:
    t = normalize(query)
    if not t or CONFIRM.fullmatch(t): return 'clarify'
    if RECALL.search(t): return 'general' if history else 'clarify'
    direct = explicit_route(t)
    if direct: return direct
    if FOLLOW.search(t) or AMBIGUOUS.search(t):
        previous = last_user(history)
        inherited = explicit_route(previous) if previous else None
        if inherited: return inherited
        if previous and FOLLOW.search(t) and not (FOLLOW.search(normalize(previous)) or AMBIGUOUS.search(normalize(previous)) or CONFIRM.fullmatch(normalize(previous))):
            return 'general'
        return 'clarify'
    return 'general'


def retrieval_query(query: str, history: list[ChatMessage], route: Route) -> str:
    """A bounded context prefix, not a semantic rewrite or ASR repair."""
    if route == 'document' and FOLLOW.search(normalize(query)):
        previous = last_user(history)
        if previous and explicit_route(previous) == 'document':
            return previous + '\n' + query
    return query


def clarification(query: str) -> str:
    t = normalize(query)
    if not t: return 'Mình chưa nhận được câu hỏi rõ ràng. Bạn nói lại nhé.'
    if re.search(r'\bcnn\b', t): return 'Bạn muốn hỏi về mạng neural tích chập CNN hay kênh truyền hình CNN?'
    if re.search(r'\badam\b', t): return 'Bạn muốn hỏi về thuật toán tối ưu Adam hay một chủ đề khác?'
    return 'Bạn nói rõ tên chủ đề hoặc câu hỏi đầy đủ hơn được không?'
