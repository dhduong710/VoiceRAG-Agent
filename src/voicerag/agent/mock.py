"""Fixtures for app testing. There is no model inference in this module."""
from array import array
from pathlib import Path
from unicodedata import normalize

from voicerag.common.errors import ErrorCode, VoiceRAGError
from voicerag.common.schemas import (
    ASRResult, Answer, AudioChunk, Passage, PreparedQuery, SpeechSegment, VADEvent,
)

QUESTION = "Overfitting là gì?"
ANSWER = "Overfitting là khi mô hình học quá sát dữ liệu huấn luyện và dự đoán kém trên dữ liệu mới."
PASSAGE = Passage("mock-overfitting", "Bài giảng mẫu", 1, ANSWER, 1.0)


class MockServices:
    def __init__(self):
        self.session_id = None
        self.frames = bytearray()

    def feed(self, pcm_frame, sample_rate, session_id):
        if self.session_id != session_id:
            self.frames.clear()
            self.session_id = session_id
        samples = array("h")
        samples.frombytes(pcm_frame)
        if max(map(abs, samples), default=0) >= 350:
            self.frames.extend(pcm_frame)
            return []
        if not self.frames:
            return []
        segment = SpeechSegment(bytes(self.frames), sample_rate, 0, len(self.frames) * 500 // sample_rate)
        self.frames.clear()
        return [VADEvent("speech_end", session_id, segment)]

    def transcribe(self, segment, language_hint="vi"):
        return ASRResult(QUESTION, language_hint, duration_ms=segment.end_ms - segment.start_ms)

    def prepare_query(self, transcript, history, confidence_proxy=None):
        query = normalize("NFC", transcript.strip()).casefold().replace("over fitting", "overfitting")
        if query in {"?", "cái đó là gì?", "ý đó là gì?"} and history:
            query = next((m.content for m in reversed(history) if m.role == "user"), query).casefold()
        if query in {"?", "cái đó là gì?", "ý đó là gì?"}:
            return PreparedQuery(transcript, query, "clarify", "clarify")
        route = "document" if any(word in query for word in ("overfitting", "tài liệu", "bài giảng")) else "general"
        return PreparedQuery(transcript, query, route)

    def retrieve(self, query, top_k):
        return [PASSAGE][:top_k] if "overfitting" in query.casefold() else []

    def respond_prepared(self, prepared, history, passages, cancel_token):
        query = prepared.transcript
        if prepared.route == "clarify":
            return Answer("Bạn có thể nói rõ hơn câu hỏi không?", action="clarify")
        if prepared.route == "document" and not passages:
            return Answer("Mình chưa tìm thấy căn cứ trong tài liệu.", action="abstain")
        if query.casefold() == "demo:timeout":
            cancel_token.wait(15)
        if passages:
            return Answer(ANSWER, list(passages))
        if query.casefold() == "demo:tts-error":
            return Answer("Đây là ví dụ lỗi phát âm thanh.")
        return Answer("Xin chào! Đây là câu trả lời mẫu của VoiceRAG.")

    def synthesize(self, text, voice_id, response_id, cancel_token):
        if text == "Đây là ví dụ lỗi phát âm thanh.":
            raise VoiceRAGError(ErrorCode.TTS_FAILED, "Không tạo được âm thanh mẫu.")
        if not cancel_token.cancelled:
            clips = {
                ANSWER: "overfitting",
                "Xin chào! Đây là câu trả lời mẫu của VoiceRAG.": "general",
                "Bạn có thể nói rõ hơn câu hỏi không?": "clarify",
                "Mình chưa tìm thấy căn cứ trong tài liệu.": "no_evidence",
                "Mình chưa có đủ căn cứ trong tài liệu.": "abstain",
            }
            name = clips.get(text)
            if name is None:
                raise VoiceRAGError(ErrorCode.TTS_FAILED, "Không có bản đọc mẫu cho câu trả lời.")
            clip = Path(__file__).with_name(f"mock_{name}.ogg").read_bytes()
            yield AudioChunk(clip, "ogg", 48_000, 0, response_id, "mock-0", 0, text)
