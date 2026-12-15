"""Text-to-WAV service independent of FastAPI, UI, ASR, RAG, and LLM."""

from __future__ import annotations

import math
import os
import re
import tempfile
import threading
import time
import unicodedata
import uuid
import wave
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, Sequence

from voicerag.agent.cancel import CancelToken
from voicerag.common.schemas import AudioChunk

from .engine import PiperEngine
from .errors import TTSError
from .normalize import normalize_text, split_sentences, split_text


class SpeechEngine(Protocol):
    """Giao diện tối thiểu của một engine TTS; giúp test bằng engine giả, không cần model."""

    voice_id: str
    engine_version: str
    voice_version: str

    def synthesize(self, chunks: Sequence[str], output_path: Path, *, length_scale: float) -> None:
        """Đọc các đoạn text và ghi thành một file WAV."""

    def health(self) -> dict:
        """Trả trạng thái engine (phiên bản, model có sẵn chưa...)."""


@dataclass(frozen=True)
class SynthesisResult:
    """Kết quả một lần tạo WAV: đường dẫn file, phiên bản, thời lượng và các số đo thời gian."""

    status: str
    request_id: str
    audio_id: str
    audio_path: str
    voice_id: str
    engine_version: str
    voice_version: str
    sample_rate_hz: int
    audio_duration_ms: float
    processing_ms: float
    normalization_ms: float
    synthesis_ms: float
    rtf: float
    normalized_text: str
    segments_count: int
    length_scale: float
    normalization_enabled: bool

    def to_dict(self) -> dict:
        """Chuyển kết quả thành dict để in JSON hoặc trả qua API."""
        return asdict(self)


class TTSService:
    """Chuyển văn bản thành file WAV: kiểm tra input, chuẩn hóa, gọi engine, đo thời gian."""

    def __init__(self, engine: SpeechEngine, output_dir: Path, *, max_text_chars: int = 5000):
        """Gắn engine và thư mục lưu WAV; ``max_text_chars`` giới hạn độ dài input."""
        self.engine = engine
        self.output_dir = Path(output_dir).resolve()
        self.max_text_chars = max_text_chars

    def health(self) -> dict:
        """Trạng thái service kèm trạng thái engine; không tự nạp model."""
        return {"status": "ok", "max_text_chars": self.max_text_chars, **self.engine.health()}

    def synthesize(
        self,
        answer_text: str,
        *,
        request_id: str | None = None,
        voice_id: str | None = None,
        length_scale: float = 1.0,
        normalize: bool = True,
    ) -> SynthesisResult:
        """Tạo một file WAV cho toàn bộ ``answer_text``; lỗi input/engine báo bằng ``TTSError``."""
        started = time.perf_counter()
        if not isinstance(answer_text, str):
            raise TTSError("INVALID_INPUT", "answer_text phải là chuỗi văn bản.")
        if not answer_text.strip():
            raise TTSError("EMPTY_TEXT", "Văn bản cần đọc đang rỗng.")
        if len(answer_text) > self.max_text_chars:
            raise TTSError("TEXT_TOO_LONG", f"Văn bản tối đa {self.max_text_chars} ký tự.")
        if any(
            unicodedata.category(char) in {"Cc", "Cs"} and char not in "\r\n\t"
            for char in answer_text
        ):
            raise TTSError(
                "INVALID_INPUT", "Văn bản chứa ký tự điều khiển hoặc Unicode không hợp lệ."
            )
        if request_id is None:
            request_id = uuid.uuid4().hex
        if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", request_id):
            raise TTSError("INVALID_REQUEST_ID", "request_id chỉ gồm chữ/số/_/- và dài 1–80 ký tự.")
        if voice_id is not None and voice_id != self.engine.voice_id:
            raise TTSError("VOICE_NOT_FOUND", "voice_id chưa được cấu hình trên service này.")
        if (
            isinstance(length_scale, bool)
            or not isinstance(length_scale, (int, float))
            or not 0.5 <= length_scale <= 2.0
            or not math.isfinite(length_scale)
        ):
            raise TTSError(
                "INVALID_INPUT", "length_scale phải từ 0.5 đến 2.0; số lớn hơn đọc chậm hơn."
            )
        if not isinstance(normalize, bool):
            raise TTSError("INVALID_INPUT", "normalize phải là boolean.")
        try:
            normalized = normalize_text(answer_text) if normalize else answer_text.strip()
            if not normalized:
                raise TTSError("EMPTY_TEXT", "Không còn nội dung để đọc sau chuẩn hóa.")
            chunks = split_text(normalized)
        except (TypeError, ValueError) as exc:
            raise TTSError(
                "INVALID_INPUT", f"Không chia được văn bản thành đoạn đọc: {exc}"
            ) from exc
        normalization_ms = (time.perf_counter() - started) * 1000
        audio_id = uuid.uuid4().hex
        temp_path = None
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=self.output_dir, suffix=".part", delete=False
            ) as tmp:
                temp_path = Path(tmp.name)
            synthesis_start = time.perf_counter()
            self.engine.synthesize(chunks, temp_path, length_scale=float(length_scale))
            synthesis_ms = (time.perf_counter() - synthesis_start) * 1000
            with wave.open(str(temp_path), "rb") as wav_file:
                sample_rate = wav_file.getframerate()
                frames = wav_file.getnframes()
                if sample_rate <= 0 or frames <= 0:
                    raise ValueError("Empty WAV")
                expected_bytes = frames * wav_file.getnchannels() * wav_file.getsampwidth()
                if len(wav_file.readframes(frames)) != expected_bytes:
                    raise ValueError("Truncated PCM payload")
                duration_ms = frames / sample_rate * 1000
            target = self.output_dir / f"{audio_id}.wav"
            temp_path.replace(target)
        except TTSError:
            raise
        except (OSError, ValueError, EOFError, wave.Error) as exc:
            raise TTSError("SYNTHESIS_FAILED", f"Không tạo được WAV hợp lệ: {exc}") from exc
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        processing_ms = (time.perf_counter() - started) * 1000
        return SynthesisResult(
            status="ok",
            request_id=request_id,
            audio_id=audio_id,
            audio_path=str(target),
            voice_id=self.engine.voice_id,
            engine_version=self.engine.engine_version,
            voice_version=self.engine.voice_version,
            sample_rate_hz=sample_rate,
            audio_duration_ms=round(duration_ms, 3),
            processing_ms=round(processing_ms, 3),
            normalization_ms=round(normalization_ms, 3),
            synthesis_ms=round(synthesis_ms, 3),
            rtf=round(processing_ms / duration_ms, 6),
            normalized_text=normalized,
            segments_count=len(chunks),
            length_scale=float(length_scale),
            normalization_enabled=normalize,
        )

    def audio_path(self, audio_id: str) -> Path:
        """Tìm file WAV theo ``audio_id``; chỉ trong thư mục output, chống đường dẫn lạ."""
        if not isinstance(audio_id, str) or not re.fullmatch(r"[a-f0-9]{32}", audio_id):
            raise TTSError("INVALID_AUDIO_ID", "audio_id không hợp lệ.")
        candidate = (self.output_dir / f"{audio_id}.wav").resolve()
        if candidate.parent != self.output_dir or not candidate.is_file():
            raise TTSError("AUDIO_NOT_FOUND", "Không tìm thấy audio hoặc audio đã được dọn.")
        return candidate

    def cleanup(self, *, older_than_hours: float = 24) -> int:
        """Xóa WAV do service tạo cũ hơn ``older_than_hours`` giờ; trả về số file đã xóa."""
        try:
            if isinstance(older_than_hours, bool) or not isinstance(older_than_hours, (int, float)):
                raise ValueError("Invalid age")
            age_hours = float(older_than_hours)
            if not math.isfinite(age_hours * 3600) or age_hours < 1:
                raise ValueError("Invalid age")
        except (ValueError, TypeError, OverflowError) as exc:
            raise TTSError("INVALID_INPUT", "Chỉ dọn file cũ từ 1 giờ trở lên.") from exc
        threshold = time.time() - age_hours * 3600
        count = 0
        # Only this service's generated UUID files; no recursive delete.
        for candidate in self.output_dir.glob("*.wav"):
            if not re.fullmatch(r"[a-f0-9]{32}\.wav", candidate.name) or candidate.is_symlink():
                continue
            if (
                candidate.resolve().parent == self.output_dir
                and candidate.stat().st_mtime < threshold
            ):
                candidate.unlink()
                count += 1
        return count


def create_default_service(
    *, model_dir: Path | None = None, output_dir: Path | None = None
) -> TTSService:
    """Tạo service với Piper; thư mục lấy từ tham số, biến môi trường hoặc mặc định."""
    model_dir = model_dir or Path(os.environ.get("TTS_MODEL_DIR", "models/tts"))
    output_dir = output_dir or Path(os.environ.get("TTS_OUTPUT_DIR", "runtime/tts"))
    return TTSService(PiperEngine(model_dir), output_dir)


_default_service: TTSService | None = None
_default_lock = threading.Lock()


def get_default_service() -> TTSService:
    """Trả về một ``TTSService`` dùng chung cho cả tiến trình, để model chỉ nạp một lần."""
    global _default_service
    with _default_lock:
        if _default_service is None:
            _default_service = create_default_service()
        return _default_service


def synthesize(
    text: str, voice_id: str, response_id: str, cancel_token: CancelToken
) -> Iterator[AudioChunk]:
    """Hợp đồng nhóm ``tts.synthesize``: đọc câu trả lời và trả về từng câu một.

    Chuẩn hóa toàn bộ ``text`` một lần, chia thành câu, rồi tạo WAV cho từng câu.
    Trước mỗi câu kiểm tra ``cancel_token``: đã hủy (người dùng ngắt lời) thì dừng.
    Câu đang tạo dở không bị ngắt giữa chừng (``CancelToken`` chỉ là hủy hợp tác).

    Args:
        text: Câu trả lời của LLM (TV4), tối đa 5.000 ký tự.
        voice_id: Mã giọng; để trống thì dùng giọng mặc định của service.
        response_id: Mã câu trả lời, gắn vào mỗi đoạn để UI bỏ qua đoạn cũ.
        cancel_token: Cờ hủy do TV6 điều khiển.

    Yields:
        ``AudioChunk`` chứa bytes WAV của một câu, theo đúng thứ tự ``sequence``.

    Raises:
        TTSError: Input rỗng/sai/quá dài, thiếu model hoặc tổng hợp thất bại.
    """
    service = get_default_service()
    if not isinstance(text, str):
        raise TTSError("INVALID_INPUT", "text phải là chuỗi văn bản.")
    if len(text) > service.max_text_chars:
        raise TTSError("TEXT_TOO_LONG", f"Văn bản tối đa {service.max_text_chars} ký tự.")
    normalized = normalize_text(text)
    if not normalized:
        raise TTSError("EMPTY_TEXT", "Văn bản cần đọc đang rỗng.")
    try:
        sentences = split_sentences(normalized)
    except ValueError as exc:
        raise TTSError("INVALID_INPUT", f"Không chia được văn bản thành câu: {exc}") from exc
    for sequence, sentence in enumerate(sentences):
        if cancel_token.cancelled:
            return
        result = service.synthesize(sentence, voice_id=voice_id or None, normalize=False)
        wav_path = Path(result.audio_path)
        try:
            audio = wav_path.read_bytes()
        finally:
            wav_path.unlink(missing_ok=True)
        yield AudioChunk(
            audio=audio,
            format="wav",
            sr_hz=result.sample_rate_hz,
            duration_ms=result.audio_duration_ms,
            response_id=response_id,
            segment_id=f"{response_id}-{sequence}",
            sequence=sequence,
            text=sentence,
        )
