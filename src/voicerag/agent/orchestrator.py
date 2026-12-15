"""One shared pipeline for the app and the evaluation runner."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from time import perf_counter
from uuid import uuid4

from voicerag.agent.services import Services
from voicerag.common.errors import ErrorCode, VoiceRAGError
from voicerag.common.schemas import Answer, AudioChunk, Passage, PreparedQuery, SpeechSegment

SAMPLE_RATE = 16_000
MAX_PCM_BYTES = SAMPLE_RATE * 2 * 30


class TurnCancelled(Exception):
    pass


class StageFailure(VoiceRAGError):
    def __init__(self, code, message, stage, timings):
        super().__init__(code, message)
        self.stage = stage
        self.timings = dict(timings)


@dataclass
class Turn:
    request_id: str = field(default_factory=lambda: uuid4().hex)
    transcript: str = ""
    confidence: float | None = None
    query: str = ""
    route: str = ""
    answer: Answer | None = None
    passages: list[Passage] = field(default_factory=list)
    audio: list[AudioChunk] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    warning: StageFailure | None = None
    audio_ms: float | None = None


class Pipeline:
    def __init__(self, services: Services, timeout_s: float = 10, top_k: int = 5,
                 voice_id: str = ""):
        self.services = services
        self.timeout_s = timeout_s
        self.top_k = top_k
        self.voice_id = voice_id
        # A single worker serializes SDK/model calls and avoids overlapping GPU work.
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voicerag")

    def close(self):
        self.worker.shutdown(wait=False, cancel_futures=True)

    async def stage(self, turn, name, token, call, *args):
        if token.cancelled:
            raise TurnCancelled()
        start = perf_counter()
        loop = asyncio.get_running_loop()

        def run():
            if token.cancelled:
                raise TurnCancelled()
            return call(*args)

        try:
            result = await asyncio.wait_for(loop.run_in_executor(self.worker, run), self.timeout_s)
            if token.cancelled:
                raise TurnCancelled()
            return result
        except TurnCancelled:
            raise
        except asyncio.CancelledError:
            token.cancel()
            raise
        except Exception as exc:
            if token.cancelled:
                raise TurnCancelled() from exc
            if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
                token.cancel()
                code, message = ErrorCode.TIMEOUT, "Bước xử lý đã quá thời gian."
            elif isinstance(exc, NotImplementedError):
                code, message = ErrorCode.MODEL_UNAVAILABLE, "Module chưa được bàn giao."
            elif isinstance(exc, VoiceRAGError):
                code, message = exc.code, str(exc)
            else:
                code = ErrorCode.TTS_FAILED if name == "tts" else ErrorCode.MODEL_UNAVAILABLE
                message = "Không thể hoàn thành bước xử lý."
            turn.timings[name] = round((perf_counter() - start) * 1_000, 3)
            raise StageFailure(code, message, name, turn.timings) from exc
        finally:
            turn.timings[name] = round((perf_counter() - start) * 1_000, 3)

    def _segment(self, pcm, session_id, token):
        if not pcm or len(pcm) % 2 or len(pcm) > MAX_PCM_BYTES:
            raise VoiceRAGError(ErrorCode.BAD_AUDIO, "Cần âm thanh PCM16 mono, tối đa 30 giây.")
        # End the recorded utterance so a frame-based VAD can emit its final segment.
        frame_bytes = 640
        flush = bytes(frame_bytes * 50)
        data = pcm + bytes(-len(pcm) % frame_bytes) + flush
        segments = []
        try:
            for i in range(0, len(data), frame_bytes):
                if token.cancelled:
                    raise TurnCancelled()
                for event in self.services.feed(data[i:i + frame_bytes], SAMPLE_RATE, session_id):
                    if event.segment is not None:
                        segments.append(event.segment)
        finally:
            # Each recorded turn is its own VAD session; free TV1's per-session state.
            if self.services.reset_audio is not None:
                self.services.reset_audio(session_id)
        if not segments:
            raise VoiceRAGError(ErrorCode.NO_SPEECH, "Không phát hiện giọng nói. Hãy thử ghi âm lại.")
        if any(s.sr_hz != SAMPLE_RATE for s in segments):
            raise VoiceRAGError(ErrorCode.BAD_AUDIO, "VAD cần trả về âm thanh 16 kHz.")
        return SpeechSegment(b"".join(s.pcm16 for s in segments), SAMPLE_RATE,
                             segments[0].start_ms, segments[-1].end_ms)

    def _synthesize(self, text, response_id, token):
        chunks = []
        total_bytes = 0
        seen = set()
        for chunk in self.services.synthesize(text, self.voice_id, response_id, token):
            if token.cancelled:
                raise TurnCancelled()
            if (chunk.response_id != response_id or not chunk.audio or not chunk.text.strip()
                    or chunk.segment_id in seen or chunks and chunk.sequence <= chunks[-1].sequence):
                raise VoiceRAGError(ErrorCode.TTS_FAILED, "Module TTS trả về đoạn âm thanh không hợp lệ.")
            seen.add(chunk.segment_id)
            total_bytes += len(chunk.audio)
            if total_bytes > 8_000_000 or len(chunks) >= 100:
                raise VoiceRAGError(ErrorCode.TTS_FAILED, "Phản hồi âm thanh quá dài.")
            chunks.append(chunk)
        if not chunks:
            raise VoiceRAGError(ErrorCode.TTS_FAILED, "Module TTS không trả về âm thanh.")
        return chunks

    async def answer(self, turn, history, token, *, evaluation=None):
        if evaluation is None:
            prepared = await self.stage(turn, "prepare_query", token, self.services.prepare_query,
                                        turn.transcript, history, turn.confidence)
        elif evaluation in {"B0", "B1"}:
            prepared = PreparedQuery(turn.transcript, turn.transcript, "document")
        elif evaluation == "B2" and self.services.repair_query is not None:
            repaired = await self.stage(turn, "repair_query", token, self.services.repair_query,
                                        turn.transcript, history, turn.confidence)
            # B2 changes retrieval input only, or explicitly asks for clarification.
            clarify = repaired.action == "clarify" or repaired.route == "clarify"
            prepared = replace(repaired, transcript=turn.transcript,
                               route="clarify" if clarify else "document",
                               action="clarify" if clarify else "answer")
        else:
            raise ValueError(f"Unsupported baseline or missing query-repair service: {evaluation}")

        turn.query = prepared.query
        turn.route = prepared.route
        if turn.route == "document":
            turn.passages = await self.stage(turn, "retrieve", token, self.services.retrieve,
                                             turn.query, self.top_k)
        # TV4 answers the original transcript and handles clarify/empty evidence.
        # A retriever failure exits above as a stage error, not an empty result.
        turn.answer = await self.stage(turn, "respond", token, self.services.respond_prepared,
                                       prepared, history, turn.passages, token)
        allowed = {passage.chunk_id: passage for passage in turn.passages}
        turn.answer = Answer(turn.answer.text,
                             [allowed[p.chunk_id] for p in turn.answer.citations if p.chunk_id in allowed],
                             turn.answer.action)
        return turn

    async def speak(self, turn, token):
        turn.audio = await self.stage(turn, "tts", token, self._synthesize,
                                      turn.answer.text, turn.request_id, token)
        return turn.audio

    async def voice(self, turn, pcm, history, token, *, segment=None,
                    on_transcript=None, on_answer=None):
        """Answer one spoken turn.

        ``pcm`` is a whole recording that still needs VAD. A live connection has
        already segmented the stream, so it passes ``segment`` and skips that stage.
        """
        if segment is None:
            turn.audio_ms = round(len(pcm) * 1000 / (SAMPLE_RATE * 2), 1)
            segment = await self.stage(turn, "vad", token, self._segment, pcm, turn.request_id, token)
        else:
            turn.audio_ms = round(len(segment.pcm16) * 1000 / (segment.sr_hz * 2), 1)
        asr = await self.stage(turn, "asr", token, self.services.transcribe, segment, "vi")
        turn.transcript = asr.transcript.strip()
        if not turn.transcript or asr.status != "ok":
            code = ErrorCode.NO_SPEECH if asr.status in {"ok", "no_speech"} else ErrorCode.MODEL_UNAVAILABLE
            raise StageFailure(code, "Không nhận được lời nói hợp lệ.", "asr", turn.timings)
        turn.confidence = asr.confidence_proxy
        if on_transcript:
            await on_transcript(turn)
        await self.answer(turn, history, token)
        if on_answer:
            await on_answer(turn)
        try:
            await self.speak(turn, token)
        except StageFailure as exc:
            turn.warning = exc
        return turn
