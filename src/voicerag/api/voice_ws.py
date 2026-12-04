"""Push-to-talk transport. A browser confirms playback one segment at a time."""
import asyncio
from base64 import b64encode
import json
from time import perf_counter
from urllib.parse import urlsplit

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from voicerag.agent.cancel import CancelToken
from voicerag.agent.orchestrator import MAX_PCM_BYTES, StageFailure, Turn, TurnCancelled
from voicerag.agent.session import ConversationBusy
from voicerag.agent.state import AgentState
from voicerag.api.routes import error_payload, turn_payload

router = APIRouter()


class VoiceConnection:
    def __init__(self, socket, session_id):
        self.socket = socket
        self.session_id = session_id
        self.app = socket.app.state
        self.conversation_id = None
        self.buffer = None
        self.job = None
        self.token = None
        self.awaiting = None
        self.closed = False
        self.send_lock = asyncio.Lock()

    async def send(self, kind, turn=None, **data):
        if self.closed:
            return
        envelope = dict(type=kind, session_id=self.session_id,
                        conversation_id=self.conversation_id, **data)
        if turn:
            envelope.update(turn_id=turn.request_id, response_id=turn.request_id)
        async with self.send_lock:
            if not self.closed:
                await self.socket.send_json(envelope)

    async def error(self, code, message, turn=None):
        await self.send("error", turn, error={"code": code, "message": message})

    async def on_transcript(self, turn):
        self.app.conversations.save_transcript(self.conversation_id, turn)
        await self.send("transcript", turn, text=turn.transcript)
        await self.send("state", turn, state=AgentState.ROUTING)

    async def on_answer(self, turn):
        await self.send("answer_delta", turn, **turn_payload(turn))
        await self.send("state", turn, state=AgentState.SYNTHESIZING)

    async def run_turn(self, pcm, token):
        turn = Turn()
        start = perf_counter()
        status, code = "failed", None
        try:
            with self.app.active.claim(self.conversation_id):
                if not self.app.conversations.exists(self.conversation_id):
                    await self.error("NOT_FOUND", "Không tìm thấy cuộc trò chuyện.", turn)
                    return
                history = self.app.conversations.history(self.conversation_id)
                await self.send("state", turn, state=AgentState.TRANSCRIBING)
                await self.app.pipeline.voice(turn, pcm, history, token, on_transcript=self.on_transcript,
                                              on_answer=self.on_answer)
                if turn.warning:
                    code = turn.warning.code.value
                    await self.send("error", turn, error=error_payload(turn.warning))
                    return
                await self.send("state", turn, state=AgentState.SPEAKING)
                playback_start = perf_counter()
                try:
                    for count, chunk in enumerate(turn.audio, 1):
                        future = asyncio.get_running_loop().create_future()
                        key = (turn.request_id, chunk.segment_id, chunk.sequence)
                        self.awaiting = (key, future, turn, count)
                        await self.send("audio_chunk", turn, segment_id=chunk.segment_id,
                                        sequence=chunk.sequence, format=chunk.format,
                                        sr_hz=chunk.sr_hz, audio=b64encode(chunk.audio).decode("ascii"))
                        await asyncio.wait_for(future, max(20, chunk.duration_ms / 1000 + 10))
                    await self.send("message_committed", turn)
                    status = "completed"
                finally:
                    turn.timings["playback"] = round((perf_counter() - playback_start) * 1000, 3)
        except ConversationBusy:
            code = "CONVERSATION_BUSY"
            await self.error(code, "Cuộc trò chuyện đang xử lý một lượt.", turn)
        except StageFailure as exc:
            code = exc.code.value
            await self.send("error", turn, error=error_payload(exc))
        except (asyncio.TimeoutError, TimeoutError):
            code = "PLAYBACK_TIMEOUT"
            await self.error(code, "Không nhận được xác nhận phát âm thanh.", turn)
        except (asyncio.CancelledError, TurnCancelled):
            token.cancel()
            status = "interrupted"
            if turn.transcript:
                self.app.conversations.mark_interrupted(self.conversation_id, turn)
            await self.send("response_cancelled", turn)
        finally:
            self.awaiting = None
            self.app.log.write(turn, status, (perf_counter() - start) * 1000, code, channel="voice")
            await self.send("audio_end", turn, status=status, stage_timings_ms=turn.timings)
            await self.send("state", turn, state=AgentState.IDLE)

    async def interrupt(self):
        self.buffer = None
        if self.job and not self.job.done():
            self.token.cancel()
            self.job.cancel()
            await asyncio.gather(self.job, return_exceptions=True)

    async def handle(self, event):
        kind = event.get("type")
        if kind == "start":
            if self.buffer is not None or (self.job and not self.job.done()):
                await self.error("SESSION_BUSY", "Lượt trước đang xử lý.")
                return
            conversation_id = event.get("conversation_id")
            if not isinstance(conversation_id, str) or not self.app.conversations.exists(conversation_id):
                await self.error("NOT_FOUND", "Không tìm thấy cuộc trò chuyện.")
                return
            if event.get("sample_rate") != 16_000:
                await self.error("BAD_AUDIO", "Tần số lấy mẫu cần là 16 kHz.")
                return
            self.conversation_id = conversation_id
            self.buffer = bytearray()
            await self.send("state", state=AgentState.LISTENING)
        elif kind == "end_input":
            if self.buffer is None:
                await self.error("BAD_AUDIO", "Hãy bắt đầu ghi âm trước.")
                return
            pcm = bytes(self.buffer)
            self.buffer = None
            self.token = CancelToken()
            self.job = asyncio.create_task(self.run_turn(pcm, self.token))
            # Give the turn a chance to start so cancellation can run its cleanup.
            await asyncio.sleep(0)
        elif kind in {"playback_ack", "playback_done"}:
            key = (event.get("response_id"), event.get("segment_id"), event.get("sequence"))
            if self.awaiting and key == self.awaiting[0]:
                _, future, turn, count = self.awaiting
                if not future.done():
                    self.app.conversations.save_played(self.conversation_id, turn, count)
                    future.set_result(None)
        elif kind in {"interrupt", "stop"}:
            was_recording = self.buffer is not None
            await self.interrupt()
            if was_recording:
                await self.send("state", state=AgentState.IDLE)
        else:
            await self.error("BAD_EVENT", "Sự kiện giọng nói không hợp lệ.")

    async def receive(self):
        try:
            while True:
                message = await self.socket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    data = message["bytes"]
                    if self.buffer is None or len(data) % 2:
                        await self.error("BAD_AUDIO", "Khung âm thanh PCM16 không hợp lệ.")
                    elif len(self.buffer) + len(data) > MAX_PCM_BYTES:
                        self.buffer = None
                        await self.error("BAD_AUDIO", "Chỉ nhận tối đa 30 giây âm thanh.")
                        await self.send("state", state=AgentState.IDLE)
                    else:
                        self.buffer.extend(data)
                    continue
                try:
                    event = json.loads(message.get("text", ""))
                except (ValueError, TypeError):
                    event = None
                if not isinstance(event, dict):
                    await self.error("BAD_EVENT", "Sự kiện cần có định dạng JSON.")
                    continue
                await self.handle(event)
        except WebSocketDisconnect:
            pass
        finally:
            self.closed = True
            await self.interrupt()


@router.websocket("/ws/voice/{session_id}")
async def voice(socket: WebSocket, session_id: str):
    origin = socket.headers.get("origin")
    if origin and urlsplit(origin).netloc != socket.headers.get("host"):
        await socket.close(code=1008)
        return
    await socket.accept()
    await VoiceConnection(socket, session_id).receive()
