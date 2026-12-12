"""End-to-end scenarios for the TV6 app with the TV2 ASR adapter.

A fake ASRService stands in for Whisper so the tests run without model weights.
The adapter, speech gate, pipeline, WebSocket, SQLite history and turn log are
the real app code.
"""
import json
import struct
import sys
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from voicerag.agent.asr_adapter import MESSAGES, RealASR
from voicerag.agent.mock import ANSWER, QUESTION
from voicerag.agent.services import load_services
from voicerag.api.main import Settings, create_app
from voicerag.common.errors import ErrorCode, VoiceRAGError
from voicerag.common.schemas import ASRResult

ROOT = Path(__file__).resolve().parents[2]
SPEECH = struct.pack("<h", 2000) * 8000  # 0.5 s above the speech-gate threshold
SILENCE = bytes(16_000)


class FakeASRService:
    """Same public surface as voicerag.asr.service.ASRService."""

    class _Config:
        model = "fake-small"
        language = "vi"

    class _Backend:
        def __init__(self, gate):
            self.gate = gate
            self.calls = 0

        def transcribe(self, waveform, language):
            self.gate.wait(5)
            self.calls += 1
            return language, []

    def __init__(self, *replies, gate=None):
        self.replies = list(replies)
        self.segments = []
        self._config = self._Config()
        self._backend = self._Backend(gate or threading.Event())
        if gate is None:
            self._backend.gate.set()

    def transcribe(self, segment, language_hint=None):
        self.segments.append(segment)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return ASRResult(reply, language_hint or "vi", duration_ms=(segment.end_ms - segment.start_ms))


def make_app(tmp_path, service, *, mode="mock", warmup=True, synthesize=None, timeout=2):
    adapter = RealASR(service=service)
    services = load_services(mode, asr_backend="real", asr=adapter)
    if synthesize is not None:
        from dataclasses import replace

        services = replace(services, synthesize=synthesize)
    settings = Settings(mode, tmp_path / "chat.sqlite3", tmp_path / "log.jsonl", timeout,
                        asr="real", asr_warmup=warmup)
    return create_app(settings, services), adapter


def create(client):
    return client.post("/api/conversations").json()["id"]


def history(client, cid):
    return client.get(f"/api/conversations/{cid}/messages").json()


def speak(socket, cid, pcm, *, ack=True):
    """Send one recording and return every event of the turn up to IDLE."""
    socket.send_json({"type": "start", "conversation_id": cid, "sample_rate": 16000})
    socket.send_bytes(pcm)
    socket.send_json({"type": "end_input"})
    events = []
    for _ in range(40):
        event = socket.receive_json()
        events.append(event)
        if event["type"] == "audio_chunk" and ack:
            socket.send_json({"type": "playback_ack", **{k: event[k] for k in
                                                          ("response_id", "segment_id", "sequence")}})
        if event["type"] == "state" and event["state"] == "IDLE" and any(e["type"] == "audio_end" for e in events):
            return events
    raise AssertionError(f"turn did not end: {events}")


def first(events, kind):
    return next(e for e in events if e["type"] == kind)


def states(events):
    return [e["state"] for e in events if e["type"] == "state"]


def log_rows(tmp_path):
    return [json.loads(line) for line in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]


def wait_ready(client):
    for _ in range(100):
        asr = client.get("/api/health").json()["asr"]
        if asr["state"] in {"ready", "failed"}:
            return asr
        threading.Event().wait(0.02)
    raise AssertionError("warm-up did not finish")


# --- Real ASR wiring --------------------------------------------------------------

def test_real_asr_replaces_mock_transcript_and_reports_transcribing(tmp_path):
    service = FakeASRService("Over fitting là gì?")
    app, _ = make_app(tmp_path, service)
    with TestClient(app) as client, client.websocket_connect("/ws/voice/a") as socket:
        assert wait_ready(client)["state"] == "ready"
        cid = create(client)
        events = speak(socket, cid, SILENCE[:3200] + SPEECH + SILENCE[:3200])
    assert states(events)[:3] == ["LISTENING", "TRANSCRIBING", "ROUTING"]
    assert first(events, "transcript")["text"] == "Over fitting là gì?"
    assert first(events, "audio_end")["status"] == "completed"
    # The speech gate passed the whole utterance with a short margin, not only loud frames.
    assert len(service.segments[0].pcm16) >= len(SPEECH)
    assert log_rows(tmp_path)[-1]["asr"].startswith("whisper:")


def test_warmup_runs_in_background_and_health_reports_it(tmp_path):
    gate = threading.Event()
    service = FakeASRService("Xin chào", gate=gate)
    app, adapter = make_app(tmp_path, service)
    with TestClient(app) as client:
        assert client.get("/api/health").json()["asr"]["state"] == "loading"
        # Text chat is not blocked while Whisper loads.
        reply = client.post("/api/chat", json={"conversation_id": create(client), "text": "Xin chào"})
        assert reply.status_code == 200
        gate.set()
        asr = wait_ready(client)
    assert asr["state"] == "ready" and asr["model"] == "fake-small"
    assert service._backend.calls == 1 and adapter.warmup_ms is not None


def test_failed_warmup_is_reported_and_voice_gets_model_unavailable(tmp_path):
    class BrokenBackend:
        def transcribe(self, waveform, language):
            raise VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE, "Could not load Whisper model")

    service = FakeASRService(VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE, "Could not load Whisper model"))
    service._backend = BrokenBackend()
    app, _ = make_app(tmp_path, service)
    with TestClient(app) as client, client.websocket_connect("/ws/voice/b") as socket:
        assert wait_ready(client)["state"] == "failed"
        cid = create(client)
        error = first(speak(socket, cid, SPEECH), "error")["error"]
        assert error == {"code": "MODEL_UNAVAILABLE", "message": MESSAGES[ErrorCode.MODEL_UNAVAILABLE],
                         "stage": "asr"}
        assert history(client, cid) == []


@pytest.mark.parametrize("code", [ErrorCode.BAD_AUDIO, ErrorCode.NO_SPEECH, ErrorCode.MODEL_UNAVAILABLE])
def test_asr_error_codes_give_vietnamese_messages_and_save_nothing(tmp_path, code):
    service = FakeASRService(VoiceRAGError(code, "English message from TV2"))
    app, _ = make_app(tmp_path, service)
    with TestClient(app) as client, client.websocket_connect("/ws/voice/c") as socket:
        cid = create(client)
        events = speak(socket, cid, SPEECH)
        assert first(events, "error")["error"] == {"code": code.value, "message": MESSAGES[code], "stage": "asr"}
        assert first(events, "audio_end")["status"] == "failed"
        assert states(events)[-1] == "IDLE"
        assert history(client, cid) == []
    assert log_rows(tmp_path)[-1]["error"] == code.value


def test_unexpected_asr_exception_becomes_model_unavailable(tmp_path):
    app, _ = make_app(tmp_path, FakeASRService(RuntimeError("CUDA driver crashed")))
    with TestClient(app) as client, client.websocket_connect("/ws/voice/d") as socket:
        error = first(speak(socket, create(client), SPEECH), "error")["error"]
    assert error["code"] == "MODEL_UNAVAILABLE" and "CUDA" not in error["message"]


# --- Scenarios ----------------------------------------------------------------------

def test_noisy_transcripts_complete_without_crashing(tmp_path):
    """ASR noise: a split term is repaired; an unrecognisable question still completes."""
    service = FakeASRService("over fitting là gì", "ô vơ phít tinh là gì nhỉ")
    app, _ = make_app(tmp_path, service)
    with TestClient(app) as client, client.websocket_connect("/ws/voice/e") as socket:
        cid = create(client)
        repaired = speak(socket, cid, SPEECH)
        answer = first(repaired, "answer_delta")
        assert answer["route"] == "document"
        assert answer["answer"]["citations"][0]["chunk_id"] == "mock-overfitting"
        garbled = speak(socket, cid, SPEECH)
        assert first(garbled, "audio_end")["status"] == "completed"
        saved = history(client, cid)
        # The noisy transcript is stored as heard, not as the repaired query.
        assert [m["content"] for m in saved if m["role"] == "user"] == [
            "over fitting là gì", "ô vơ phít tinh là gì nhỉ"]


def test_multi_turn_voice_follow_up_then_text(tmp_path):
    service = FakeASRService(QUESTION, "Cái đó là gì?")
    app, _ = make_app(tmp_path, service)
    with TestClient(app) as client, client.websocket_connect("/ws/voice/f") as socket:
        cid = create(client)
        assert first(speak(socket, cid, SPEECH), "answer_delta")["answer"]["text"] == ANSWER
        follow_up = speak(socket, cid, SPEECH)
        assert first(follow_up, "answer_delta")["answer"]["text"] == ANSWER
        # The third turn is typed into the same conversation and sees the voice history.
        text = client.post("/api/chat", json={"conversation_id": cid, "text": "Ý đó là gì?"}).json()
        assert text["route"] == "clarify"  # mock router: a vague follow-up after a vague one asks again
        assert [m["role"] for m in history(client, cid)] == ["user", "assistant"] * 3


def test_silence_then_recovery_on_same_connection(tmp_path):
    service = FakeASRService(QUESTION)
    app, _ = make_app(tmp_path, service)
    with TestClient(app) as client, client.websocket_connect("/ws/voice/g") as socket:
        cid = create(client)
        silent = speak(socket, cid, SILENCE)
        assert first(silent, "error")["error"]["code"] == "NO_SPEECH"
        assert first(silent, "error")["error"]["stage"] == "vad"
        assert service.segments == []  # silence never reaches Whisper
        # A single click is below the minimum speech length.
        click = SILENCE[:6400] + struct.pack("<h", 6000) * 320 + SILENCE[:6400]
        assert first(speak(socket, cid, click), "error")["error"]["code"] == "NO_SPEECH"
        assert first(speak(socket, cid, SPEECH), "audio_end")["status"] == "completed"
        assert len(history(client, cid)) == 2


def test_tts_failure_keeps_text_answer_and_next_turn_works(tmp_path):
    calls = []

    def flaky_tts(text, voice_id, response_id, token):
        calls.append(text)
        if len(calls) == 1:
            raise VoiceRAGError(ErrorCode.TTS_FAILED, "Không tạo được giọng đọc.")
        from voicerag.common.schemas import AudioChunk

        yield AudioChunk(b"RIFF", "wav", 22050, 10, response_id, "0", 0, text)

    app, _ = make_app(tmp_path, FakeASRService(QUESTION), synthesize=flaky_tts)
    with TestClient(app) as client, client.websocket_connect("/ws/voice/h") as socket:
        cid = create(client)
        failed = speak(socket, cid, SPEECH)
        assert first(failed, "answer_delta")["answer"]["text"] == ANSWER  # text shown before TTS
        assert first(failed, "error")["error"] == {"code": "TTS_FAILED", "message": "Không tạo được giọng đọc.",
                                                   "stage": "tts"}
        assert first(failed, "audio_end")["status"] == "failed"
        ok = speak(socket, cid, SPEECH)
        assert first(ok, "audio_end")["status"] == "completed"
    assert [r["error"] for r in log_rows(tmp_path)] == ["TTS_FAILED", None]


def test_latency_log_and_export_include_every_voice_stage(tmp_path):
    app, _ = make_app(tmp_path, FakeASRService(QUESTION, VoiceRAGError(ErrorCode.NO_SPEECH, "x"), QUESTION))
    with TestClient(app) as client, client.websocket_connect("/ws/voice/i") as socket:
        cid = create(client)
        for _ in range(3):
            speak(socket, cid, SPEECH)
    sys.path.insert(0, str(ROOT / "scripts"))
    from export_latency import STAGES, export

    rows = log_rows(tmp_path)
    details, summary = export(rows, tmp_path / "latency", "mock")
    assert [r["status"] for r in details] == ["completed", "failed", "completed"]
    assert all(r["audio_ms"] == 500.0 for r in details)
    assert details[1]["asr_ms"] is not None and details[1]["tts_ms"] is None
    voice = summary[0]
    assert voice["n"] == 3 and voice["failed_n"] == 1
    assert voice["asr_n"] == 3 and voice["tts_n"] == 2
    header = (tmp_path / "latency" / "E2E_latency.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",")[-len(STAGES):] == [f"{s}_ms" for s in STAGES]


def test_demo_without_documents_answers_document_questions_with_notice():
    from voicerag.agent.services import DOCUMENTS_PENDING, load_services
    from voicerag.common.schemas import PreparedQuery

    services = load_services("mock", documents=False)
    assert services.retrieve("overfitting là gì?", 5) == []
    document = services.respond_prepared(PreparedQuery("Theo tài liệu, overfitting là gì?",
                                                       "overfitting", "document"), [], [], None)
    assert document.text == DOCUMENTS_PENDING and document.action == "abstain"
    general = services.respond_prepared(PreparedQuery("Xin chào", "xin chào", "general"),
                                        [], [], None)
    assert general.text != DOCUMENTS_PENDING


def test_health_reports_documents_flag(tmp_path):
    from fastapi.testclient import TestClient

    from voicerag.api.main import Settings, create_app

    settings = Settings(db=tmp_path / "chat.sqlite3", log=tmp_path / "turns.jsonl", documents=False)
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/health").json()["documents"] is False


def test_vad_session_is_released_after_each_voice_turn():
    import asyncio

    from voicerag.agent.cancel import CancelToken
    from voicerag.agent.mock import MockServices
    from voicerag.agent.orchestrator import Pipeline
    from voicerag.agent.services import Services

    demo, released = MockServices(), []
    services = Services(demo.feed, demo.transcribe, demo.retrieve, demo.prepare_query,
                        demo.respond_prepared, demo.synthesize, reset_audio=released.append)
    pcm = (b"\x00\x10" * 8000) + bytes(16000)
    segment = asyncio.run(asyncio.to_thread(Pipeline(services, 10, 5, "")._segment,
                                            pcm, "turn-1", CancelToken()))
    assert segment.pcm16 and released == ["turn-1"]


def test_load_services_rejects_unknown_vad():
    import pytest

    from voicerag.agent.services import load_services

    with pytest.raises(ValueError):
        load_services("mock", vad="webrtc")


def _live_socket_frames(loud_ms, quiet_ms):
    loud = (b"\x00\x10" * 320) * (loud_ms // 20)  # 20 ms frames at about 4000 amplitude
    return loud, bytes(640) * (quiet_ms // 20)


def test_live_voice_turn_ends_on_silence_and_listens_again(tmp_path):
    from fastapi.testclient import TestClient

    from voicerag.api.main import Settings, create_app

    settings = Settings(db=tmp_path / "chat.sqlite3", log=tmp_path / "turns.jsonl")
    loud, quiet = _live_socket_frames(600, 400)
    with TestClient(create_app(settings)) as client:
        conversation = client.post("/api/conversations").json()["id"]
        with client.websocket_connect("/ws/voice/live") as socket:
            socket.send_json({"type": "start", "conversation_id": conversation,
                              "sample_rate": 16000, "live": True})
            assert socket.receive_json()["state"] == "LISTENING"
            socket.send_bytes(loud)
            socket.send_bytes(quiet)  # silence ends the utterance; no end_input is sent
            seen = []
            while True:
                event = socket.receive_json()
                seen.append(event["type"])
                if event["type"] == "transcript":
                    assert event["text"]
                if event["type"] == "audio_chunk":
                    socket.send_json({"type": "playback_ack", "response_id": event["response_id"],
                                      "segment_id": event["segment_id"], "sequence": event["sequence"]})
                if event["type"] == "state" and event["state"] == "IDLE":
                    break
            assert "transcript" in seen and "answer_delta" in seen and "message_committed" in seen
            # After the answer the same connection takes a second utterance without a new start.
            import time
            time.sleep(0.5)
            socket.send_bytes(loud)
            socket.send_bytes(quiet)
            again = []
            while True:
                event = socket.receive_json()
                again.append(event["type"])
                if event["type"] == "audio_chunk":
                    socket.send_json({"type": "playback_ack", "response_id": event["response_id"],
                                      "segment_id": event["segment_id"], "sequence": event["sequence"]})
                if event["type"] == "state" and event["state"] == "IDLE":
                    break
            assert "transcript" in again
            socket.send_json({"type": "stop"})


def test_live_mode_ignores_silence_and_rejects_second_start(tmp_path):
    from fastapi.testclient import TestClient

    from voicerag.api.main import Settings, create_app

    settings = Settings(db=tmp_path / "chat.sqlite3", log=tmp_path / "turns.jsonl")
    with TestClient(create_app(settings)) as client:
        conversation = client.post("/api/conversations").json()["id"]
        with client.websocket_connect("/ws/voice/quiet") as socket:
            start = {"type": "start", "conversation_id": conversation, "sample_rate": 16000, "live": True}
            socket.send_json(start)
            assert socket.receive_json()["state"] == "LISTENING"
            socket.send_bytes(bytes(640) * 100)  # two seconds of silence starts no turn
            socket.send_json(start)
            assert socket.receive_json()["error"]["code"] == "SESSION_BUSY"
            socket.send_json({"type": "stop"})
            assert socket.receive_json()["state"] == "IDLE"
