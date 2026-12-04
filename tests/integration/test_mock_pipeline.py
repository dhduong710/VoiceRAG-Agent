"""Exercise the app boundary, pipeline, fixtures and shared SQLite history."""
from dataclasses import replace
import json
import struct

from fastapi.testclient import TestClient

from voicerag.agent.mock import ANSWER, QUESTION
from voicerag.agent.services import load_services
from voicerag.api.main import Settings, create_app
from voicerag.common.schemas import ASRResult, AudioChunk


def app(tmp_path, *, timeout=2, mode="mock", services=None):
    return create_app(Settings(mode, tmp_path / "chat.sqlite3", tmp_path / "log.jsonl", timeout),
                      services)


def create(client):
    return client.post("/api/conversations").json()["id"]


def history(client, cid):
    return client.get(f"/api/conversations/{cid}/messages").json()


def chat(client, cid, text):
    return client.post("/api/chat", json={"conversation_id": cid, "text": text})


def send_audio(socket, cid, pcm):
    socket.send_json({"type": "start", "conversation_id": cid, "sample_rate": 16000})
    socket.send_bytes(pcm)
    socket.send_json({"type": "end_input"})


def until(socket, kind):
    for _ in range(15):
        event = socket.receive_json()
        if event["type"] == kind:
            return event
        if event["type"] == "audio_end":
            raise AssertionError(f"Turn ended before {kind}: {event}")
    raise AssertionError(f"No {kind} event")


def ack(socket, chunk, **overrides):
    payload = {key: chunk[key] for key in ("response_id", "segment_id", "sequence")}
    socket.send_json(dict(payload, type="playback_ack") | overrides)


def test_chat_grounded_follow_up_and_history_isolation(tmp_path):
    with TestClient(app(tmp_path)) as client:
        cid, other = create(client), create(client)
        answer = chat(client, cid, QUESTION).json()
        assert answer["route"] == "document"
        assert answer["answer"]["citations"][0]["chunk_id"] == "mock-overfitting"
        follow_up = chat(client, cid, "Cái đó là gì?").json()
        assert follow_up["answer"]["text"] == ANSWER
        assert chat(client, other, "Cái đó là gì?").json()["answer"]["action"] == "clarify"
        assert chat(client, cid, "Bài giảng nói gì về học phí?").json()["answer"]["action"] == "abstain"
        assert len(history(client, cid)) == 6
        assert len(history(client, other)) == 2
    with TestClient(app(tmp_path)) as client:
        assert history(client, cid)[1]["content"] == ANSWER


def test_voice_only_commits_after_playback_and_shares_text_history(tmp_path):
    with TestClient(app(tmp_path)) as client, client.websocket_connect("/ws/voice/s1") as socket:
        cid = create(client)
        send_audio(socket, cid, struct.pack("<h", 2000) * 3200)
        transcript = until(socket, "transcript")
        assert transcript["text"] == QUESTION
        clip = until(socket, "audio_chunk")
        assert clip["audio"]
        assert [row["role"] for row in history(client, cid)] == ["user"]
        assert chat(client, cid, QUESTION).status_code == 409
        ack(socket, clip, response_id="stale")
        assert len(history(client, cid)) == 1
        ack(socket, clip)
        end = until(socket, "audio_end")
        assert end["status"] == "completed"
        assert set(end["stage_timings_ms"]) >= {"vad", "asr", "respond", "tts", "playback"}
        assert history(client, cid)[-1]["content"] == ANSWER
        assert chat(client, cid, "Cái đó là gì?").json()["answer"]["text"] == ANSWER


def test_interrupt_keeps_only_played_segments(tmp_path):
    def two_segments(text, voice_id, response_id, token):
        for seq, text in enumerate(("Đoạn một.", "Đoạn hai.")):
            yield AudioChunk(b"test", "wav", 16000, 10, response_id, str(seq), seq, text)

    services = replace(load_services("mock"), synthesize=two_segments)
    with TestClient(app(tmp_path, services=services)) as client, client.websocket_connect("/ws/voice/s2") as socket:
        cid = create(client)
        send_audio(socket, cid, struct.pack("<h", 2000) * 3200)
        ack(socket, until(socket, "audio_chunk"))
        until(socket, "audio_chunk")
        socket.send_json({"type": "interrupt"})
        until(socket, "response_cancelled")
        assert until(socket, "audio_end")["status"] == "interrupted"
        saved = history(client, cid)
        assert [row["content"] for row in saved] == [QUESTION, "Đoạn một."]
        assert saved[-1]["status"] == "interrupted"


def test_silence_tts_failure_and_timeout(tmp_path):
    services = replace(load_services("mock"), transcribe=lambda *_: ASRResult("demo:tts-error", "vi"))
    with TestClient(app(tmp_path, timeout=0.15, services=services)) as client:
        cid = create(client)
        with client.websocket_connect("/ws/voice/s3") as socket:
            send_audio(socket, cid, bytes(6400))
            assert until(socket, "error")["error"]["code"] == "NO_SPEECH"
            assert until(socket, "audio_end")["status"] == "failed"
            assert history(client, cid) == []

            send_audio(socket, cid, struct.pack("<h", 2000) * 3200)
            assert until(socket, "error")["error"]["code"] == "TTS_FAILED"
            assert until(socket, "audio_end")["status"] == "failed"
            assert [row["role"] for row in history(client, cid)] == ["user"]
        response = chat(client, cid, "demo:timeout")
        assert response.status_code == 504
        assert response.json()["error"]["stage"] == "respond"
    records = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert {r["error"] for r in records} == {"NO_SPEECH", "TTS_FAILED", "TIMEOUT"}


def test_real_mode_exposes_missing_module_without_fallback(tmp_path):
    with TestClient(app(tmp_path, mode="real")) as client:
        res = chat(client, create(client), QUESTION)
        assert res.status_code == 503
        assert res.json()["error"]["code"] == "MODEL_UNAVAILABLE"
