"""Exercise the app boundary, pipeline, fixtures and shared SQLite history."""
from base64 import b64decode
from contextlib import closing
from dataclasses import replace
from functools import partial
import json
import sqlite3
import struct

from fastapi.testclient import TestClient

from voicerag.agent.mock import ANSWER, QUESTION
from voicerag.agent.services import load_services
from voicerag.api.main import Settings, create_app
from voicerag.common.schemas import ASRResult, AudioChunk
from voicerag.llm.backend import GenerationResult, LLMConfig
from voicerag.llm.service import prepare_query, respond_prepared


def app(tmp_path, *, timeout=2, mode="mock", services=None):
    # No Whisper warm-up thread: real mode would otherwise download and load a model
    # in the background while pytest exits, which aborted the CI process.
    return create_app(Settings(mode, tmp_path / "chat.sqlite3", tmp_path / "log.jsonl", timeout,
                               asr_warmup=False), services)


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


def test_real_mode_exposes_missing_module_without_fallback(tmp_path, monkeypatch):
    from voicerag.agent import services as service_factory
    from voicerag.common.errors import ErrorCode, VoiceRAGError
    from voicerag.rag import service as rag_service

    calls = []

    def unavailable(query, top_k):
        calls.append((query, top_k))
        raise VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE, "Injected missing RAG model")

    def unexpected_audio(*args, **kwargs):
        raise AssertionError("Text-only test must not use VAD")

    # Exercise the real service factory and HTTP boundary without depending on
    # installed model weights, GPU, a running LLM server or native VAD libraries.
    monkeypatch.setattr(service_factory, "_tv1_vad", lambda: (unexpected_audio, unexpected_audio))
    monkeypatch.setattr(rag_service, "retrieve", unavailable)
    with TestClient(app(tmp_path, mode="real")) as client:
        res = chat(client, create(client), "Theo tài liệu, Overfitting là gì?")
        assert res.status_code == 503
        assert res.json()["error"]["code"] == "MODEL_UNAVAILABLE"
        assert res.json()["error"]["stage"] == "retrieve"
        assert len(calls) == 1 and calls[0][1] == 5


class QAProbe:
    config = LLMConfig()

    def __init__(self):
        self.prompts = []

    def count_prompt_tokens(self, messages, cancel_token=None):
        return 10 * len(messages)

    def generate(self, messages, cancel_token=None):
        self.prompts.append(messages)
        if messages[-1]["content"].startswith("{"):
            reply = json.dumps({"action": "answer", "answer": "Mô hình dễ dự đoán kém trên dữ liệu mới.",
                                "citations": ["E1"]})
        else:
            reply = "Xin chào! Mình là trợ lý hỏi đáp."
        return GenerationResult(reply, 1, 10 * len(messages), 8, "stop")


def test_tv4_routes_and_uses_original_question_for_generation(tmp_path):
    backend = QAProbe()
    queries = []
    demo = load_services("mock")

    def retrieve(query, top_k):
        queries.append(query)
        return demo.retrieve(query, top_k)

    services = replace(demo, retrieve=retrieve, prepare_query=prepare_query,
                       respond_prepared=partial(respond_prepared, backend=backend))
    with TestClient(app(tmp_path, mode="pilot", services=services)) as client:
        cid = create(client)
        general = chat(client, cid, "Xin chào!").json()
        assert general["route"] == "general" and general["answer"]["action"] == "answer"
        clarified = chat(client, create(client), "CNN là gì?").json()
        assert clarified["answer"]["action"] == "clarify" and "kênh truyền hình" in clarified["answer"]["text"]
        assert not queries and len(backend.prompts) == 1

        doc = chat(client, cid, "Theo tài liệu, overfitting là gì?").json()
        assert doc["route"] == "document" and doc["answer"]["citations"][0]["chunk_id"] == "mock-overfitting"
        follow = "Nó có ưu điểm gì?"
        assert chat(client, cid, follow).json()["answer"]["action"] == "answer"
        assert queries[-1] == "Theo tài liệu, overfitting là gì?\n" + follow
        assert json.loads(backend.prompts[-1][-1]["content"])["question"] == follow

        missing = chat(client, cid, "Theo tài liệu, học phí là bao nhiêu?").json()
        assert missing["route"] == "document" and missing["answer"]["action"] == "abstain"
        assert not missing["answer"]["citations"] and len(backend.prompts) == 3


def test_tv4_history_uses_complete_pairs_after_failed_and_interrupted_voice(tmp_path):
    backend = QAProbe()

    def transcribe(segment, language_hint):
        return ASRResult("Xin chào!", language_hint)

    def fail_first(text, voice_id, response_id, token):
        if not played:
            played.append(True)
            raise RuntimeError("TTS not available")
        yield AudioChunk(b"sample", "wav", 16000, 10, response_id, "w", 0, text)

    played = []
    services = replace(load_services("mock"), transcribe=transcribe, synthesize=fail_first,
                       prepare_query=prepare_query,
                       respond_prepared=partial(respond_prepared, backend=backend))
    with TestClient(app(tmp_path, mode="pilot", services=services)) as client:
        cid = create(client)
        with client.websocket_connect("/ws/voice/history") as socket:
            send_audio(socket, cid, struct.pack("<h", 2000) * 3200)
            assert until(socket, "error")["error"]["code"] == "TTS_FAILED"
            assert until(socket, "audio_end")["status"] == "failed"
            send_audio(socket, cid, struct.pack("<h", 2000) * 3200)
            until(socket, "audio_chunk")
            socket.send_json({"type": "interrupt"})
            assert until(socket, "audio_end")["status"] == "interrupted"

        rows = history(client, cid)
        assert [row["role"] for row in rows] == ["user", "user", "assistant"]
        assert rows[-1]["status"] == "interrupted" and rows[-1]["content"] == ""
        res = chat(client, cid, "Cảm ơn bạn.")
        assert res.status_code == 200
        messages = backend.prompts[-1]
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
        assert "no assistant text was confirmed played" in messages[2]["content"]
        assert "Xin chào! Mình là trợ lý hỏi đáp." not in messages[2]["content"]
        other = create(client)
        assert chat(client, other, "Cảm ơn bạn.").status_code == 200
        assert [m["role"] for m in backend.prompts[-1]] == ["system", "user"]



def test_rename_and_delete_preserve_other_history_through_migration(tmp_path):
    path = tmp_path / "chat.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE conversations (id TEXT PRIMARY KEY, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
        db.execute("INSERT INTO conversations (id) VALUES ('legacy')")

    with TestClient(app(tmp_path)) as client:
        other = create(client)
        assert chat(client, "legacy", QUESTION).status_code == 200
        assert chat(client, other, "Xin chào").status_code == 200
        endpoint = "/api/conversations/legacy"
        assert client.patch(endpoint, json={"title": "   "}).status_code == 422
        renamed = client.patch(endpoint, json={"title": "  Ôn bài  Deep Learning  "})
        assert renamed.json() == {"id": "legacy", "custom_title": "Ôn bài Deep Learning"}
        assert history(client, "legacy")[0]["content"] == QUESTION

    with TestClient(app(tmp_path)) as client:
        rows = {row["id"]: row for row in client.get("/api/conversations").json()}
        assert rows["legacy"]["custom_title"] == "Ôn bài Deep Learning"
        assert rows[other]["title"] == "Xin chào"
        assert client.delete(endpoint).status_code == 204
        assert client.get(endpoint + "/messages").status_code == 404
        assert history(client, other)[0]["content"] == "Xin chào"
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM messages WHERE conversation_id='legacy'").fetchone() == (0,)



def test_read_aloud_uses_only_stored_assistant_text_in_conversation(tmp_path):
    spoken = []

    def synthesize(text, voice_id, response_id, token):
        spoken.append(text)
        yield AudioChunk(b"first", "wav", 22050, 10, response_id, "first", 0, text[:20])
        yield AudioChunk(b"second", "wav", 22050, 10, response_id, "second", 1, text[20:])

    services = replace(load_services("mock"), synthesize=synthesize)
    with TestClient(app(tmp_path, services=services)) as client:
        cid, other = create(client), create(client)
        assert chat(client, cid, QUESTION).status_code == 200
        saved = history(client, cid)
        user, assistant = saved
        assert assistant["citations"]
        assert client.post(f"/api/conversations/{cid}/messages/{user['id']}/speech").status_code == 404
        assert client.post(f"/api/conversations/{other}/messages/{assistant['id']}/speech").status_code == 404
        response = client.post(f"/api/conversations/{cid}/messages/{assistant['id']}/speech")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        chunks = response.json()["chunks"]
        assert [chunk["sequence"] for chunk in chunks] == [0, 1]
        assert [b64decode(chunk["audio"]) for chunk in chunks] == [b"first", b"second"]
        assert spoken == [assistant["content"]]
        assert history(client, cid) == saved
