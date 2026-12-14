"""Private harness worker. Owner packages are imported only after the TV3 overlay."""
import argparse
from dataclasses import replace
from functools import partial
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import struct
from threading import Event
from time import perf_counter
from urllib.parse import urlsplit
from urllib.request import build_opener, ProxyHandler
import wave


def invalid_citation_ids(answer, passages):
    allowed = {p.chunk_id: p for p in passages}
    return [p.chunk_id for p in answer.citations if p.chunk_id not in allowed or p != allowed[p.chunk_id]]


def factory_wiring(load_services, public_retrieve, *, mode, llm_path, asr_config):
    if mode == "service-test" and find_spec("silero_vad") is None:
        return {"state": "not_checked", "reason": "optional Silero dependency absent; scripted VAD needs no Silero"}
    # The real factory is lazy: no ASR warm-up or generation is requested here.
    wired = load_services("real", llm_config=llm_path, asr_config=asr_config)
    assert wired.retrieve is public_retrieve and wired.asr.state == "idle"
    return {"state": "verified", "real_imports_tv3_public_retrieve": True,
            "asr_state_after_factory": wired.asr.state, "model_inference_performed": False}


def audio_pcm(path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getcomptype()) != (1, 2, 16000, "NONE"):
            raise ValueError("Audio must be uncompressed PCM16 mono 16 kHz")
        if not 0 < f.getnframes() <= 16000 * 30:
            raise ValueError("Audio must be nonempty and at most 30 seconds")
        return f.readframes(f.getnframes())


def real_preflight(a, cases):
    """Inventory only: no model download, fake fallback or public feature changes."""
    blockers = []
    for module in ("piper", "faster_whisper", "silero_vad"):
        if find_spec(module) is None:
            blockers.append("missing_dependency:" + module)
    for name in ("vi_VN-vais1000-medium.onnx", "vi_VN-vais1000-medium.onnx.json"):
        if not (a.tts_model_dir / name).is_file():
            blockers.append("missing_tts_file:" + name)
    asr_config = a.asr_config or a.tv6_root / "configs/asr_small.yaml"
    try:
        import yaml
        data = yaml.safe_load(asr_config.read_text(encoding="utf-8"))
        model = Path(data["model"])
        # Explicit local model paths make this harness offline and reproducible.
        if not model.is_absolute() or not all((model / n).is_file() for n in ("model.bin", "config.json", "tokenizer.json")):
            blockers.append("asr_config_requires_existing_absolute_local_model_dir")
    except ImportError:
        blockers.extend(("missing_dependency:PyYAML", "asr_config_unavailable"))
    except (OSError, KeyError, TypeError, ValueError):
        blockers.append("asr_config_unavailable")
    url = urlsplit(a.llm_url)
    if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}
            or url.username or url.password or url.path not in {"", "/"} or url.query or url.fragment):
        blockers.append("llm_url_must_be_local_http")
    else:
        try:
            with build_opener(ProxyHandler({})).open(a.llm_url.rstrip("/") + "/health", timeout=2) as response:
                if response.status != 200:
                    blockers.append("llm_health_not_ready")
        except OSError:
            blockers.append("llm_server_unavailable")
    required_audio = {c["id"] for c in cases if c["channel"] == "voice"} | {"F01-follow", "F01-anchor", "C01"}
    for key in sorted(required_audio):
        try:
            if a.audio_dir is None:
                raise FileNotFoundError()
            audio_pcm(a.audio_dir / (key + ".wav"))
        except (OSError, ValueError, EOFError, wave.Error):
            blockers.append("missing_or_invalid_audio:" + key)
    return {"ready": not blockers, "blockers": blockers, "asr_config": str(asr_config),
            "note": "Inventory/health only; true generation and synthesis are verified by real cases, not this check"}


def run(a):
    import voicerag.rag
    voicerag.rag.__path__ = [str(a.root / "src/voicerag/rag")]
    from fastapi.testclient import TestClient
    from voicerag.agent.services import Services, load_services
    from voicerag.api.main import Settings, create_app
    from voicerag.common.schemas import ASRResult, AudioChunk
    from voicerag.llm.backend import GenerationResult, LLMConfig
    from voicerag.llm.service import prepare_query, respond_prepared
    from voicerag.rag.config import load_settings
    from voicerag.rag.diagnostics import environment
    from voicerag.rag.embeddings import E5Encoder
    from voicerag.rag.index import file_hash, write_index
    from voicerag.rag.m1_fixture import load_fixture
    from voicerag.rag.service import RAGService
    import yaml

    cases = json.loads((a.root / "tests/fixtures/rag_m4/cases.json").read_text(encoding="utf-8"))
    report = {"status": "running", "m4_complete": False, "mode": a.mode,
              "environment": environment(a.root), "cases": [], "supplemental": []}

    def save():
        (a.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        if not (a.tv6_root / "src/voicerag/api/voice_ws.py").is_file():
            raise FileNotFoundError("Actual TV6 snapshot is required")
        app_config = yaml.safe_load((a.tv6_root / "configs/app.yaml").read_text(encoding="utf-8"))
        llm_path = a.tv6_root / "configs/llm.yaml"
        llm_config = LLMConfig.from_yaml(llm_path)
        timeout = float(app_config["model_stage_timeout_s"])
        if app_config["top_k"] != 5 or timeout <= 0:
            raise ValueError("M4 requires app top_k=5 and positive model stage timeout")
        report["config_audit"] = {"top_k": 5, "stage_timeout_s": app_config["stage_timeout_s"],
                                  "model_stage_timeout_s": timeout, "llm_timeout_s": llm_config.timeout_s,
                                  "llm_timeout_exceeds_pipeline": llm_config.timeout_s > timeout,
                                  "public_config_modified": False}
        owner_files = ["agent/services.py", "agent/orchestrator.py", "api/routes.py", "api/voice_ws.py",
                       "storage/conversations.py", "llm/service.py", "llm/router.py"]
        report["tv6_owner_sha256"] = {name: file_hash(a.tv6_root / "src/voicerag" / name) for name in owner_files}
        def input_identity(path):
            return {"path": str(path.resolve()), "sha256": file_hash(path) if path.is_file() else None}
        report["inputs"] = {"rag_config": input_identity(a.config),
                            "case_catalog": input_identity(a.root / "tests/fixtures/rag_m4/cases.json"),
                            "app_config": input_identity(a.tv6_root / "configs/app.yaml"),
                            "llm_config": input_identity(llm_path),
                            "asr_config": input_identity(a.asr_config or a.tv6_root / "configs/asr_small.yaml"),
                            "audio": {key: input_identity(a.audio_dir / (key + ".wav"))
                                      for key in ("V01", "V02", "G02", "F01-follow", "F01-anchor", "C01")} if a.audio_dir else {}}
        settings = load_settings(a.config)
        report["real_preflight"] = real_preflight(a, cases)
        if a.mode == "real" and not report["real_preflight"]["ready"]:
            report.update(status="blocked_missing_real_dependencies", scope="real integration not executed")
            report["cases"] = [{"id": c["id"], "status": "blocked", "reason": "real_preflight"} for c in cases]
            save()
            return 2

        from voicerag.rag.service import retrieve as public_retrieve
        report["factory_wiring"] = factory_wiring(load_services, public_retrieve, mode=a.mode,
                                                   llm_path=llm_path, asr_config=a.asr_config)

        encoder = E5Encoder(settings)
        lecture = RAGService(settings, encoder_factory=lambda _: encoder)
        report["readiness"] = lecture.readiness()
        fixture_path = a.root / "tests/fixtures/rag_m1/fixture.json"
        fixture = load_fixture(fixture_path)
        rows = [{**r, "row": i} for i, r in enumerate(sorted(fixture["chunks"], key=lambda r: r["chunk_id"]))]
        fixture_settings = replace(settings, corpus_id=fixture["corpus_id"], corpus_hash=file_hash(fixture_path),
                                   index_dir=a.out / "fixture-index")
        fixture_manifest = dict(corpus_id=fixture_settings.corpus_id, corpus_hash=fixture_settings.corpus_hash,
                                status="synthetic_fixture_only", scope="pilot", stats={"chunks": len(rows)},
                                files={"fixture.json": file_hash(fixture_path)}, processing={"synthetic": True})
        write_index(fixture_settings.index_dir, rows, encoder.encode_passages([r["text"] for r in rows]),
                    identity=encoder.identity, corpus_manifest=fixture_manifest, build_config={"M4_fixture_only": True})
        small = RAGService(fixture_settings, encoder_factory=lambda _: encoder)
        empty_settings = replace(fixture_settings, index_dir=a.out / "empty-index")
        import numpy as np
        write_index(empty_settings.index_dir, [], np.empty((0, 384), dtype=np.float32), identity=encoder.identity,
                    corpus_manifest={**fixture_manifest, "stats": {"chunks": 0}}, build_config={"M4_empty_miss_test": True})
        empty = RAGService(empty_settings, encoder_factory=lambda _: encoder)

        if a.mode == "service-test":
            report["components"] = {"RAG": "real E5 + FAISS", "TV4_policy": "actual owner code",
                "LLM": "scripted test backend, not generation", "VAD": "mock energy fixture",
                "ASR": "scripted transcript", "TTS": "synthetic silent WAV",
                "TV6_API_storage": "actual ASGI/WebSocket/SQLite", "playback": "protocol ACK simulated"}
        else:
            report["components"] = {"RAG": "real E5 + FAISS", "LLM": "actual local llama.cpp",
                "ASR": "actual TV2 local Whisper", "VAD": "actual TV1 Silero", "TTS": "actual TV5 Piper",
                "TV6_API_storage": "actual ASGI/WebSocket/SQLite", "playback": "protocol ACK simulated"}
            effective = yaml.safe_load(llm_path.read_text(encoding="utf-8"))
            effective.update(base_url=a.llm_url, timeout_s=min(llm_config.timeout_s, max(1, timeout - 5)))
            llm_path = a.out / "effective-llm.yaml"
            llm_path.write_text(yaml.safe_dump(effective), encoding="utf-8")
            report["inputs"]["effective_llm_config"] = input_identity(llm_path)
            report["inputs"]["tts_files"] = {name: input_identity(a.tts_model_dir / name)
                                               for name in ("vi_VN-vais1000-medium.onnx", "vi_VN-vais1000-medium.onnx.json")}
            report["config_audit"]["harness_effective_llm_timeout_s"] = effective["timeout_s"]
            os.environ["TTS_MODEL_DIR"] = str(a.tts_model_dir)
            os.environ["TTS_OUTPUT_DIR"] = str(a.out / "tts")
        report["scope"] = "standalone with dependency mocks" if a.mode == "service-test" else "private real integration harness"
        save()

        for corpus, runtime in (("fixture", small), ("lecture", lecture)):
            trace = {"id": "initializing"}
            fault = None
            release, entered, finished = Event(), Event(), Event()
            call_log, prepared_log, raw_answers = [], [], []

            class ScriptedBackend:
                config = llm_config

                def count_prompt_tokens(self, messages, cancel_token=None):
                    return len(messages) * 10  # Explicit test double; no context-budget validation claim.

                def generate(self, messages, cancel_token=None):
                    if messages[-1]["content"].startswith("{"):
                        evidence = json.loads(messages[-1]["content"])["EVIDENCE"]
                        answer = ({"action": "abstain", "answer": "Mình chưa có đủ căn cứ trong tài liệu.", "citations": []}
                                  if trace.get("kind") == "outside" else
                                  {"action": "answer", "answer": evidence[0]["text"][:200], "citations": [evidence[0]["id"]]})
                        text = json.dumps(answer, ensure_ascii=False)
                    else:
                        text = "Xin chào! Đây là phản hồi tổng hợp của bộ kiểm tra, không phải suy luận LLM."
                    return GenerationResult(text, 0, len(messages) * 10, 20, "stop")

            if a.mode == "service-test":
                demo = load_services("mock")
                def transcribe(segment, language_hint):
                    return ASRResult(trace["voice_transcript"], language_hint)
                def synthesize(text, voice_id, response_id, token):
                    data = io.BytesIO()
                    with wave.open(data, "wb") as f:
                        f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000); f.writeframes(bytes(3200))
                    yield AudioChunk(data.getvalue(), "wav", 16000, 100, response_id, "fixture-audio", 0, text)
                selected = Services(demo.feed, transcribe, runtime.retrieve, prepare_query,
                                    partial(respond_prepared, backend=ScriptedBackend()), synthesize)
            else:
                selected = load_services("real", llm_config=llm_path, asr_backend="real",
                                         asr_config=Path(report["real_preflight"]["asr_config"]), vad="silero")

            def retrieve(query, k):
                item = {"case_id": trace["id"], "query": query, "top_k": k, "fault": fault}
                call_log.append(item)
                current_fault = fault
                try:
                    if current_fault in {"timeout", "cancel"}:
                        entered.set()
                        if not release.wait(5):
                            raise TimeoutError("Harness release deadline")
                    target = (RAGService(replace(settings, index_dir=a.out / "deliberately-missing"))
                              if current_fault == "missing" else empty if current_fault == "empty" else runtime)
                    found = target.retrieve(query, k)
                    # Compare every returned field with the loaded mapping, not a gold page guess.
                    mapping = {r["chunk_id"]: r for r in target._retriever.index.rows}
                    for p in found:
                        row = mapping[p.chunk_id]
                        if (p.doc_id, p.page, p.text) != (row["doc_id"], row["page_start"], row["text"]):
                            raise AssertionError("Passage metadata differs from the actual mapping")
                    item["passages"] = [{"chunk_id": p.chunk_id, "doc_id": p.doc_id, "page": p.page, "score": p.score} for p in found]
                    return found
                finally:
                    if current_fault in {"timeout", "cancel"}:
                        finished.set()

            def prepare(transcript, history, confidence):
                value = selected.prepare_query(transcript, history, confidence)
                prepared_log.append({"case_id": trace["id"], "transcript": transcript, "route": value.route,
                                     "query": value.query, "history": [{"role": h.role, "content": h.content, "status": h.status} for h in history]})
                return value

            def respond(prepared, history, passages, token):
                value = selected.respond_prepared(prepared, history, passages, token)
                invalid = invalid_citation_ids(value, passages)
                raw_answers.append({"case_id": trace["id"], "transcript": prepared.transcript,
                                    "action": value.action, "citations": [p.chunk_id for p in value.citations],
                                    "invalid_citations": invalid})
                return value

            services = replace(selected, retrieve=retrieve, prepare_query=prepare, respond_prepared=respond)
            app = create_app(Settings(mode="mock" if a.mode == "service-test" else "real", db=a.out / (corpus + ".sqlite3"),
                                     log=a.out / (corpus + "-turns.jsonl"), timeout=timeout,
                                     top_k=5, documents=True, asr_warmup=False), services)
            with TestClient(app) as client:
                def create():
                    response = client.post("/api/conversations")
                    response.raise_for_status()
                    return response.json()["id"]

                def history(cid):
                    return client.get(f"/api/conversations/{cid}/messages").json()

                def text(cid, query):
                    response = client.post("/api/chat", json={"conversation_id": cid, "text": query})
                    payload = response.json()
                    trace.setdefault("turns", []).append({"channel": "text", "http_status": response.status_code, "response": payload})
                    return response.status_code, payload

                def voice(cid, query, audio_key, *, interrupt=False):
                    trace["voice_transcript"] = query
                    pcm = (struct.pack("<h", 2000) * 3200 if a.mode == "service-test" else audio_pcm(a.audio_dir / (audio_key + ".wav")))
                    events = []
                    with client.websocket_connect("/ws/voice/m4") as socket:
                        socket.send_json({"type": "start", "conversation_id": cid, "sample_rate": 16000})
                        socket.send_bytes(pcm); socket.send_json({"type": "end_input"})
                        for _ in range(500):
                            event = socket.receive_json()
                            # Turn payloads stay local; omit encoded audio bytes.
                            events.append({k: v for k, v in event.items() if k != "audio"})
                            if interrupt and event["type"] == "transcript":
                                if not entered.wait(5):
                                    raise AssertionError("Retrieval was not entered before cancellation")
                                socket.send_json({"type": "interrupt"})
                            elif event["type"] == "audio_chunk":
                                socket.send_json({"type": "playback_ack", **{k: event[k] for k in ("response_id", "segment_id", "sequence")}})
                            if event["type"] == "audio_end":
                                break
                        else:
                            raise AssertionError("Voice event bound exceeded")
                    trace.setdefault("turns", []).append({"channel": "voice", "events": events})
                    return events

                def successful(channel, cid, query, key):
                    if channel == "text":
                        code, payload = text(cid, query)
                        if code != 200: raise AssertionError("Expected successful text response")
                    else:
                        events = voice(cid, query, key)
                        if events[-1].get("status") != "completed" or any(e["type"] == "error" for e in events):
                            raise AssertionError("Expected completed voice turn")
                        payload = next(e for e in events if e["type"] == "answer_delta")
                    allowed = {p["chunk_id"] for p in call_log[-1].get("passages", [])} if payload["route"] == "document" else set()
                    assert all(p["chunk_id"] in allowed for p in payload["answer"]["citations"])
                    return payload

                for case in cases + [{"id": "M01", "kind": "empty", "channel": "text", "query": "Theo tài liệu, dropout là gì?"},
                                     {"id": "Q01", "kind": "clarify", "channel": "text", "query": "Adam là gì?"}]:
                    trace = {**case, "corpus": corpus, "status": "failed"}
                    log_start, prepared_start, raw_start = len(call_log), len(prepared_log), len(raw_answers)
                    cid = create()
                    trace["conversation_id"] = cid
                    fault = None
                    started = perf_counter()
                    try:
                        kind, query = case["kind"], case["query"]
                        if kind == "missing_index":
                            fault = "missing"
                            code, payload = text(cid, query)
                            assert code == 503 and payload["error"]["stage"] == "retrieve" and payload["error"]["code"] == "MODEL_UNAVAILABLE"
                            assert not history(cid) and len(raw_answers) == raw_start
                        elif kind == "timeout_cancel":
                            fault = "timeout"; entered.clear(); finished.clear(); release.clear()
                            app.state.pipeline.timeout_s = 0.05
                            code, payload = text(cid, query)
                            assert code == 504 and payload["error"]["stage"] == "retrieve" and payload["error"]["code"] == "TIMEOUT"
                            assert entered.is_set() and not history(cid)
                            release.set(); assert finished.wait(10)
                            assert call_log[-1].get("passages"), "Late timeout retrieval must really finish, not just raise"
                            assert len(raw_answers) == raw_start and not history(cid)
                            app.state.pipeline.timeout_s = timeout
                            fault = "cancel"; entered.clear(); finished.clear(); release.clear()
                            events = voice(cid, query, "C01", interrupt=True)
                            assert events[-1]["status"] == "interrupted"
                            assert not any(e["type"] in {"audio_chunk", "answer_delta", "message_committed"} for e in events)
                            release.set(); assert finished.wait(10)
                            assert call_log[-1].get("passages"), "Late cancelled retrieval must really finish, not just raise"
                            assert len(raw_answers) == raw_start
                            saved = history(cid)
                            assert len(saved) == 2 and saved[-1]["status"] == "interrupted" and saved[-1]["content"] == ""
                            fault = None
                            payload = successful("text", cid, "Xin chào!", "unused")
                            assert payload["route"] == "general" and len(history(cid)) == 4
                        elif kind == "follow_up":
                            anchor = cases[0]["query"]
                            successful("text", cid, anchor, "unused")
                            successful("voice", cid, query, "F01-follow")
                            assert call_log[-1]["query"] == anchor + "\n" + prepared_log[-1]["transcript"]
                            assert raw_answers[-1]["transcript"] == prepared_log[-1]["transcript"]
                            assert len(history(cid)) == 4
                            # Explicit voice anchor before the reverse-channel follow-up.
                            successful("voice", cid, cases[1]["query"], "F01-anchor")
                            voice_anchor = prepared_log[-1]["transcript"]
                            successful("text", cid, query, "unused")
                            assert call_log[-1]["query"] == voice_anchor + "\n" + query
                            assert len(history(cid)) == 8
                            isolated = successful("text", create(), query, "unused")
                            assert isolated["route"] == "clarify"
                        else:
                            if kind == "empty": fault = "empty"
                            payload = successful(case["channel"], cid, query, case["id"])
                            answer = payload["answer"]
                            if kind in {"general", "clarify"}:
                                assert len(call_log) == log_start and payload["route"] == kind and not answer["citations"]
                                assert answer["action"] == ("answer" if kind == "general" else "clarify")
                            else:
                                assert payload["route"] == "document" and len(call_log) == log_start + 1
                                assert call_log[-1]["top_k"] == 5 and call_log[-1]["query"] == prepared_log[-1]["query"]
                                assert raw_answers[-1]["transcript"] == prepared_log[-1]["transcript"]
                                if kind in {"outside", "empty"}:
                                    assert answer["action"] in {"abstain", "clarify"} and not answer["citations"]
                                else:
                                    assert answer["action"] == "answer" and answer["citations"]
                            if kind == "outside":
                                trace["policy_scope"] = "scripted LLM abstention only; real semantic policy not tested" if a.mode == "service-test" else "actual LLM response"
                            if kind == "empty":
                                assert call_log[-1]["passages"] == []
                        assert not any(r["invalid_citations"] for r in raw_answers[raw_start:])
                        trace["status"] = "passed"
                    except Exception as exc:
                        trace["error"] = {"type": type(exc).__name__, "message": str(exc)}
                    finally:
                        release.set()
                        app.state.pipeline.timeout_s = timeout
                        trace.update(elapsed_ms=(perf_counter() - started) * 1000,
                                     retrieval=call_log[log_start:], prepared=prepared_log[prepared_start:],
                                     raw_answers_before_pipeline_filter=raw_answers[raw_start:])
                        key = "supplemental" if case["id"] in {"M01", "Q01"} else "cases"
                        report[key].append(trace)
                        (a.out / (corpus + "-" + case["id"] + ".json")).write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
                        save()
            # Ensure the owner's nonblocking close has drained before leaving the harness.
            app.state.pipeline.worker.shutdown(wait=True)
        failed = [c for c in report["cases"] + report["supplemental"] if c["status"] != "passed"]
        report["status"] = "failed" if failed else "standalone_passed" if a.mode == "service-test" else "real_harness_passed"
        report["m4_complete"] = not failed and a.mode == "real"
        save()
        return int(bool(failed))
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)}, m4_complete=False)
        save()
        return 1


if __name__ == "__main__":
    import faulthandler
    faulthandler.enable()
    p = argparse.ArgumentParser()
    for name in ("root", "tv6-root", "config", "out", "tts-model-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("audio-dir", "asr-config"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--mode", choices=("service-test", "real"), required=True)
    p.add_argument("--llm-url", required=True)
    raise SystemExit(run(p.parse_args()))
