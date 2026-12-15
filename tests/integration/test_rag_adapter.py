"""TV6 wiring of the TV3 retrieval service: warm-up, health and real-mode factory."""
import threading
import time

from fastapi.testclient import TestClient

from voicerag.agent.mock import MockServices
from voicerag.agent.rag_adapter import RealRAG
from voicerag.agent.services import Services, without_documents
from voicerag.api.main import Settings, create_app
from voicerag.common.errors import ErrorCode, VoiceRAGError


def make_services(rag):
    demo = MockServices()
    return Services(demo.feed, demo.transcribe, rag.retrieve, demo.prepare_query,
                    demo.respond_prepared, demo.synthesize, rag=rag)


def wait_for(client, states, timeout=5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        rag = client.get("/api/health").json()["rag"]
        if rag["state"] in states:
            return rag
        time.sleep(0.02)
    raise AssertionError("RAG state did not settle")


def settings(tmp_path):
    return Settings(db=tmp_path / "chat.sqlite3", log=tmp_path / "turns.jsonl")


def test_warmup_reports_ready_with_row_count():
    rag = RealRAG(retrieve=lambda q, k: [], check_ready=lambda warm_model: {"rows": 660})
    assert rag.status()["state"] == "idle"
    rag.warmup()
    status = rag.status()
    assert status["state"] == "ready" and status["rows"] == 660 and status["warmup_ms"] is not None


def test_failed_warmup_is_reported_without_crashing():
    def broken(warm_model):
        raise VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE, "RAG index/model is missing")

    rag = RealRAG(retrieve=lambda q, k: [], check_ready=broken)
    rag.warmup()
    assert rag.status()["state"] == "failed" and "missing" in rag.status()["error"]


def test_health_reports_background_warmup(tmp_path):
    gate = threading.Event()

    def check_ready(warm_model):
        gate.wait(5)
        return {"rows": 3}

    rag = RealRAG(retrieve=lambda q, k: [], check_ready=check_ready)
    with TestClient(create_app(settings(tmp_path), make_services(rag))) as client:
        assert client.get("/api/health").json()["rag"]["state"] == "loading"
        gate.set()
        assert wait_for(client, {"ready", "failed"})["state"] == "ready"


def test_health_reports_fixture_retrieval_without_rag(tmp_path):
    with TestClient(create_app(settings(tmp_path))) as client:
        assert client.get("/api/health").json()["rag"] == {"backend": "fixture", "state": "ready"}


def test_without_documents_hides_rag_status():
    rag = RealRAG(retrieve=lambda q, k: [], check_ready=lambda warm_model: {})
    assert without_documents(make_services(rag)).rag is None


def test_retrieve_delegates_to_tv3_service():
    seen = []
    rag = RealRAG(retrieve=lambda q, k: seen.append((q, k)) or ["passage"], check_ready=lambda warm_model: {})
    assert rag.retrieve("overfitting", 5) == ["passage"] and seen == [("overfitting", 5)]


def test_real_mode_uses_tv3_retrieval():
    import pytest

    pytest.importorskip("silero_vad")
    from voicerag.agent import services as module
    from voicerag.agent.asr_adapter import RealASR

    service = module.load_services("real", asr=RealASR(service=object()))
    assert isinstance(service.rag, RealRAG)
    assert service.retrieve == service.rag.retrieve


def test_health_names_the_models_in_use(tmp_path):
    from voicerag.agent.asr_adapter import RealASR

    asr_config = tmp_path / "asr.yaml"
    asr_config.write_text("model: small\n", encoding="utf-8")
    rag = RealRAG(retrieve=lambda q, k: [], check_ready=lambda warm_model: {})
    demo = MockServices()
    services = Services(demo.feed, demo.transcribe, rag.retrieve, demo.prepare_query,
                        demo.respond_prepared, demo.synthesize, asr=RealASR(asr_config), rag=rag)
    config = Settings(mode="real", db=tmp_path / "chat.sqlite3", log=tmp_path / "turns.jsonl", asr_warmup=False)
    with TestClient(create_app(config, services)) as client:
        models = client.get("/api/health").json()["models"]
    names = [m["name"] for m in models]
    assert names == ["Whisper small", "Qwen3-1.7B Q4_K_M", "Piper vi_VN-vais1000", "multilingual-e5-small + FAISS"]


def test_mock_health_lists_no_models(tmp_path):
    with TestClient(create_app(settings(tmp_path))) as client:
        assert client.get("/api/health").json()["models"] == []
