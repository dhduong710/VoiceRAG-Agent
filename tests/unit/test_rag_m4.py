"""M4 gate safeguards: do not confuse inventory/mocks/filtered citations with real QA."""
from dataclasses import replace
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import wave

import pytest

from voicerag.common.schemas import Answer, Passage

ROOT = Path(__file__).resolve().parents[2]


def worker():
    spec = importlib.util.spec_from_file_location("m4_worker", ROOT / "scripts/_rag_m4_worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_raw_citation_audit_rejects_unknown_id_and_changed_metadata():
    module = worker()
    p = Passage("synthetic", "doc", 1, "Synthetic evidence", 0.5)
    assert module.invalid_citation_ids(Answer("Synthetic", [p]), [p]) == []
    assert module.invalid_citation_ids(Answer("Synthetic", [replace(p, page=2)]), [p]) == [p.chunk_id]
    forged = replace(p, chunk_id="forged")
    assert module.invalid_citation_ids(Answer("Synthetic", [forged]), [p]) == ["forged"]


def test_real_preflight_reports_all_missing_inputs_without_contacting_nonlocal_url(tmp_path, monkeypatch):
    module = worker()
    monkeypatch.setattr(module, "find_spec", lambda _: None)
    def forbidden(*args, **kwargs): pytest.fail("Invalid URL must not be contacted")
    monkeypatch.setattr(module, "build_opener", forbidden)
    args = SimpleNamespace(tts_model_dir=tmp_path, asr_config=None, tv6_root=tmp_path,
                           llm_url="https://example.com", audio_dir=None)
    result = module.real_preflight(args, [{"id": "V01", "channel": "voice"}])
    assert result["ready"] is False
    assert {"missing_dependency:piper", "missing_dependency:faster_whisper", "asr_config_unavailable",
            "llm_url_must_be_local_http", "missing_or_invalid_audio:V01"} <= set(result["blockers"])
    # Scripted-VAD tests must work without importing optional real-VAD dependencies.
    audit = module.factory_wiring(forbidden, None, mode="service-test", llm_path=tmp_path, asr_config=None)
    assert audit["state"] == "not_checked" and "Silero" in audit["reason"]


def test_audio_fixture_must_have_real_pcm_input_shape(tmp_path):
    module = worker()
    path = tmp_path / "fixture.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000); f.writeframes(bytes(3200))
    assert module.audio_pcm(path) == bytes(3200)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2); f.setsampwidth(2); f.setframerate(16000); f.writeframes(bytes(3200))
    with pytest.raises(ValueError, match="PCM16 mono"):
        module.audio_pcm(path)


def test_m4_catalog_has_eleven_cases_and_forces_document_route_for_outside_queries():
    import json
    cases = json.loads((ROOT / "tests/fixtures/rag_m4/cases.json").read_text(encoding="utf-8"))
    assert len(cases) == len({r["id"] for r in cases}) == 11
    assert {r["id"] for r in cases if r["kind"] == "outside"} == {"O01", "O02"}
    assert all(r["query"].startswith(("Theo tài liệu", "Theo lecture")) for r in cases if r["kind"] == "outside")


def test_real_preflight_missing_yaml_reports_dependency_instead_of_crashing(tmp_path, monkeypatch):
    import builtins
    module = worker()
    original_import = builtins.__import__
    def missing_yaml(name, *args, **kwargs):
        if name == "yaml": raise ImportError("Synthetic missing optional dependency")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", missing_yaml)
    monkeypatch.setattr(module, "find_spec", lambda _: None)
    args = SimpleNamespace(tts_model_dir=tmp_path, asr_config=None, tv6_root=tmp_path,
                           llm_url="https://example.com", audio_dir=None)
    result = module.real_preflight(args, [])
    assert result["ready"] is False
    assert {"missing_dependency:PyYAML", "asr_config_unavailable"} <= set(result["blockers"])


def test_whole_worker_timeout_preserves_partial_logs_and_never_completes_m4(tmp_path, monkeypatch):
    import json
    import subprocess
    import sys
    spec = importlib.util.spec_from_file_location("m4_launcher", ROOT / "scripts/smoke_rag_m4.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("synthetic child", 1, output=b"checkpoint", stderr=b"partial diagnostic")
    monkeypatch.setattr(module.subprocess, "run", timeout)
    monkeypatch.setattr(sys, "argv", ["smoke_rag_m4.py", "--mode", "service-test", "--runs-dir", str(tmp_path), "--timeout", "1"])
    assert module.main() == 124
    out = next(tmp_path.glob("service-test-*"))
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["m4_complete"] is False and report["whole_worker_timeout_s"] == 1
    assert (out / "stdout.log").read_text() == "checkpoint"
    assert (out / "stderr.log").read_text() == "partial diagnostic"
