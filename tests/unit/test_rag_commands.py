"""Command reporting regression; no model, index or real query inference."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("psutil", reason="RAG command diagnostics dependency")


def test_reload_call_failure_is_counted_in_probe_report(tmp_path, monkeypatch):
    from voicerag.rag.config import RAGSettings

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("rag_probe_command", root / "scripts/benchmark_retrieval.py")
    command = importlib.util.module_from_spec(spec); spec.loader.exec_module(command)
    config = tmp_path / "config.yaml"; config.write_text("test fixture", encoding="utf-8")
    queries = tmp_path / "queries.jsonl"
    queries.write_text(json.dumps({"query_id": "fixture", "query": "synthetic query"}) + "\n", encoding="utf-8")
    settings = RAGSettings(tmp_path, tmp_path, "pilot_test", "a" * 64)
    monkeypatch.setattr(command, "load_settings", lambda _: settings)

    class FakeService:
        calls = 0
        def __init__(self, _): pass
        def retrieve(self, query, k):
            type(self).calls += 1
            if type(self).calls == 3: raise RuntimeError("synthetic reload failure")
            return []
        def diagnostics(self): return {"last_timings": {"encode_ms": 0.0, "search_ms": 0.0}}

    monkeypatch.setattr(command, "RAGService", FakeService)
    monkeypatch.setattr(command, "environment", lambda _: {"scope": "test_only"})
    monkeypatch.setattr(sys, "argv", ["benchmark_retrieval.py", "--config", str(config), "--queries", str(queries),
                                     "--repeats", "1", "--check-reload", "--runs-dir", str(tmp_path / "runs")])
    with pytest.raises(ValueError, match="Reload changed"):
        command.main()
    report = json.loads(next((tmp_path / "runs").glob("*/report.json")).read_text(encoding="utf-8"))
    assert report["status"] == "failed" and report["failed_n"] == 1
    assert report["error"]["type"] == "ValueError"
