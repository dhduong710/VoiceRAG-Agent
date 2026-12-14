"""A missing B2 handoff must produce BLOCKED, never fake baseline scores."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def command():
    spec = importlib.util.spec_from_file_location("benchmark_repair", ROOT / "scripts/benchmark_repair.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_missing_handoff_blocks_before_model_or_metrics(tmp_path, monkeypatch):
    module = command()
    def forbidden(*args, **kwargs): pytest.fail("No model may be loaded before B2 inputs exist")
    monkeypatch.setattr(module, "RAGService", forbidden)
    monkeypatch.setattr(module, "environment", lambda _: {"scope": "unit"})
    out = tmp_path / "blocked"
    monkeypatch.setattr(sys, "argv", ["benchmark_repair.py", "--out", str(out)])
    assert module.main() == 2
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "B2_BLOCKED" and report["real_b2_executed"] is False and report["m6_complete"] is False
    assert not (out / "predictions.jsonl").exists() and not (out / "paired_b1_b2.csv").exists()


def test_existing_repair_report_is_not_overwritten(tmp_path, monkeypatch):
    module = command(); sentinel = tmp_path / "report.json"; sentinel.write_text("preserve")
    monkeypatch.setattr(sys, "argv", ["benchmark_repair.py", "--out", str(tmp_path)])
    with pytest.raises(SystemExit): module.main()
    assert sentinel.read_text() == "preserve"
