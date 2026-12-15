"""Optional M5 fixture execution: real retrieval, explicitly scripted B1, no official scores."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_m5_fixture_uses_real_top10_without_claiming_real_asr(tmp_path):
    from voicerag.rag.config import ROOT, REVISION
    snapshot = ROOT / "models/rag/hub/models--intfloat--multilingual-e5-small/snapshots" / REVISION
    if not (snapshot / "model.safetensors").is_file():
        pytest.skip("Explicit local E5 setup required; no downloads in tests")
    out = tmp_path / "m5-fixture"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/smoke_rag_m5.py"), "--out", str(out)],
                            cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                            capture_output=True, text=True, encoding="utf-8", timeout=400)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((out / "evaluation/report.json").read_text(encoding="utf-8"))
    setup = json.loads((out / "fixture_setup.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (out / "evaluation/predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert setup["real_audio_or_asr"] is False and setup["chunks"] == 12
    assert report["status"] == "fixture_completed" and report["m5_complete"] is False
    assert report["search_k"] == 10 and report["coverage_complete"] is True
    assert (report["actual_b0"], report["actual_b1"]) == (4, 10)
    assert (report["warm_latency"]["B0"]["actual_calls"], report["warm_latency"]["B1"]["actual_calls"]) == (4, 7)
    assert {r["status"] for r in rows} == {"ok", "asr_empty", "asr_no_speech", "missing_asr"}
    assert all(len(r["ranking"]) == 10 for r in rows if r["status"] == "ok")
    assert all(r["encode_ms"] is None for r in rows if r["status"] != "ok")
    assert all(r["mrr_at_10"] is None for r in rows if not r["answerable"])
    with (out / "evaluation/error_cases.csv").open(encoding="utf-8", newline="") as stream:
        errors = list(csv.DictReader(stream))
    assert len(errors) == report["error_analysis"]["all_error_cases_exported"]
