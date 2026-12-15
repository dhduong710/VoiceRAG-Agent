"""M6 offline and TV6 boundary fixtures; true repair remains blocked."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def available():
    from voicerag.rag.config import REVISION
    return ((ROOT / "models/rag/hub/models--intfloat--multilingual-e5-small/snapshots" / REVISION / "model.safetensors").is_file()
            and (ROOT / "runtime/tv3-m1/integration-baseline/VoiceRAG-Agent-feature-tv6-integration/src/voicerag/agent/orchestrator.py").is_file())


def test_scripted_b2_replay_has_full_pairs_and_does_not_select_a_real_method(tmp_path):
    if not available(): pytest.skip("Explicit local E5 + TV6 snapshot needed")
    out = tmp_path / "fixture"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/smoke_rag_m6.py"), "--out", str(out)], cwd=ROOT,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True, encoding="utf-8", timeout=650)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((out / "evaluation/report.json").read_text(encoding="utf-8"))
    assert report["status"] == "fixture_replay_completed" and report["m6_complete"] is False and report["real_b2_executed"] is False
    assert report["b1_pairs"] == report["b2_pairs"] == 10 and report["all_pairs_accounted"] is True
    assert report["b0_observations_reused"] == 4 and report["b2_latency"]["actual_calls"] == 5
    assert report["clarify_pairs"] == report["missing_repair_pairs"] == 1
    assert report["semantic_audit"]["pending"] == 2 and report["semantic_audit"]["wrong_rate_on_known_judgments"] is None
    assert report["selection"]["decision"] == "retain_B1_default"
    rows = [json.loads(line) for line in (out / "evaluation/predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 24
    b1 = {(r["question_id"], r["audio_id"]): r for r in rows if r["baseline"] == "B1"}
    assert all(r["transcript"] == b1[(r["question_id"], r["audio_id"])]["transcript"] for r in rows if r["baseline"] == "B2")


def test_actual_tv6_b2_boundary_preserves_transcript_and_real_handoff_stays_blocked(tmp_path):
    if not available(): pytest.skip("Explicit local E5 + TV6 snapshot needed")
    for mode, code, status in (("fixture", 0, "scripted_boundary_passed"), ("real", 2, "B2_BLOCKED")):
        out = tmp_path / mode
        result = subprocess.run([sys.executable, str(ROOT / "scripts/probe_b2_pipeline.py"), "--mode", mode, "--out", str(out)],
                                cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True, encoding="utf-8", timeout=220)
        assert result.returncode == code, result.stdout + result.stderr
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        assert report["status"] == status and report["m6_complete"] is False and report["real_b2_executed"] is False
        if mode == "fixture": assert len(report["traces"]) == 3 and all(r["status"] == "passed" for r in report["traces"])
