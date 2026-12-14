"""Actual TV6 transport/storage and real RAG; missing model dependencies are explicit test doubles."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_m4_service_harness_never_claims_real_end_to_end(tmp_path):
    from voicerag.rag.config import ROOT, load_settings

    snapshot = ROOT / "runtime/tv3-m1/integration-baseline/VoiceRAG-Agent-feature-tv6-integration"
    if not snapshot.is_dir() or not (load_settings().index_dir / "manifest.json").is_file():
        pytest.skip("Explicit local TV6 snapshot and real index build required")
    result = subprocess.run([sys.executable, str(ROOT / "scripts/smoke_rag_m4.py"), "--mode", "service-test",
                             "--runs-dir", str(tmp_path), "--timeout", "150"], cwd=ROOT,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"}, text=True,
                            encoding="utf-8", capture_output=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(next(tmp_path.glob("service-test-*/report.json")).read_text(encoding="utf-8"))
    assert report["status"] == "standalone_passed" and report["m4_complete"] is False
    assert len(report["cases"]) == 22 and len(report["supplemental"]) == 4
    assert {c["corpus"] for c in report["cases"]} == {"fixture", "lecture"}
    assert all(c["status"] == "passed" for c in report["cases"] + report["supplemental"])
    assert all(not r["invalid_citations"] for c in report["cases"] for r in c["raw_answers_before_pipeline_filter"])
    outside = [c for c in report["cases"] if c["kind"] == "outside"]
    assert all(c["retrieval"][0]["passages"] for c in outside)  # No invented cutoff to force an empty result.
    assert all("scripted" in c["policy_scope"] for c in outside)
