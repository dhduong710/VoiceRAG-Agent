"""M7 real dense fixture cache with explicitly synthetic ASR and no fine-tuning."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_m7_fixture_runs_eight_controlled_variants_without_training_or_default_changes(tmp_path):
    from voicerag.rag.config import ROOT, REVISION
    from voicerag.rag.index import file_hash
    model = ROOT / "models/rag/hub/models--intfloat--multilingual-e5-small/snapshots" / REVISION / "model.safetensors"
    if not model.is_file(): pytest.skip("Explicit local E5 model setup required")
    before = file_hash(ROOT / "configs/rag.yaml")
    out = tmp_path / "fixture"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/smoke_rag_m7.py"), "--out", str(out)], cwd=ROOT,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True, encoding="utf-8", timeout=650)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((out / "evaluation/report.json").read_text(encoding="utf-8"))
    assert report["status"] == "fixture_ablation_completed" and report["variants_n"] == 8
    assert report["source_observations"] == 14 and report["derived_observations"] == 112 and report["all_source_cases_retained"]
    assert report["training_executed"] is False and report["fine_tuning_decision"] == "NO_GO" and report["m7_complete"] is False
    assert report["latency"]["new_query_calls"] == 0
    assert report["selection"] == {"decision": "retain_baseline", "k": 5, "min_score": None, "reason": report["selection"]["reason"]}
    assert file_hash(ROOT / "configs/rag.yaml") == before
    with (out / "evaluation/ablation.csv").open(encoding="utf-8", newline="") as stream: rows = list(csv.DictReader(stream))
    assert rows and "mrr_at_k" in rows[0] and "mrr_at_10" not in rows[0]
