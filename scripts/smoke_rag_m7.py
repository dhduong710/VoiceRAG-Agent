"""M7 fixture: real E5 source rankings, cached one-factor ablations, no training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from voicerag.rag.config import ROOT
from voicerag.rag.diagnostics import run_directory
from voicerag.rag.index import file_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    out = a.out.resolve() if a.out else run_directory(ROOT / "artifacts/runs/tv3-m7", "fixture-smoke")
    if a.out: out.mkdir(parents=True, exist_ok=False)
    original_config_hash = file_hash(ROOT / "configs/rag.yaml")
    # Capture the declared grid before producing or inspecting source metrics.
    plan = out / "declared_plan.json"
    plan.write_bytes((ROOT / "evaluation/retrieval/ablation_plan.json").read_bytes())
    env = {**os.environ, "USE_TORCH": "1", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
    commands = [("base", [str(ROOT / "scripts/smoke_rag_m5.py"), "--out", str(out / "base")]),
                ("ablation", [str(ROOT / "scripts/run_retrieval_ablation.py"), "--scope", "fixture", "--base-run", str(out / "base/evaluation"),
                              "--config", str(out / "base/rag.yaml"), "--plan", str(plan), "--out", str(out / "evaluation")])]
    for name, args in commands:
        try:
            result = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, encoding="utf-8", timeout=400)
            (out / (name + ".stdout.log")).write_text(result.stdout, encoding="utf-8")
            (out / (name + ".stderr.log")).write_text(result.stderr, encoding="utf-8")
            if result.returncode:
                print(json.dumps({"status": "failed", "stage": name, "exit": result.returncode, "out": str(out)}))
                return 1
        except subprocess.TimeoutExpired as exc:
            def decode(value): return value.decode("utf-8", "replace") if isinstance(value, bytes) else value or ""
            (out / (name + ".stdout.log")).write_text(decode(exc.stdout), encoding="utf-8")
            (out / (name + ".stderr.log")).write_text(decode(exc.stderr), encoding="utf-8")
            return 124
    assert file_hash(ROOT / "configs/rag.yaml") == original_config_hash
    report = json.loads((out / "evaluation/report.json").read_text(encoding="utf-8"))
    print(json.dumps({"status": report["status"], "variants": report["variants_n"], "m7_complete": False,
                      "training_executed": False, "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
