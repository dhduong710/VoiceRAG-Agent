"""Prepare scripted B2 records and real retrieval replay; never a TV4 method."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from voicerag.rag.config import ROOT
from voicerag.rag.diagnostics import run_directory
from voicerag.rag.index import file_hash
from voicerag.rag.repair_eval import digest_text, eligible


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    out = a.out.resolve() if a.out else run_directory(ROOT / "artifacts/runs/tv3-m6", "fixture-smoke")
    if a.out: out.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "USE_TORCH": "1", "PYTHONIOENCODING": "utf-8"}

    def command(name, args):
        try:
            result = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, encoding="utf-8", timeout=400)
            (out / (name + ".stdout.log")).write_text(result.stdout, encoding="utf-8")
            (out / (name + ".stderr.log")).write_text(result.stderr, encoding="utf-8")
            if result.returncode: raise RuntimeError(f"{name} failed, see logs: {result.returncode}")
        except subprocess.TimeoutExpired as exc:
            def decode(v): return v.decode("utf-8", "replace") if isinstance(v, bytes) else v or ""
            (out / (name + ".stdout.log")).write_text(decode(exc.stdout), encoding="utf-8")
            (out / (name + ".stderr.log")).write_text(decode(exc.stderr), encoding="utf-8")
            raise

    command("m5", [str(ROOT / "scripts/smoke_rag_m5.py"), "--out", str(out / "base")])
    base_run = out / "base/evaluation"
    command("support", [str(ROOT / "scripts/export_repair_support.py"), "--config", str(out / "base/rag.yaml"),
                         "--validation-run", str(base_run), "--out", str(out / "support")])
    spec_path = ROOT / "tests/fixtures/rag_m6/repairs.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    base = json.loads((base_run / "report.json").read_text(encoding="utf-8"))
    source = [json.loads(line) for line in (base_run / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    records = []
    for row in source:
        if row["baseline"] != "B1" or not eligible(row): continue
        decision = spec["decisions"].get(row["audio_id"])
        if decision is None: continue
        mode = decision["decision"]
        records.append({"question_id": row["question_id"], "audio_id": row["audio_id"], "method_id": spec["method_id"],
                        "original_transcript": row["transcript"], "original_transcript_sha256": digest_text(row["transcript"]),
                        "repaired_query": row["transcript"] if mode == "keep" else decision["query"],
                        "decision": mode, "reason": decision["reason"], "status": "ok", "elapsed_ms": None,
                        "action": "clarify" if mode == "clarify" else "answer", "route": "clarify" if mode == "clarify" else "document"})
    outputs = out / "scripted_repairs.jsonl"
    outputs.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    bank = json.loads((out / "support/bank_manifest.json").read_text(encoding="utf-8"))
    adapter = ROOT / "runtime/tv3-m1/integration-baseline/VoiceRAG-Agent-feature-tv6-integration/src/voicerag/agent/orchestrator.py"
    lock = {"schema_version": 1, "scope": "fixture", "status": "scripted_fixture_only", "execution": "replay_scripted_fixture",
            "split": base["split"], "base_identity": base["dataset_identity"], "base_predictions_sha256": base["output_sha256"]["predictions.jsonl"],
            "method_id": spec["method_id"], "tv4_revision": "scripted_fixture_no_owner_repair",
            "tv6_revision": "b1fdfef641b3109b96af7b196c82bd7104dad613", "adapter_file_sha256": file_hash(adapter),
            "method_config_sha256": file_hash(spec_path), "term_bank_sha256": bank["term_file_sha256"],
            "repair_outputs_sha256": file_hash(outputs), "adapter_review_record": ""}
    lock_path = out / "repair_lock.json"; lock_path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    command("replay", [str(ROOT / "scripts/benchmark_repair.py"), "--scope", "fixture", "--base-run", str(base_run),
                       "--config", str(out / "base/rag.yaml"), "--repairs", str(outputs), "--repair-lock", str(lock_path),
                       "--bank-manifest", str(out / "support/bank_manifest.json"), "--out", str(out / "evaluation")])
    report = json.loads((out / "evaluation/report.json").read_text(encoding="utf-8"))
    print(json.dumps({"status": report["status"], "m6_complete": False, "real_b2_executed": False, "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
