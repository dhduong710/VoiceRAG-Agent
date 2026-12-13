"""Run TV3's private M4 harness against an unchanged local TV6 snapshot."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from voicerag.rag.config import ROOT
from voicerag.rag.diagnostics import run_directory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("service-test", "real"), required=True)
    p.add_argument("--tv6-root", type=Path, default=ROOT / "runtime/tv3-m1/integration-baseline/VoiceRAG-Agent-feature-tv6-integration")
    p.add_argument("--config", type=Path, default=ROOT / "configs/rag.yaml")
    p.add_argument("--audio-dir", type=Path)
    p.add_argument("--asr-config", type=Path)
    p.add_argument("--tts-model-dir", type=Path, default=ROOT / "models/tts")
    p.add_argument("--llm-url", default="http://127.0.0.1:8080")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "artifacts/runs/tv3-m4")
    p.add_argument("--timeout", type=int, default=900, help="Whole subprocess deadline, not a model stage timeout")
    a = p.parse_args()
    if a.timeout < 1:
        p.error("timeout must be positive")
    out = run_directory(a.runs_dir, a.mode)
    command = [sys.executable, str(ROOT / "scripts/_rag_m4_worker.py"), "--root", str(ROOT),
               "--tv6-root", str(a.tv6_root.resolve()), "--config", str(a.config.resolve()),
               "--out", str(out.resolve()), "--mode", a.mode, "--llm-url", a.llm_url,
               "--tts-model-dir", str(a.tts_model_dir.resolve())]
    for flag, value in (("--audio-dir", a.audio_dir), ("--asr-config", a.asr_config)):
        if value is not None:
            command.extend([flag, str(value.resolve())])
    env = {**os.environ, "PYTHONPATH": str(a.tv6_root.resolve() / "src"),
           "HF_HUB_OFFLINE": "1", "USE_TORCH": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        result = subprocess.run(command, cwd=ROOT, env=env, text=True, encoding="utf-8",
                                capture_output=True, timeout=a.timeout)
        (out / "stdout.log").write_text(result.stdout, encoding="utf-8")
        (out / "stderr.log").write_text(result.stderr, encoding="utf-8")
        code = result.returncode
    except subprocess.TimeoutExpired as exc:
        def decoded(value):
            return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""
        (out / "stdout.log").write_text(decoded(exc.stdout), encoding="utf-8")
        (out / "stderr.log").write_text(decoded(exc.stderr), encoding="utf-8")
        code = 124
    report_path = out / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    if code not in (0, 2) or not report:
        report.update(status="worker_failed", m4_complete=False, worker_exit=code)
        if code == 124:
            report["whole_worker_timeout_s"] = a.timeout
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": report.get("status"), "m4_complete": report.get("m4_complete"),
                      "report": str(report_path)}, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
