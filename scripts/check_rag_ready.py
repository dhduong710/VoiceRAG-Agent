"""Explicit TV3 readiness; this does not certify other modules or enable public QA."""
import argparse
import json
from pathlib import Path

from voicerag.rag.config import ROOT, load_settings
from voicerag.rag.diagnostics import run_directory
from voicerag.rag.service import RAGService


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/rag.yaml")
    parser.add_argument("--index-only", action="store_true", help="Validate index only; does not certify model readiness")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "artifacts/runs/tv3-m4")
    args = parser.parse_args()
    out = run_directory(args.runs_dir, "readiness")
    report = {"status": "failed", "scope": "RAG only, not M4 end-to-end"}
    try:
        report["rag"] = RAGService(load_settings(args.config)).readiness(warm_model=not args.index_only)
        report["status"] = report["rag"]["state"]
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "code": getattr(getattr(exc, "code", None), "value", None)}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(out / "report.json")}))
    return int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
