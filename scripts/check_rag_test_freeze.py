"""M8 pretest lock check only; no test, model inference or release approval."""
import argparse
import json
from pathlib import Path

from voicerag.rag.config import ROOT, load_settings
from voicerag.rag.diagnostics import environment, run_directory
from voicerag.rag.eval_data import DatasetBlocked
from voicerag.rag.handover import check_test_freeze
from voicerag.rag.index import file_hash
from voicerag.rag.service import RAGService


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/rag.yaml")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--freeze", type=Path, default=ROOT / "data/retrieval/test_freeze.json")
    p.add_argument("--cases", type=Path, default=ROOT / "data/retrieval/test_cases.jsonl")
    p.add_argument("--validation-report", type=Path)
    p.add_argument("--repair-validation-report", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out:
        try: a.out.mkdir(parents=True, exist_ok=False)
        except FileExistsError: p.error("Refusing to overwrite output")
        out = a.out
    else: out = run_directory(ROOT / "artifacts/runs/tv3-m8", "freeze-check")
    report = {"status": "failed", "m8_complete": False, "test_executed": False}
    try:
        if not a.freeze.is_file() or a.validation_report is None or a.repair_validation_report is None:
            raise DatasetBlocked(["Reviewed pretest freeze and both official validation reports missing; held-out test not opened"])
        # Reject drafts before loading runtime or touching any dataset file.
        declared = json.loads(a.freeze.read_text(encoding="utf-8-sig"))
        if declared.get("status") != "approved_for_test":
            raise DatasetBlocked(["Draft freeze is not approval to open held-out test"])
        runtime = RAGService(load_settings(a.config)); runtime.readiness(warm_model=False)
        report = check_test_freeze(a.freeze, data_root=a.data_dir, cases=a.cases,
            validation_report=a.validation_report, repair_validation_report=a.repair_validation_report,
            index_manifest=runtime._load().index.manifest, config_hash=file_hash(a.config), code_state=environment(ROOT))
    except DatasetBlocked as exc:
        report.update(status="M8_BLOCKED", blockers=exc.reasons)
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "m8_complete": False, "out": str(out)}))
    return 2 if report["status"] == "M8_BLOCKED" else int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
