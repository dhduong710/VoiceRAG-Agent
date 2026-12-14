"""M7 validation-only cached dense ablation; never fine-tunes or changes runtime."""
import argparse
import json
from pathlib import Path

from voicerag.rag.ablation import fine_tune_decision, load_cache, run_ablation, variants
from voicerag.rag.config import ROOT, load_settings
from voicerag.rag.diagnostics import environment, run_directory
from voicerag.rag.eval_data import DatasetBlocked
from voicerag.rag.index import file_hash
from voicerag.rag.service import RAGService


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-run", type=Path)
    p.add_argument("--scope", choices=("official", "fixture"), default="official")
    p.add_argument("--config", type=Path, default=ROOT / "configs/rag.yaml")
    p.add_argument("--plan", type=Path, default=ROOT / "evaluation/retrieval/ablation_plan.json")
    p.add_argument("--data-root", type=Path, default=ROOT / "data", help="Prerequisite inventory only, never mined/trained")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out:
        try: a.out.mkdir(parents=True, exist_ok=False)
        except FileExistsError: p.error("Refusing to overwrite run output")
        out = a.out
    else: out = run_directory(ROOT / "artifacts/runs/tv3-m7", a.scope)
    report = {"status": "failed", "m7_complete": False, "training_executed": False}
    manifest = {"environment": environment(ROOT), "scope": a.scope,
                "data_root": str(a.data_root.resolve()),
                "inputs": {name: {"path": str(path.resolve()), "sha256": file_hash(path) if path.is_file() else None}
                           for name, path in {"rag_config": a.config, "plan": a.plan}.items()}}
    try:
        plan = json.loads(a.plan.read_text(encoding="utf-8")); variants(plan)
        if a.base_run is None or not (a.base_run / "report.json").is_file():
            raise DatasetBlocked(["M7 needs a locked official validation B0/B1 cache; fixture does not replace it"])
        # Refuse test before index/model construction and before predictions read.
        preflight = json.loads((a.base_run / "report.json").read_text(encoding="utf-8"))
        if preflight.get("split") not in {"val", "validation"}:
            raise DatasetBlocked(["Ablation on test is prohibited; choose validation"])
        runtime = RAGService(load_settings(a.config))
        ready = runtime.readiness(warm_model=False)
        index = runtime._load().index
        source, rows = load_cache(a.base_run, scope=a.scope, index_manifest=index.manifest,
                                  index_rows=index.rows, rag_config_hash=file_hash(a.config))
        no_go = fine_tune_decision(source, data_root=a.data_root, training_source=ROOT / "src/voicerag/rag/training.py")
        report = run_ablation(out, source, rows, plan, no_go=no_go)
        report["index_validation"] = ready
        manifest.update(source_report={"path": str((a.base_run / "report.json").resolve()), "sha256": file_hash(a.base_run / "report.json")},
                        source_predictions_sha256=file_hash(a.base_run / "predictions.jsonl"),
                        index_manifest=index.manifest, runtime_modified=False, training_executed=False)
    except DatasetBlocked as exc:
        report.update(status="M7_BLOCKED", blockers=exc.reasons)
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
    finally:
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": report["status"], "m7_complete": False, "report": str(out / "report.json")}))
    return 2 if report["status"] == "M7_BLOCKED" else int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
