"""CLI for TV3 M5 validation and retrieval-only evaluation."""
import argparse
import json
from pathlib import Path

from voicerag.rag.config import ROOT, load_settings
from voicerag.rag.diagnostics import ResourceProbe, environment, run_directory
from voicerag.rag.eval_data import DatasetBlocked, INPUTS, evaluation_identity, load_dataset, require_validation_report
from voicerag.rag.eval_run import run_evaluation
from voicerag.rag.index import file_hash
from voicerag.rag.service import RAGService


def main(argv=None, *, validate_only=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--config", type=Path, default=ROOT / "configs/rag.yaml")
    p.add_argument("--lock", type=Path)
    p.add_argument("--scope", choices=("official", "fixture"), default="official")
    p.add_argument("--split", choices=("val", "validation", "test"), default="validation")
    p.add_argument("--asr-model", help="Exact TV2 model_id, also checked against locked revision/decoder settings")
    p.add_argument("--validation-report", type=Path)
    p.add_argument("--out", type=Path, help="New output directory; existing directories are never overwritten")
    a = p.parse_args(argv)
    if a.out:
        try: a.out.mkdir(parents=True, exist_ok=False)
        except FileExistsError: p.error("Refusing to overwrite output directory")
        out = a.out
    else:
        out = run_directory(ROOT / "artifacts/runs/tv3-m5", "validate" if validate_only else a.scope)
    report = {"schema_version": 1, "status": "failed", "m5_complete": False, "scope": a.scope,
              "split": a.split, "coverage_complete": False, "validation_only": validate_only}
    paths = {name: a.data_dir / rel for name, rel in INPUTS.items()}
    lock_path = a.lock or a.data_dir / "retrieval/evaluation_lock.json"
    manifest = {"request": {"scope": a.scope, "split": a.split, "asr_model": a.asr_model},
                "inputs": {name: {"path": str(path.resolve()), "sha256": file_hash(path) if path.is_file() else None}
                           for name, path in {**paths, "lock": lock_path, "rag_config": a.config,
                                               **({"validation_report": a.validation_report} if a.validation_report else {})}.items()},
                "environment": environment(ROOT)}
    try:
        missing = ["missing:" + INPUTS[name] for name, path in paths.items() if not path.is_file()]
        if not lock_path.is_file(): missing.append("missing:reviewed evaluation_lock.json")
        if not a.asr_model: missing.append("exact ASR model_id not supplied")
        if missing: raise DatasetBlocked(missing)
        settings = load_settings(a.config)
        runtime = RAGService(settings)
        # Only validates the actual index; no model inference before labels/split
        # and lock checks pass. This does not declare a candidate frozen.
        index_phase = runtime.readiness(warm_model=False)
        loaded = runtime._load().index
        dataset = load_dataset(a.data_dir, index_manifest=loaded.manifest, index_rows=loaded.rows,
                               split=a.split, model_id=a.asr_model, scope=a.scope, lock_path=lock_path,
                               retrieval_policy={"search_k": 10, "min_score": settings.min_score,
                                                 "threshold_validation_id": settings.threshold_validation_id},
                               rag_config_sha256=file_hash(a.config))
        require_validation_report(a.validation_report, dataset)
        report.update(status="inputs_valid", join_coverage=dataset.coverage,
                      dataset_identity=evaluation_identity(dataset))
        manifest.update(index_manifest=loaded.manifest, evaluation_lock=dataset.lock)
        (out / "join_coverage.json").write_text(json.dumps(dataset.coverage, ensure_ascii=False, indent=2), encoding="utf-8")
        if not validate_only:
            with ResourceProbe() as memory:
                unavailable = None
                try:
                    cold = runtime.readiness()
                except Exception as exc:
                    # The index/data lock is already verified. Retain an explicit
                    # error for every eligible query without retrying a broken
                    # or memory-starved model for every row.
                    unavailable = {"error_type": type(exc).__name__,
                                   "error_code": getattr(getattr(exc, "code", None), "value", None)}
                    cold = {"state": "failed", **unavailable}
                report = run_evaluation(settings, dataset, runtime, out, cold_phase=cold, index_phase=index_phase,
                                        backend_unavailable=unavailable)
            report["memory"] = memory.result
            report["memory"]["phase"] = "model warm-up plus evaluation; starts after index verification"
            report["validation_only"] = False
    except DatasetBlocked as exc:
        report.update(status="blocked_missing_or_unreleased_inputs", blockers=exc.reasons)
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
    finally:
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": report["status"], "m5_complete": report["m5_complete"], "report": str(out / "report.json")}, ensure_ascii=False))
    if report["status"].startswith("blocked"): return 2
    return int(report["status"] == "failed" or report["status"] == "completed_with_errors")
