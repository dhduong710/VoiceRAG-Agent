"""M6 paired B1/B2 replay. Does not provide or execute a TV4 repair algorithm."""
import argparse
import json
from pathlib import Path

from voicerag.rag.config import ROOT, load_settings
from voicerag.rag.diagnostics import ResourceProbe, environment, run_directory
from voicerag.rag.eval_data import DatasetBlocked
from voicerag.rag.index import file_hash
from voicerag.rag.repair_eval import load_base, load_repairs, replay, write_replay
from voicerag.rag.service import RAGService


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=("official", "fixture"), default="official")
    p.add_argument("--config", type=Path, default=ROOT / "configs/rag.yaml")
    p.add_argument("--base-run", type=Path)
    p.add_argument("--repairs", type=Path)
    p.add_argument("--repair-lock", type=Path)
    p.add_argument("--bank-manifest", type=Path)
    p.add_argument("--semantic-review", type=Path)
    p.add_argument("--validation-report", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out:
        try: a.out.mkdir(parents=True, exist_ok=False)
        except FileExistsError: p.error("Refusing to overwrite run output")
        out = a.out
    else: out = run_directory(ROOT / "artifacts/runs/tv3-m6", a.scope + "-replay")
    report = {"status": "failed", "m6_complete": False, "real_b2_executed": False}
    paths = {name: getattr(a, name) for name in ("config", "repairs", "repair_lock", "bank_manifest", "semantic_review", "validation_report")}
    manifest = {"environment": environment(ROOT), "scope": a.scope, "execution": "recorded_replay_only",
                "base_run": str(a.base_run) if a.base_run else None,
                "inputs": {name: {"path": str(path.resolve()), "sha256": file_hash(path) if path.is_file() else None}
                           for name, path in paths.items() if path is not None}}
    try:
        missing = ["missing:" + name for name in ("repairs", "repair_lock", "bank_manifest") if paths[name] is None or not paths[name].is_file()]
        if a.base_run is None or not (a.base_run / "report.json").is_file(): missing.append("missing:locked B0/B1 validation run")
        if missing: raise DatasetBlocked(missing + ["TV4 query repair and TV6 real adapter are pending in supplied snapshots"])
        runtime = RAGService(load_settings(a.config))
        index_phase = runtime.readiness(warm_model=False)
        loaded = runtime._load().index
        base, base_rows = load_base(a.base_run, scope=a.scope, config_hash=file_hash(a.config), index_id=loaded.manifest["index_id"])
        bank = json.loads(a.bank_manifest.read_text(encoding="utf-8"))
        if file_hash(a.bank_manifest.parent / "term_candidates.jsonl") != bank["term_file_sha256"]:
            raise ValueError("Corpus term bank file checksum mismatch")
        b1 = [r for r in base_rows if r["baseline"] == "B1"]
        lock, records = load_repairs(a.repairs, a.repair_lock, base_report=base, b1=b1, bank_manifest=bank,
                                     scope=a.scope, validation_report=a.validation_report)
        manifest.update(base_report_sha256=file_hash(a.base_run / "report.json"),
                        base_predictions_sha256=file_hash(a.base_run / "predictions.jsonl"),
                        index_manifest=loaded.manifest, repair_lock=lock, bank_manifest=bank)
        with ResourceProbe() as memory:
            unavailable = None
            try: cold = runtime.readiness()
            except Exception as exc:
                unavailable = {"error_type": type(exc).__name__, "error_code": getattr(getattr(exc, "code", None), "value", None)}
                cold = {"state": "failed", **unavailable}
            b2, audit = replay(b1, records, runtime.retrieve, index_rows=loaded.rows, diagnostics=runtime.diagnostics, backend_unavailable=unavailable)
            report = write_replay(out, base, base_rows, b2, audit, lock, review_path=a.semantic_review)
        # Include the original B0 controls without executing them again.
        import csv
        from voicerag.rag.eval_run import write_csv
        with (a.base_run / "summary.csv").open(encoding="utf-8", newline="") as stream:
            controls = [r for r in csv.DictReader(stream) if r["baseline"] == "B0"]
        with (out / "paired_b1_b2.csv").open(encoding="utf-8", newline="") as stream:
            paired = list(csv.DictReader(stream))
        fields = list(dict.fromkeys(k for r in controls + paired for k in r))
        write_csv(out / "b0_b1_b2.csv", controls + paired, fields)
        report["output_sha256"]["b0_b1_b2.csv"] = file_hash(out / "b0_b1_b2.csv")
        report.update(index_validation_phase=index_phase, model_warmup_phase=cold, memory=memory.result)
        manifest["audit_review_sha256"] = file_hash(a.semantic_review) if a.semantic_review else None
    except DatasetBlocked as exc:
        report.update(status="B2_BLOCKED", blockers=exc.reasons)
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)}, m6_complete=False)
    finally:
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": report["status"], "m6_complete": report["m6_complete"], "report": str(out / "report.json")}))
    return 2 if report["status"] == "B2_BLOCKED" else int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
