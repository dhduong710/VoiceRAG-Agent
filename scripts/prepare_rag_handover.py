"""M8 private handover snapshot/export; never publishes or approves a release."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from voicerag.rag.config import ROOT, load_settings
from voicerag.rag.diagnostics import environment, run_directory
from voicerag.rag.eval_data import DatasetBlocked
from voicerag.rag.handover import export_handover
from voicerag.rag.index import file_hash
from voicerag.rag.service import RAGService


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/rag.yaml")
    p.add_argument("--scope", choices=("official", "fixture"), default="official")
    p.add_argument("--base-run", type=Path, help="Existing M5 B0/B1 run, exact matching config/index")
    p.add_argument("--repair-run", type=Path, help="Optional matching M6 replay; never relabeled live B2")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out:
        try: a.out.mkdir(parents=True, exist_ok=False)
        except FileExistsError: p.error("Refusing to overwrite handover output")
        out = a.out
    else: out = run_directory(ROOT / "artifacts/runs/tv3-m8", a.scope)
    report = {"status": "failed", "m8_complete": False, "release_status": "NOT_RELEASED"}
    manifest = {"environment": environment(ROOT), "scope": a.scope, "release_approved": False,
                "config": {"path": str(a.config.resolve()), "sha256": file_hash(a.config) if a.config.is_file() else None},
                "requirements_sha256": {name: file_hash(ROOT / name) for name in ("requirements.txt", "requirements-rag.txt", "pyproject.toml")}}
    try:
        runtime = RAGService(load_settings(a.config))
        manifest["index_readiness"] = runtime.readiness(warm_model=False)
        index = runtime._load().index
        (out / "index_manifest.json").write_text(json.dumps(index.manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest["index_manifest_sha256"] = file_hash(out / "index_manifest.json")
        packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        (out / "environment-packages.txt").write_text(packages, encoding="utf-8")
        manifest["environment_packages_sha256"] = file_hash(out / "environment-packages.txt")
        if a.base_run is None:
            raise DatasetBlocked(["No locked official B0/B1 test run supplied; M5 validation/data and M6 real B2 still pending",
                                  "Snapshot is inventory only, not a pretest freeze or approved release"])
        report = export_handover(out, base_run=a.base_run, repair_run=a.repair_run, scope=a.scope,
                                 index_manifest=index.manifest, index_rows=index.rows, config_hash=file_hash(a.config))
        manifest["source_evidence"] = report["sources"]
    except DatasetBlocked as exc:
        report.update(status="M8_BLOCKED", blockers=exc.reasons)
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
    finally:
        (out / "handover_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest["handover_report_sha256"] = file_hash(out / "handover_report.json")
        (out / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": report["status"], "m8_complete": False, "out": str(out)}))
    return 2 if report["status"] == "M8_BLOCKED" else int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
