"""Export corpus-only terminology candidates for TV4; never repair a query."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from voicerag.rag.config import ROOT, load_settings
from voicerag.rag.repair_support import export_support
from voicerag.rag.service import RAGService


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/rag.yaml")
    parser.add_argument("--validation-run", type=Path, help="M5 validation run directory or report.json; never test")
    parser.add_argument("--out", type=Path, help="Fresh output directory; existing paths rejected")
    parser.add_argument("--max-terms", type=int, default=500)
    parser.add_argument("--min-count", type=int, default=2)
    args = parser.parse_args(argv)
    if args.max_terms < 1 or args.min_count < 1:
        parser.error("--max-terms and --min-count must be positive")
    out = args.out or ROOT / "artifacts/runs/tv3-m6" / ("support-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    if out.exists():
        parser.error("Choose a fresh --out directory")
    runtime = RAGService(load_settings(args.config))
    runtime.readiness(warm_model=False)
    index = runtime._load().index
    manifest = export_support(index.rows, index.manifest, out, validation_run=args.validation_run,
                              max_terms=args.max_terms, min_count=args.min_count)
    print(json.dumps({"status": manifest["status"], "terms": manifest["terms"],
                      "m6_complete": False, "bank_manifest": str(out / "bank_manifest.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
