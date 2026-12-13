"""Build and reload-check the M3 CPU index from a verified M2 corpus bundle."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from voicerag.rag.config import ROOT, load_settings
from voicerag.rag.diagnostics import ResourceProbe, environment, run_directory
from voicerag.rag.embeddings import E5Encoder
from voicerag.rag.index import build_from_corpus, file_hash, load_index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/rag.yaml")
    p.add_argument("--out", type=Path, help="New index directory (default index_dir from config)")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "artifacts/runs/tv3-m3")
    a = p.parse_args()
    out = run_directory(a.runs_dir, "build")
    report = {"status": "failed", "scope": "M3 standalone index, not QA evaluation"}
    try:
        settings = load_settings(a.config)
        encoder = E5Encoder(settings)
        started = perf_counter()
        with ResourceProbe() as memory:
            manifest = build_from_corpus(settings, encoder, out=a.out)
            built = perf_counter()
            artifact = load_index(a.out or settings.index_dir, identity=encoder.identity,
                                  corpus_id=settings.corpus_id, corpus_hash=settings.corpus_hash, threads=settings.threads)
            done = perf_counter()
        report.update(status="passed", environment=environment(ROOT), config_hash=file_hash(a.config),
                      index_dir=str(a.out or settings.index_dir), index_id=manifest["index_id"],
                      corpus_hash=manifest["corpus_hash"], corpus_status=manifest["corpus_status"],
                      count=len(artifact.rows), embedding=encoder.identity, model_load_ms=encoder.load_ms,
                      build_ms=(built - started) * 1000, reload_ms=(done - built) * 1000, memory=memory.result)
        print(f"BUILT | {len(artifact.rows)} vectors | {a.out or settings.index_dir}")
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        (out / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {out / 'build_report.json'}")


if __name__ == "__main__":
    main()
