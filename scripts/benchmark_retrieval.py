"""M3 cold/warm retrieval probe and reload agreement; no official QA metrics."""
import argparse
import gc
from hashlib import sha256
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

from voicerag.rag.config import ROOT, load_settings
from voicerag.rag.corpus import read_jsonl
from voicerag.rag.diagnostics import ResourceProbe, environment, run_directory
from voicerag.rag.index import file_hash
from voicerag.rag.service import RAGService


def p95(values):
    from math import ceil
    return sorted(values)[ceil(len(values) * 0.95) - 1]


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "evaluate":
        from voicerag.rag.eval_cli import main as evaluate_main
        return evaluate_main(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/rag.yaml")
    p.add_argument("--queries", type=Path, default=ROOT / "tests/fixtures/rag_m3/probes.jsonl")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--check-reload", action="store_true")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "artifacts/runs/tv3-m3")
    a = p.parse_args()
    if a.repeats < 1 or a.top_k < 1:
        p.error("repeats and top-k must be positive")
    out = run_directory(a.runs_dir, "probe")
    report, rows = {"status": "failed", "scope": "development probe, no approved gold or Recall/MRR claim"}, []
    try:
        settings = load_settings(a.config)
        queries = read_jsonl(a.queries)
        if (not queries or len({q.get("query_id") for q in queries}) != len(queries)
                or any(not isinstance(q.get("query_id"), str) or not q["query_id"]
                       or not isinstance(q.get("query"), str) or not q["query"].strip() for q in queries)):
            raise ValueError("Expected unique query IDs and nonempty development query strings")
        service = RAGService(settings)

        def attempt(query, phase, repeat):
            started = perf_counter()
            result = {"query_id": query["query_id"], "query_sha256": sha256(query["query"].encode("utf-8")).hexdigest(),
                      "phase": phase, "repeat": repeat, "status": "failed"}
            try:
                passages = service.retrieve(query["query"], a.top_k)
                result.update(status="ok", ranking=[{"chunk_id": x.chunk_id, "doc_id": x.doc_id,
                              "page": x.page, "score": x.score} for x in passages],
                              timings=service.diagnostics()["last_timings"])
            except Exception as exc:
                result["error_type"] = type(exc).__name__
            result["elapsed_ms"] = (perf_counter() - started) * 1000
            return result

        with ResourceProbe() as memory:
            cold = attempt(queries[0], "cold", 0)
            rows.append(cold)
            if cold["status"] != "ok":
                raise RuntimeError("Cold retrieval failed; see probe report")
            for repeat in range(a.repeats):
                rows.extend(attempt(q, "warm", repeat) for q in queries)
            diagnostics = service.diagnostics()
        report.update(environment=environment(ROOT), config_hash=file_hash(a.config), queries_hash=file_hash(a.queries),
                      corpus_id=settings.corpus_id, corpus_hash=settings.corpus_hash, top_k=a.top_k,
                      repeats=a.repeats, cold=cold, diagnostics=diagnostics, memory=memory.result)
        warm = [r["elapsed_ms"] for r in rows if r["phase"] == "warm"]
        report["warm_all_attempts"] = {"n": len(warm), "p50_ms": median(warm), "p95_ms": p95(warm)}
        report["failed_n"] = sum(r["status"] != "ok" for r in rows)
        if a.check_reload:
            reference = {r["query_id"]: r["ranking"] for r in rows if r["status"] == "ok"}
            del service
            gc.collect()
            service = RAGService(settings)  # Independent service, same process; primary RSS probe has ended.
            for query in queries:
                current = attempt(query, "reload", 0)
                rows.append(current)
                wanted = reference[query["query_id"]]
                if (current["status"] != "ok" or [r["chunk_id"] for r in current["ranking"]] != [r["chunk_id"] for r in wanted]
                        or any(abs(x["score"] - y["score"]) > 1e-5 for x, y in zip(current["ranking"], wanted))):
                    raise ValueError("Reload changed ranking or scores beyond tolerance")
            report["reload_agreement"] = "passed; exact IDs and score absolute tolerance 1e-5"
        report["failed_n"] = sum(r["status"] != "ok" for r in rows)
        report["status"] = "passed" if report["failed_n"] == 0 else "failed"
        print(json.dumps({"status": report["status"], "cold_ms": cold["elapsed_ms"], "warm": report["warm_all_attempts"]}))
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        report["failed_n"] = sum(r["status"] != "ok" for r in rows)
        (out / "predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {out / 'report.json'}")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
