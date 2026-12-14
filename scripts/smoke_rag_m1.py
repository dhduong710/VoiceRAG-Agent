"""M1-only CPU environment/embedding probe; does not implement rag.retrieve."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def file_hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_output(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=ROOT / "tests/fixtures/rag_m1/fixture.json")
    parser.add_argument("--out", type=Path, help="New run directory; existing directories are rejected")
    parser.add_argument("--download-model", action="store_true", help="Explicitly allow a pinned public model download")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run_id = "tv3-m1-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.out or ROOT / "artifacts/runs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    dirty = git_output("status", "--porcelain")
    report = {
        "milestone": "M1", "scope": "synthetic CPU environment probe, not corpus evaluation",
        "run_id": out.name, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "device": "cpu",
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "git_commit": git_output("rev-parse", "HEAD"), "git_branch": git_output("branch", "--show-current"),
        "git_dirty": bool(dirty) if dirty is not None else None,
        "fixture_sha256": None, "status": "failed", "download_allowed": args.download_model,
    }
    stop, sampler = threading.Event(), None
    try:
        # Importing this script never imports a model library or triggers network I/O.
        import faiss
        import numpy as np
        import psutil
        import pypdf
        import torch
        import yaml
        from sentence_transformers import SentenceTransformer
        from voicerag.common.schemas import Passage
        from voicerag.rag.m1_fixture import load_fixture

        report["versions"] = {n: version(n) for n in (
            "torch", "sentence-transformers", "transformers", "huggingface-hub",
            "faiss-cpu", "numpy", "pypdf", "psutil", "PyYAML",
        )}
        report["torch_cuda_build"] = torch.version.cuda
        torch.set_num_threads(args.threads)
        faiss.omp_set_num_threads(args.threads)
        report["threads"] = args.threads
        report["ram_total_bytes"] = psutil.virtual_memory().total
        process = psutil.Process()
        memory = {"start_rss_bytes": process.memory_info().rss, "sampled_peak_rss_bytes": process.memory_info().rss}

        def sample():
            while not stop.wait(0.05):
                memory["sampled_peak_rss_bytes"] = max(memory["sampled_peak_rss_bytes"], process.memory_info().rss)

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        data = load_fixture(args.fixture)
        report["fixture_sha256"] = sha256(args.fixture.read_bytes()).hexdigest()
        report["corpus_id"] = data["corpus_id"]
        report["documents"] = len(data["documents"])
        report["chunks"] = len(data["chunks"])

        # Exercise PDF read/write in memory without copying private lecture PDFs.
        from io import BytesIO
        pdf = BytesIO()
        writer = pypdf.PdfWriter()
        writer.add_blank_page(width=72, height=72)
        writer.write(pdf)
        pdf.seek(0)
        if len(pypdf.PdfReader(pdf).pages) != 1:
            raise ValueError("PDF reader smoke failed")
        report["pdf_reader_smoke"] = "passed: synthetic one-page PDF"
        if not isinstance(yaml.safe_load((ROOT / "configs/rag.yaml").read_text(encoding="utf-8")), dict):
            raise ValueError("Cannot read RAG config")

        cache = ROOT / "models/rag/hub"
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        started = perf_counter()
        model = SentenceTransformer(
            MODEL_ID, revision=MODEL_REVISION, device="cpu", cache_folder=str(cache),
            local_files_only=not args.download_model, trust_remote_code=False,
        )
        report["load_ms"] = round((perf_counter() - started) * 1000, 3)
        report["load_scope"] = "includes download on first --download-model run; rerun offline for cached cold load"
        if model.device.type != "cpu":
            raise ValueError("Model must stay on CPU")
        model.max_seq_length = 512
        texts = ["passage: " + chunk["text"] for chunk in data["chunks"]]
        queries = ["query: " + q["question_text"] for q in data["questions"]]
        lengths = [len(ids) for ids in model.tokenizer(texts + queries, truncation=False)["input_ids"]]
        if max(lengths) > model.max_seq_length:
            raise ValueError("Fixture must not be silently truncated")
        report["max_input_tokens"] = max(lengths)
        started = perf_counter()
        vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        report["passage_encode_ms"] = round((perf_counter() - started) * 1000, 3)
        started = perf_counter()
        query_vectors = model.encode(queries, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        report["query_encode_ms"] = round((perf_counter() - started) * 1000, 3)
        if (vectors.shape != (len(texts), 384) or query_vectors.shape != (len(queries), 384)
                or not np.isfinite(vectors).all() or not np.isfinite(query_vectors).all()
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
                or not np.allclose(np.linalg.norm(query_vectors, axis=1), 1, atol=1e-5)):
            raise ValueError("Invalid E5 vectors/dimensions/normalization")
        vectors, query_vectors = (np.ascontiguousarray(v, dtype=np.float32) for v in (vectors, query_vectors))
        index = faiss.IndexFlatIP(384)
        index.add(vectors)
        started = perf_counter()
        scores, rows = index.search(query_vectors, len(vectors))
        report["search_ms"] = round((perf_counter() - started) * 1000, 3)
        reloaded = faiss.deserialize_index(faiss.serialize_index(index))
        again_scores, again_rows = reloaded.search(query_vectors, len(vectors))
        if not np.array_equal(rows, again_rows) or not np.allclose(scores, again_scores, atol=1e-6):
            raise ValueError("FAISS in-memory serialization changed ranking")
        results = []
        for question, indices, values in zip(data["questions"], rows, scores):
            passages = []
            for row, score in zip(indices, values):
                chunk = data["chunks"][int(row)]
                passage = Passage(chunk["chunk_id"], chunk["doc_id"], chunk["page_start"], chunk["text"], float(score))
                passages.append({"chunk_id": passage.chunk_id, "doc_id": passage.doc_id, "page": passage.page, "score": passage.score})
            if not np.isfinite(values).all() or np.any(values[:-1] < values[1:]):
                raise ValueError("FAISS scores must be finite and descending")
            if len({p["chunk_id"] for p in passages}) != len(passages):
                raise ValueError("Duplicate retrieved fixture ID")
            results.append({"question_id": question["question_id"], "answerable": question["answerable"],
                            "gold_chunk_ids": question["gold_chunk_ids"], "ranked": passages})
        report["results"] = results
        report["embedding_dimension"] = int(vectors.shape[1])
        report["faiss_roundtrip"] = "passed"
        report["no_evidence_policy"] = "not calibrated; unsupported fixture query still has nearest neighbors"
        snapshot = cache / "models--intfloat--multilingual-e5-small/snapshots" / MODEL_REVISION
        report["model_files"] = {p.relative_to(snapshot).as_posix(): file_hash(p)
                                  for p in sorted(snapshot.rglob("*")) if p.is_file()}
        if not report["model_files"] or "config.json" not in report["model_files"]:
            raise ValueError("Pinned model snapshot is missing from the local cache")
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        stop.set()
        if sampler is not None:
            sampler.join(timeout=1)
            memory["sampled_peak_rss_bytes"] = max(memory["sampled_peak_rss_bytes"], process.memory_info().rss)
            report["memory"] = dict(memory, scope="process RSS sampled every 50 ms after imports; not system/VRAM peak")
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": report["status"], "report": str(out / "report.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
