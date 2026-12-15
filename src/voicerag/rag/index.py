"""Immutable normalized IndexFlatIP plus checksummed row metadata (M3)."""
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
from time import sleep
from uuid import uuid4

from voicerag.rag.embeddings import validate_vectors

FORMAT_VERSION = 1
FILES = {"index.faiss", "mapping.jsonl"}


def file_hash(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def validate_mapping(rows):
    ids = set()
    for i, row in enumerate(rows):
        cid, did, text = (row.get(k) for k in ("chunk_id", "doc_id", "text"))
        page = row.get("page_start")
        if (row.get("row") != i or type(row.get("row")) is not int
                or not isinstance(cid, str) or not cid.strip() or cid in ids
                or not isinstance(did, str) or not did.strip() or not isinstance(text, str) or not text.strip()
                or type(page) is not int or page < 1 or row.get("page_end") != page
                or type(row.get("page_end")) is not int
                or not re.fullmatch(r"[0-9a-f]{64}", row.get("source_hash", ""))):
            raise ValueError("Invalid/duplicate index metadata or physical page")
        ids.add(cid)
    if [r["chunk_id"] for r in rows] != sorted(ids):
        raise ValueError("Index rows must be deterministically ordered by chunk_id")


def _fingerprint(manifest):
    return canonical_hash({k: v for k, v in manifest.items() if k not in {"created_at_utc", "index_id"}})


def _publish(staging, target):
    # Windows scanners can briefly retain a newly written native index handle.
    # Retry only access/lock failures, never overwrite or conceal a persistent error.
    for attempt in range(5):
        try:
            staging.rename(target)
            return
        except PermissionError:
            if attempt == 4:
                raise
            sleep(0.05 * 2**attempt)


def write_index(out, rows, vectors, *, identity, corpus_manifest, build_config):
    """Low-level writer also supports a valid empty index for explicit miss tests."""
    import faiss

    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite index: {out}")
    validate_mapping(rows)
    validate_vectors(vectors, len(rows), identity["dimension"])
    if type(corpus_manifest["stats"].get("chunks")) is not int or corpus_manifest["stats"]["chunks"] != len(rows):
        raise ValueError("Source corpus chunk count differs from index rows")
    index = faiss.IndexFlatIP(identity["dimension"])
    index.add(vectors)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.with_name(f".{out.name}.{uuid4().hex}.building")
    staging.mkdir()
    faiss.write_index(index, str(staging / "index.faiss"))
    (staging / "mapping.jsonl").write_bytes("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8"))
    manifest = {
        "format_version": FORMAT_VERSION, "index_type": "IndexFlatIP", "metric": "cosine",
        "normalized": True, "count": len(rows), "dimension": identity["dimension"],
        "embedding": identity, "corpus_id": corpus_manifest["corpus_id"],
        "corpus_hash": corpus_manifest["corpus_hash"],
        "corpus_status": corpus_manifest["status"], "corpus_scope": corpus_manifest["scope"],
        "corpus_stats": corpus_manifest["stats"], "source_file_hashes": corpus_manifest["files"],
        "corpus_processing": corpus_manifest["processing"], "build_config": build_config,
        "build_config_hash": canonical_hash(build_config),
        "faiss_version": version("faiss-cpu"), "files": {n: file_hash(staging / n) for n in sorted(FILES)},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest["index_id"] = _fingerprint(manifest)
    (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _publish(staging, out)
    return manifest


@dataclass
class LoadedIndex:
    index: object
    rows: list[dict]
    manifest: dict
    threads: int = 4

    def search(self, vector, top_k, min_score=None):
        import faiss
        import numpy as np

        validate_vectors(vector, 1, self.manifest["dimension"])
        if not self.rows:
            return []
        faiss.omp_set_num_threads(self.threads)
        # All rows are searched so ties at the cutoff have a stable chunk-ID order.
        # Deliberate exact baseline for this 660-row corpus, not an ANN optimization.
        scores, indices = self.index.search(vector, len(self.rows))
        if not np.isfinite(scores).all() or any(i < 0 or i >= len(self.rows) for i in indices[0]):
            raise ValueError("Invalid FAISS search output")
        ranked = [(float(score), self.rows[int(i)]) for score, i in zip(scores[0], indices[0])]
        ranked.sort(key=lambda item: (-item[0], item[1]["chunk_id"]))
        return [(score, row) for score, row in ranked if min_score is None or score >= min_score][:top_k]


def load_index(path, *, identity, corpus_id, corpus_hash, threads=4):
    import faiss
    import numpy as np

    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("format_version") != FORMAT_VERSION
            or manifest.get("index_type") != "IndexFlatIP" or manifest.get("metric") != "cosine"
            or manifest.get("normalized") is not True or manifest.get("embedding") != identity
            or manifest.get("dimension") != identity["dimension"]
            or manifest.get("corpus_id") != corpus_id or manifest.get("corpus_hash") != corpus_hash
            or manifest.get("faiss_version") != version("faiss-cpu")
            or manifest.get("build_config_hash") != canonical_hash(manifest.get("build_config"))
            or set(manifest.get("files", {})) != FILES
            or manifest.get("index_id") != _fingerprint(manifest)):
        raise ValueError("Incompatible index/model/corpus/format manifest")
    for name, expected in manifest["files"].items():
        if file_hash(root / name) != expected:
            raise ValueError(f"Index file checksum mismatch: {name}")
    rows = [json.loads(line) for line in (root / "mapping.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    validate_mapping(rows)
    index = faiss.read_index(str(root / "index.faiss"))
    if (type(index) is not faiss.IndexFlatIP or index.d != identity["dimension"]
            or index.ntotal != len(rows) or type(manifest.get("count")) is not int
            or manifest["count"] != len(rows) or index.metric_type != faiss.METRIC_INNER_PRODUCT):
        raise ValueError("Index vector count/dimension/type does not match metadata")
    if type(manifest["corpus_stats"].get("chunks")) is not int or manifest["corpus_stats"]["chunks"] != len(rows):
        raise ValueError("Source corpus chunk count differs from index rows")
    vectors = np.asarray(index.reconstruct_n(0, index.ntotal), dtype=np.float32).reshape(index.ntotal, index.d)
    validate_vectors(vectors, len(rows), index.d)
    return LoadedIndex(index, rows, manifest, threads)


def build_from_corpus(settings, encoder, *, out=None):
    """Validate M2 bundle, preserve all text-layer rows, encode, then publish."""
    from voicerag.rag.corpus import read_jsonl, validate_bundle

    settings.validate()
    target = Path(out or settings.index_dir)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite index: {target}")
    verified = validate_bundle(settings.corpus_dir, encoder.tokenizer)
    if verified["corpus_id"] != settings.corpus_id or verified["corpus_hash"] != settings.corpus_hash:
        raise ValueError("Configured corpus fingerprint differs from the supplied M2 bundle")
    manifest = json.loads((settings.corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    pages = {(p["doc_id"], p["page"]): p for p in read_jsonl(settings.corpus_dir / "corpus/pages.jsonl")}
    rows = []
    for i, chunk in enumerate(sorted(read_jsonl(settings.corpus_dir / "corpus/chunks.jsonl"), key=lambda r: r["chunk_id"])):
        rows.append({**chunk, "row": i, "quality_flags": pages[chunk["doc_id"], chunk["page_start"]]["flags"]})
    vectors = encoder.encode_passages([row["text"] for row in rows])
    return write_index(target, rows, vectors, identity=encoder.identity, corpus_manifest=manifest,
                       build_config={"batch_size": settings.batch_size, "threads": settings.threads,
                                     "row_order": "chunk_id_ascending", "included_rows": "all_M2_text_layer_chunks"})
