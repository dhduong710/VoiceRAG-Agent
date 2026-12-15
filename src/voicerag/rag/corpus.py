"""Build and validate an immutable M2 candidate corpus; no retrieval or gold creation."""
from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path
import random
import re
from uuid import uuid4

from voicerag.rag.chunking import ChunkPolicy, chunk_page, token_count
from voicerag.rag.ingest import REGISTRY_FIELDS, digest, ingest_source, read_registry


def read_jsonl(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected JSONL objects")
    return rows


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def csv_text(rows, fields):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _unique(rows, key):
    result = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value.strip() or value in result:
            raise ValueError(f"Empty or duplicate {key}")
        result[value] = row
    return result


def validate_rows(documents, pages, chunks, tokenizer, policy, corpus_id):
    docs = _unique(documents, "doc_id")
    _unique(chunks, "chunk_id")
    if not docs or not chunks:
        raise ValueError("Corpus needs documents and at least one nonempty chunk")
    page_map, by_doc, intervals = {}, defaultdict(list), defaultdict(list)
    for doc in documents:
        if (doc.get("corpus_id") != corpus_id or not re.fullmatch(r"[0-9a-f]{64}", doc.get("source_hash", ""))
                or type(doc.get("page_count")) is not int or doc["page_count"] < 1):
            raise ValueError("Invalid document corpus/hash/page count")
    for page in pages:
        doc = docs.get(page.get("doc_id"))
        n = page.get("page")
        key = (page.get("doc_id"), n)
        if (doc is None or type(n) is not int or not 1 <= n <= doc["page_count"]
                or key in page_map or page.get("source_hash") != doc["source_hash"]
                or not isinstance(page.get("raw_text"), str) or not isinstance(page.get("text"), str)
                or page.get("text_hash") != digest(page["text"].encode("utf-8"))):
            raise ValueError("Invalid page/source link or text hash")
        page_map[key] = page
        by_doc[doc["doc_id"]].append(page)
    for did, doc in docs.items():
        source_pages = sorted(by_doc[did], key=lambda p: p["page"])
        if [p["page"] for p in source_pages] != list(range(1, doc["page_count"] + 1)):
            raise ValueError("Missing physical page")
        if doc["text_hash"] != digest("\f".join(p["text"] for p in source_pages).encode("utf-8")):
            raise ValueError("Document text hash mismatch")
        if doc.get("source_type") == "pdf" and doc.get("pdf_pages") != doc["page_count"]:
            raise ValueError("PDF page count mismatch")
    for chunk in chunks:
        lo, hi = chunk.get("page_start"), chunk.get("page_end")
        page = page_map.get((chunk.get("doc_id"), lo))
        start, end = chunk.get("char_start"), chunk.get("char_end")
        text = chunk.get("text")
        if (type(lo) is not int or type(hi) is not int or lo != hi or page is None
                or chunk.get("source_hash") != page["source_hash"]
                or not isinstance(text, str) or not text.strip()
                or type(start) is not int or type(end) is not int or not 0 <= start < end <= len(page["text"])
                or page["text"][start:end] != text or not isinstance(chunk.get("heading"), str)
                or chunk.get("heading") != page["heading"]):
            raise ValueError("Invalid chunk source/page/text interval")
        n = token_count(tokenizer, text, policy)
        if (type(chunk.get("token_count")) is not int or n != chunk["token_count"]
                or n > policy.chunk_tokens or chunk.get("chunk_policy_id") != policy.policy_id):
            raise ValueError("Chunk token count/policy mismatch or truncation")
        intervals[(page["doc_id"], lo)].append((start, end))
    # Overlap is allowed; dropping non-whitespace page content is not.
    for key, page in page_map.items():
        cursor = 0
        for start, end in sorted(intervals[key]):
            if start > cursor and page["text"][cursor:start].strip():
                raise ValueError("Uncovered page text between chunks")
            cursor = max(cursor, end)
        if page["text"][cursor:].strip():
            raise ValueError("Uncovered page tail")
    return {"documents": len(documents), "pages": len(pages), "chunks": len(chunks),
            "empty_pages": sum(not p["text"] for p in pages),
            "low_body_text_pages": sum("low_body_text_candidate" in p["flags"] for p in pages),
            "flagged_pages": sum(bool(p["flags"]) for p in pages),
            "max_chunk_tokens": max(c["token_count"] for c in chunks)}


def validate_gold(questions, chunks, corpus_id):
    _unique(questions, "question_id")
    ids = {chunk["chunk_id"] for chunk in chunks}
    gold_count = 0
    for row in questions:
        gold, answerable = row.get("gold_chunk_ids"), row.get("answerable")
        if (row.get("source_version") != corpus_id or type(answerable) is not bool
                or not isinstance(gold, list) or any(not isinstance(g, str) or g not in ids for g in gold)
                or len(gold) != len(set(gold)) or bool(gold) != answerable):
            raise ValueError(f"Invalid gold IDs/answerable/corpus version: {row.get('question_id')}")
        gold_count += len(gold)
    if not questions:
        raise ValueError("Supplied QA file is empty")
    return {"status": "references_valid_only_not_semantic_approval", "questions": len(questions), "gold_references": gold_count}


def build_corpus(registry, source_dir, out, *, corpus_id, scope, tokenizer, policy, strip_margins=False):
    out = Path(out)
    if (scope not in {"pilot", "official"} or not re.fullmatch(r"[a-zA-Z0-9_.-]+", corpus_id)
            or not corpus_id.startswith("pilot_" if scope == "pilot" else "corpus_")):
        raise ValueError("Use pilot_* IDs for pilot data and corpus_* IDs for official candidates")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite corpus bundle: {out}")
    sources = read_registry(registry, source_dir)
    if scope == "official" and any(s["permission"].casefold().startswith("synthetic") for s in sources):
        raise ValueError("Synthetic sources must not enter an official corpus candidate")
    documents, pages, chunks, source_rows = [], [], [], []
    hashes = set()
    for source in sources:
        doc, extracted = ingest_source(source, corpus_id=corpus_id, strip_margins=strip_margins)
        if doc["source_hash"] in hashes:
            raise ValueError("Duplicate source file hash in registry")
        hashes.add(doc["source_hash"])
        documents.append(doc)
        pages.extend(extracted)
        for page in extracted:
            chunks.extend(chunk_page(page, tokenizer, policy))
        source_rows.append({**{k: source[k] for k in REGISTRY_FIELDS}, "source_hash": doc["source_hash"], "doc_id": doc["doc_id"]})
    stats = validate_rows(documents, pages, chunks, tokenizer, policy, corpus_id)
    rng = random.Random(42)
    candidates = defaultdict(list)
    for i, chunk in enumerate(chunks):
        candidates[chunk["doc_id"]].append(i)
    # Cover sources before filling the fixed-size audit sample.
    sample = [rng.choice(indices) for indices in list(candidates.values())[:20]]
    remaining = [i for i in range(len(chunks)) if i not in sample]
    sample = sorted(sample + rng.sample(remaining, min(20, len(chunks)) - len(sample)))
    review_rows = [{**chunks[i], "review_status": "pending", "reviewer": "", "notes": ""} for i in sample]
    page_audit = [{**p, "flags": ";".join(p["flags"]), "removed_margins": json.dumps(p["removed_margins"], ensure_ascii=False)} for p in pages]
    files = {
        "sources/source_registry.csv": csv_text(source_rows, (*REGISTRY_FIELDS, "source_hash", "doc_id")),
        "corpus/documents.jsonl": jsonl(documents), "corpus/pages.jsonl": jsonl(pages),
        "corpus/chunks.jsonl": jsonl(chunks),
        "audits/page_audit.csv": csv_text(page_audit, ("doc_id", "page", "status", "body_alpha_chars", "flags", "removed_margins")),
        "audits/chunk_review.csv": csv_text(review_rows, ("chunk_id", "doc_id", "page_start", "source_hash", "token_count", "text", "review_status", "reviewer", "notes")),
    }
    file_hashes = {name: digest(content.encode("utf-8")) for name, content in sorted(files.items())}
    processing = {"chunk_policy": asdict(policy), "strip_repeated_margins": strip_margins,
                  "normalization": "nfc_horizontal_whitespace_v1", "extractor": "pypdf_plain_position_margins_v1",
                  "page_quality": "recurrent_lines65pct_body_alpha25_heading_unverified_v1",
                  "versions": {name: version(name) for name in ("pypdf", "transformers", "tokenizers")}}
    fingerprint = digest(json.dumps({"files": file_hashes, "processing": processing, "corpus_id": corpus_id}, sort_keys=True).encode("utf-8"))
    manifest = {"schema_version": 1, "status": "candidate_not_frozen", "scope": scope, "corpus_id": corpus_id,
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "corpus_hash": fingerprint,
                "registry_input_hash": digest(Path(registry).read_bytes()), "files": file_hashes,
                "processing": processing, "stats": stats, "gold_status": "not_supplied",
                "manual_review_status": "pending", "review_sample_size": len(sample)}
    # Publish a complete bundle by rename; failed writes never replace a previous build.
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.with_name(f".{out.name}.{uuid4().hex}.building")
    staging.mkdir()
    for name, content in files.items():
        target = staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode("utf-8"))
    (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.rename(out)
    return manifest


def validate_bundle(root, tokenizer, *, questions=None, source_dir=None):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    required = {"sources/source_registry.csv", "corpus/documents.jsonl", "corpus/pages.jsonl", "corpus/chunks.jsonl", "audits/page_audit.csv", "audits/chunk_review.csv"}
    if (manifest.get("schema_version") != 1 or set(manifest.get("files", {})) != required
            or manifest.get("status") != "candidate_not_frozen"
            or manifest.get("scope") not in {"pilot", "official"}
            or not manifest["corpus_id"].startswith("pilot_" if manifest["scope"] == "pilot" else "corpus_")):
        raise ValueError("Incomplete or unsupported corpus manifest")
    for name, expected in manifest["files"].items():
        if digest((root / name).read_bytes()) != expected:
            raise ValueError(f"Corpus file hash mismatch: {name}")
    expected = digest(json.dumps({"files": manifest["files"], "processing": manifest["processing"], "corpus_id": manifest["corpus_id"]}, sort_keys=True).encode("utf-8"))
    if expected != manifest["corpus_hash"]:
        raise ValueError("Corpus/config fingerprint mismatch")
    docs, pages, chunks = (read_jsonl(root / "corpus" / f"{name}.jsonl") for name in ("documents", "pages", "chunks"))
    policy = ChunkPolicy(**manifest["processing"]["chunk_policy"])
    stats = validate_rows(docs, pages, chunks, tokenizer, policy, manifest["corpus_id"])
    if stats != manifest["stats"]:
        raise ValueError("Corpus statistics mismatch")
    with (root / "sources/source_registry.csv").open(encoding="utf-8", newline="") as stream:
        registry = list(csv.DictReader(stream))
    registry_map = _unique(registry, "source_id")
    if set(registry_map) != {d["source_id"] for d in docs}:
        raise ValueError("Registry/document source IDs differ")
    for doc in docs:
        row = registry_map[doc["source_id"]]
        if (row.get("source_hash") != doc["source_hash"] or row.get("doc_id") != doc["doc_id"]
                or row.get("status") != "approved" or row.get("document_version") != doc["document_version"]
                or row.get("permission") != doc["permission"]
                or row.get("relative_path") != doc["source_relative_path"]):
            raise ValueError("Registry/document hash or version mismatch")
        if manifest["scope"] == "official" and row["permission"].casefold().startswith("synthetic"):
            raise ValueError("Synthetic sources must not enter an official corpus candidate")
    if source_dir is not None:
        for source in read_registry(root / "sources/source_registry.csv", source_dir):
            if digest(source["path"].read_bytes()) != source["source_hash"]:
                raise ValueError("Original source file changed since build")
    gold = validate_gold(read_jsonl(questions), chunks, manifest["corpus_id"]) if questions else {"status": "not_supplied"}
    return {"status": "technical_checks_passed_not_frozen", "corpus_id": manifest["corpus_id"],
            "corpus_hash": expected, "stats": stats, "gold": gold,
            "original_sources": "hashes_verified" if source_dir is not None else "not_rechecked",
            "manual_review": "see separate review record"}
