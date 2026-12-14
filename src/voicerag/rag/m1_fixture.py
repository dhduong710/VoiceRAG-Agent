"""Validate the synthetic M1 fixture; no runtime retrieval or private data."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path


def page_hash(pages: list[dict]) -> str:
    payload = json.dumps(pages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def _identifier(row: dict, key: str, seen: set[str]) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.startswith("m1_") or value in seen:
        raise ValueError(f"Invalid or duplicate {key}")
    seen.add(value)
    return value


def validate_fixture(data: dict) -> dict:
    """Reject broken source/page/gold links before running an embedding probe."""
    if (data.get("synthetic") is not True
            or data.get("corpus_id") != "fixture_tv3_m1_v1"):
        raise ValueError("M1 requires a segregated synthetic corpus")
    documents, chunks, questions = (data.get(key) for key in ("documents", "chunks", "questions"))
    if (not isinstance(documents, list) or not 2 <= len(documents) <= 3
            or not isinstance(chunks, list) or not chunks
            or not isinstance(questions, list) or not questions):
        raise ValueError("Expected 2-3 documents and nonempty chunks/questions")
    docs, doc_ids = {}, set()
    for doc in documents:
        doc_id = _identifier(doc, "doc_id", doc_ids)
        pages = doc.get("pages")
        if not isinstance(pages, list) or not pages:
            raise ValueError("Document pages must not be empty")
        page_numbers = [page.get("page") for page in pages]
        if (any(type(n) is not int or n < 1 for n in page_numbers)
                or page_numbers != sorted(set(page_numbers))
                or any(not isinstance(p.get("text"), str) or not p["text"].strip() for p in pages)):
            raise ValueError("Invalid page numbers/text")
        docs[doc_id] = doc
    chunk_map, chunk_ids = {}, set()
    for chunk in chunks:
        chunk_id = _identifier(chunk, "chunk_id", chunk_ids)
        doc = docs.get(chunk.get("doc_id"))
        if doc is None or chunk.get("source_hash") != page_hash(doc["pages"]):
            raise ValueError("Chunk source hash/document mismatch")
        start, end = chunk.get("page_start"), chunk.get("page_end")
        if type(start) is not int or type(end) is not int or start != end:
            raise ValueError("M1 chunks must stay on a single physical page")
        source = next((p["text"] for p in doc["pages"] if p["page"] == start), None)
        text = chunk.get("text")
        if not isinstance(text, str) or not text.strip() or source is None or text not in source:
            raise ValueError("Chunk text/page does not match source")
        chunk_map[chunk_id] = chunk
    question_ids, flags = set(), set()
    for question in questions:
        _identifier(question, "question_id", question_ids)
        text, gold, answerable = (question.get(k) for k in ("question_text", "gold_chunk_ids", "answerable"))
        if (not isinstance(text, str) or not text.strip() or type(answerable) is not bool
                or not isinstance(gold, list) or any(not isinstance(g, str) or g not in chunk_map for g in gold)
                or len(gold) != len(set(gold)) or bool(gold) != answerable):
            raise ValueError("Invalid question/gold evidence")
        flags.add(answerable)
    if flags != {True, False}:
        raise ValueError("Include answerable and unsupported questions")
    return data


def load_fixture(path: str | Path) -> dict:
    return validate_fixture(json.loads(Path(path).read_text(encoding="utf-8")))
