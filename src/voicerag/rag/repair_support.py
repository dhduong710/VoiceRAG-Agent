"""Corpus-only vocabulary candidates and validation-only review exports for TV4.

This module performs no query repair, model inference, or approval of terminology.
Validation errors are a separate analysis artifact and never feed term extraction.
"""
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import unicodedata


_STOPWORDS = frozenset("""a an and are as at be been being but by can could did do does
for from had has have he her here him his how i if in into is it its may more most
not of on or our out own same she should so some such than that the their them then
there these they this those through to too under up use used using very was we were
what when where which while who why will with would you your also each other only
all any both during over per via versus et al figure fig slide slides lesson lecture
lectures page pages http https www com org là và của có các những một được trong cho
với khi từ theo để này đó thì không như về đã sẽ hay hoặc tại trên dưới bằng bởi
""".split())
_TOKEN = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
_BOUNDARY = re.compile(r"[.!?;\r\n]+")
EXTRACTION_RULES = {
    "version": "tv3_corpus_terms_v1",
    "normalization": "NFC identity with Unicode casefold; preserve observed forms",
    "candidates": "unigrams and adjacent bigrams within sentence/line boundaries",
    "eligibility": "contains letters; length>=3 or uppercase acronym length>=2; no stopwords",
    "stopwords": sorted(_STOPWORDS),
    "counts": "surface occurrences in index chunks; chunk overlap is not deduplicated",
    "ordering": "count descending, document frequency descending, term ascending",
    "sources": "up to five chunks ordered by chunk_id; preserve page/source hash/quality flags",
    "limitations": "automatic candidates, not approved glossary, semantic terms or ASR corrections",
}


def file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _eligible(token):
    return (token.casefold() not in _STOPWORDS and any(c.isalpha() for c in token)
            and (len(token) >= 3 or len(token) >= 2 and token.isupper()))


def term_candidates(rows, max_terms=500, min_count=2):
    """Extract candidates using only text/provenance from an index row iterable."""
    if type(max_terms) is not int or max_terms < 1 or type(min_count) is not int or min_count < 1:
        raise ValueError("max_terms and min_count must be positive integers")
    rows = sorted(rows, key=lambda row: row["chunk_id"])
    seen, terms = set(), {}
    for row in rows:
        cid, did, page, text = (row.get(k) for k in ("chunk_id", "doc_id", "page_start", "text"))
        flags = row.get("quality_flags", [])
        if (not isinstance(cid, str) or not cid or cid in seen or not isinstance(did, str) or not did
                or type(page) is not int or page < 1 or not isinstance(text, str) or not text.strip()
                or not isinstance(flags, list) or any(not isinstance(f, str) for f in flags)):
            raise ValueError("Invalid/duplicate index text or provenance")
        seen.add(cid)
        observed = Counter()
        for sentence in _BOUNDARY.split(unicodedata.normalize("NFC", text)):
            tokens = _TOKEN.findall(sentence)
            observed.update(token for token in tokens if _eligible(token))
            observed.update(a + " " + b for a, b in zip(tokens, tokens[1:]) if _eligible(a) and _eligible(b))
        for form, count in observed.items():
            term = form.casefold()
            item = terms.setdefault(term, {"forms": Counter(), "count": 0, "docs": set(), "sources": {}, "flags": set()})
            item["forms"][form] += count
            item["count"] += count
            item["docs"].add(did)
            item["flags"].update(flags)
            item["sources"][cid] = {"chunk_id": cid, "doc_id": did, "page": page,
                                     "source_hash": row.get("source_hash"), "quality_flags": sorted(set(flags))}
    selected = sorted(((term, item) for term, item in terms.items() if item["count"] >= min_count),
                      key=lambda pair: (-pair[1]["count"], -len(pair[1]["docs"]), pair[0]))[:max_terms]
    return [{"term": term, "forms": sorted(item["forms"]), "count": item["count"],
             "doc_frequency": len(item["docs"]), "chunk_frequency": len(item["sources"]),
             "sources": [item["sources"][cid] for cid in sorted(item["sources"])[:5]],
             "quality_flags": sorted(item["flags"]), "status": "requires_tv4_review",
             "rule_version": EXTRACTION_RULES["version"]} for term, item in selected]


def _scope(manifest):
    if manifest.get("corpus_scope") == "official":
        return "official"
    if manifest.get("corpus_scope") in {"pilot", "fixture"}:
        return "fixture"
    raise ValueError("Unknown corpus origin scope")


def _read_json(path):
    def invalid(value):
        raise ValueError("Nonfinite JSON value: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=invalid)


def validation_error_candidates(validation_run, index_manifest):
    """Read only checksum-bound validation predictions/errors; reject held-out test."""
    path = Path(validation_run)
    report_path = path / "report.json" if path.is_dir() else path
    report = _read_json(report_path)
    if (report.get("split") not in {"val", "validation"}
            or report.get("scope") not in {"official", "fixture"}
            or report.get("scope") != _scope(index_manifest)
            or report.get("status") not in {"completed", "completed_with_errors", "fixture_completed"}
            or report.get("coverage_complete") is not True):
        raise ValueError("Only accounted validation runs of the same corpus scope are allowed")
    identity = report.get("dataset_identity", {})
    if identity.get("index_id") != index_manifest["index_id"] or identity.get("scope") != report["scope"]:
        raise ValueError("Validation index/scope differs from the term bank")
    if report.get("lock", {}).get("corpus_hash", index_manifest["corpus_hash"]) != index_manifest["corpus_hash"]:
        raise ValueError("Validation corpus fingerprint differs from the term bank")
    source_hashes = {}
    for name in ("predictions.jsonl", "error_cases.csv"):
        source = report_path.parent / name
        actual = file_sha256(source)
        if report.get("output_sha256", {}).get(name) != actual:
            raise ValueError("Validation source checksum mismatch: " + name)
        source_hashes[name] = actual
    with (report_path.parent / "error_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        error_rows = list(csv.DictReader(stream))
    cases, seen, counts = [], set(), Counter()
    for line in (report_path.parent / "predictions.jsonl").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        prediction = json.loads(line)
        if prediction.get("baseline") != "B1":
            continue
        qid, aid = prediction.get("question_id"), prediction.get("audio_id")
        key = qid, aid
        if not isinstance(qid, str) or not qid or key in seen:
            raise ValueError("Invalid/duplicate validation B1 observation")
        seen.add(key)
        status, ranking = prediction.get("status"), prediction.get("ranking")
        if not isinstance(status, str) or not status or not isinstance(ranking, list):
            raise ValueError("Validation prediction lacks status/ranking")
        reasons = []
        if status != "ok":
            reasons.append("failure")
        elif prediction.get("answerable") is True:
            recall = prediction.get("recall_at_5")
            if type(recall) not in (float, int) or not math.isfinite(recall) or not 0 <= recall <= 1:
                raise ValueError("Answerable validation prediction lacks Recall@5")
            if recall < 1:
                reasons.append("top5_gold_coverage_miss")
        elif prediction.get("answerable") is False and ranking:
            reasons.append("unanswerable_nonempty_not_semantic_support")
        if not reasons:
            continue
        counts.update(reasons)
        cases.append({"scope": report["scope"], "split": report["split"], "index_id": index_manifest["index_id"],
                      "question_id": qid, "audio_id": aid, "condition": prediction.get("condition"),
                      "category": prediction.get("category"), "status": status, "reasons": reasons,
                      "query": prediction.get("transcript"), "transcript": prediction.get("transcript"),
                      "clean_question_text": prediction.get("question_text"), "ranking": ranking,
                      "recorded_asr_status": prediction.get("recorded_asr_status"),
                      "review_status": "pending_owner_semantic_review",
                      "usage": "analysis_only_not_inference_inputs_or_causal_ASR_proof"})
    cases.sort(key=lambda row: (row["question_id"], row["audio_id"] or ""))
    return cases, {"scope": report["scope"], "split": report["split"], "source_report_sha256": file_sha256(report_path),
                   "source_output_sha256": source_hashes, "source_error_rows": len(error_rows),
                   "observed_b1": len(seen), "exported_b1": len(cases), "candidate_reasons": dict(sorted(counts.items())),
                   "coverage_policy": "coverage_complete means M5 observations accounted, not successful ASR on every audio",
                   "usage": "validation_analysis_only; not approved repair rules or inference input"}


def export_support(rows, index_manifest, out, *, validation_run=None, max_terms=500, min_count=2):
    """Publish a fresh support bundle. A bank always requires independent TV4 review."""
    out = Path(out)
    if out.exists():
        raise FileExistsError("Refusing to overwrite a repair-support bundle")
    terms = term_candidates(rows, max_terms=max_terms, min_count=min_count)
    cases, analysis = validation_error_candidates(validation_run, index_manifest) if validation_run else ([], None)
    scope = _scope(index_manifest)
    out.mkdir(parents=True, exist_ok=False)
    term_path = out / "term_candidates.jsonl"
    term_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in terms), encoding="utf-8")
    manifest = {"schema_version": 1, "status": "requires_tv4_review", "scope": scope,
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "glossary_approved": False,
                "index_id": index_manifest["index_id"], "corpus_id": index_manifest["corpus_id"],
                "corpus_hash": index_manifest["corpus_hash"], "corpus_status": index_manifest.get("corpus_status"),
                "corpus_origin_scope": index_manifest.get("corpus_scope"), "model": index_manifest.get("embedding"),
                "term_file": term_path.name, "term_file_sha256": file_sha256(term_path), "terms": len(terms),
                "max_terms": max_terms, "min_count": min_count, "extraction_rules": EXTRACTION_RULES,
                "term_inputs": "index chunk text and provenance only; no questions/answers/gold/ASR input",
                "m6_complete": False, "b2_status": "blocked_pending_tv4_repair_and_tv6_adapter",
                "analysis": analysis}
    if analysis is not None:
        sidecar = out / "b1_error_candidates.jsonl"
        sidecar.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in cases), encoding="utf-8")
        manifest["analysis"].update(file=sidecar.name, sha256=file_sha256(sidecar))
    (out / "bank_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
