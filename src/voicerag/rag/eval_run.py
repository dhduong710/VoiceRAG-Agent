"""Retrieval-only M5 B0/B1 execution. No routing, history, LLM or query repair."""
from collections import Counter, defaultdict
import csv
from difflib import SequenceMatcher
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
import unicodedata
import re

from voicerag.rag.eval_data import evaluation_identity


def execute(dataset, retrieve, *, index_rows, diagnostics=lambda: {}, backend_unavailable=None):
    """Only the query string and fixed k=10 are passed to inference, never gold."""
    from voicerag.rag.eval_metrics import score_row

    allowed = {r["chunk_id"]: r for r in index_rows}
    observations = []

    def attempt(question, pair=None):
        audio, asr = (pair["audio"], pair["asr"]) if pair else (None, None)
        baseline = "B1" if pair is not None else "B0"
        query = question["question_text"] if baseline == "B0" else asr["transcript"] if asr else None
        row = {"baseline": baseline, "question_id": question["question_id"], "audio_id": audio["audio_id"] if audio else None,
               "condition": audio["condition"] if audio else None, "answerable": question["answerable"],
               "category": question["category"], "expected_action": question["expected_action"],
               "gold_chunk_ids": list(question["gold_chunk_ids"]), "status": "ok", "ranking": [],
               "retrieval_attempted": False, "encode_ms": None, "search_ms": None, "retrieval_total_ms": None,
               "recorded_asr_ms": asr.get("elapsed_ms") if asr else None,
               "query_sha256": sha256(query.encode("utf-8")).hexdigest() if query is not None else None,
               "question_text": question["question_text"], "transcript": asr["transcript"] if asr else None,
               "recorded_asr_status": asr["status"] if asr else None}
        started = perf_counter()
        if baseline == "B1":
            if audio is None: row["status"] = "missing_audio"
            elif asr is None: row["status"] = "missing_asr"
            elif asr["status"] != "ok":
                row["status"] = {"NO_SPEECH": "asr_no_speech", "BAD_AUDIO": "asr_bad_audio"}.get(asr["status"], "asr_error")
            elif not query.strip(): row["status"] = "asr_empty"
        if row["status"] == "ok":
            if backend_unavailable is not None:
                row.update(status="retrieval_error", backend_unavailable_before_query=True, **backend_unavailable)
                row["elapsed_ms"] = (perf_counter() - started) * 1000
                row.update(score_row(row))
                return row
            row["retrieval_attempted"] = True
            try:
                passages = list(retrieve(query, 10))
                if len(passages) > 10 or len({p.chunk_id for p in passages}) != len(passages):
                    raise ValueError("Duplicate IDs or more than requested top10")
                for p in passages:
                    source = allowed.get(p.chunk_id)
                    if (source is None or (p.doc_id, p.page, p.text) != (source["doc_id"], source["page_start"], source["text"])
                            or type(p.score) not in (float, int) or not math.isfinite(p.score)):
                        raise ValueError("Invalid ranker metadata/score")
                if [(p.score, p.chunk_id) for p in passages] != sorted(((p.score, p.chunk_id) for p in passages), key=lambda x: (-x[0], x[1])):
                    raise ValueError("Ranker order is not score-descending with deterministic ties")
                row["ranking"] = [{"chunk_id": p.chunk_id, "doc_id": p.doc_id, "page": p.page, "score": float(p.score)} for p in passages]
                # Read timings only after this successful, nonblank call. Errors and
                # skipped ASR rows must never inherit the prior call's diagnostics.
                timings = diagnostics().get("last_timings", {})
                for field, key in (("encode_ms", "encode_ms"), ("search_ms", "search_ms"), ("retrieval_total_ms", "total_ms")):
                    value = timings.get(key)
                    if type(value) in (int, float) and math.isfinite(value) and value >= 0: row[field] = value
            except Exception as exc:
                row.update(status="retrieval_error", ranking=[], encode_ms=None, search_ms=None, retrieval_total_ms=None,
                           error_type=type(exc).__name__, error_code=getattr(getattr(exc, "code", None), "value", None))
        row["elapsed_ms"] = (perf_counter() - started) * 1000
        row.update(score_row(row))
        return row

    b0 = [attempt(q) for q in dataset.questions]
    b1 = [attempt(p["question"], p) for p in dataset.pairs]
    observations.extend(b0); observations.extend(b1)
    assert len(b0) == dataset.coverage["b0_expected"] and len(b1) == dataset.coverage["b1_expected"]
    return observations


def distribution(values):
    if not values: return {"n": 0, "p50_ms": None, "p95_ms": None}
    return {"n": len(values), "p50_ms": median(values), "p95_ms": sorted(values)[math.ceil(len(values) * .95) - 1]}


def latency_summary(rows):
    result = {}
    for baseline in ("B0", "B1"):
        actual = [r for r in rows if r["baseline"] == baseline and r["retrieval_attempted"]]
        success = [r for r in actual if r["status"] == "ok"]
        result[baseline] = {"actual_calls": len(actual), "skipped": sum(r["baseline"] == baseline and not r["retrieval_attempted"] for r in rows),
                            "failed_calls": len(actual) - len(success),
                            "wall_all_attempts": distribution([r["elapsed_ms"] for r in actual]),
                            **{key: distribution([r[key] for r in success if r[key] is not None])
                               for key in ("encode_ms", "search_ms", "retrieval_total_ms")}}
    return result


def error_cases(rows):
    """Candidate causes only. Text differences are not WER without audio references."""
    errors = []
    b0 = {r["question_id"]: r for r in rows if r["baseline"] == "B0"}
    for row in rows:
        reasons = []
        if row["status"] != "ok": reasons.append(row["status"])
        elif row["answerable"] and row["recall_at_5"] < 1: reasons.append("gold_missing_from_top5")
        elif not row["answerable"] and row["ranking"]: reasons.append("unanswerable_nonempty_retrieval_not_semantic_support")
        if (row["baseline"] == "B1" and row["answerable"]
                and row["mrr_at_10"] < b0[row["question_id"]]["mrr_at_10"]): reasons.append("paired_rank_degradation")
        if not reasons: continue
        def tokens(s): return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", s or "").casefold())
        diff = Counter()
        if row["baseline"] == "B1" and row["transcript"] is not None and row["recorded_asr_status"] == "ok":
            for tag, a, b, c, d in SequenceMatcher(a=tokens(row["question_text"]), b=tokens(row["transcript"])).get_opcodes():
                if tag != "equal": diff[tag] += max(b - a, d - c)
        errors.append({"baseline": row["baseline"], "question_id": row["question_id"], "audio_id": row["audio_id"],
                       "condition": row["condition"], "category": row["category"], "status": row["status"],
                       "reasons": ";".join(reasons), "question_text": row["question_text"], "transcript": row["transcript"],
                       "gold_chunk_ids": json.dumps(row["gold_chunk_ids"]),
                       "top10_chunk_ids": json.dumps([p["chunk_id"] for p in row["ranking"]]),
                       "query_text_difference_counts": json.dumps(diff),
                       "candidate_review": "terms/names; omissions/substitutions; noise; chunk boundary/gold coverage (verify manually)",
                       "review_status": "pending", "confirmed_cause": "", "review_notes": ""})
    return errors


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_evaluation(settings, dataset, runtime, out, *, cold_phase, index_phase, backend_unavailable=None):
    from voicerag.rag.eval_metrics import summarize
    from voicerag.rag.index import file_hash

    report = {"schema_version": 1, "status": "running", "m5_complete": False, "scope": dataset.scope,
              "split": dataset.split, "coverage_complete": False, "join_coverage": dataset.coverage,
              "dataset_identity": evaluation_identity(dataset),
              "lock": dataset.lock, "search_k": 10, "app_top_k_unchanged": 5, "delta": "B0 minus B1",
              "cold_phase": {"scope": "model warm-up after index validation; excludes prior index phase", **cold_phase},
              "index_validation_phase": index_phase,
              "metric_policy": "answerable macro; non-ok answerable observations count as zero; unanswerable excluded from Recall/MRR",
              "inference_inputs": "B0 original clean text once/question; B1 "
                 + ("scripted fixture transcript" if dataset.scope == "fixture" else "exact recorded ASR transcript")
                 + " once/audio; no gold/history/repair/LLM"}
    # Own package access only; no shared schema or other owner's module is changed.
    index_rows = runtime._load().index.rows
    observations = execute(dataset, runtime.retrieve, index_rows=index_rows, diagnostics=runtime.diagnostics,
                           backend_unavailable=backend_unavailable)
    b0 = [r for r in observations if r["baseline"] == "B0"]
    b1 = [r for r in observations if r["baseline"] == "B1"]
    summary = summarize(b0, b1)
    errors = error_cases(observations)
    (out / "predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in observations), encoding="utf-8")
    metrics = ("recall_at_5", "mrr_at_10", "hit_at_5", "ndcg_at_5")
    write_csv(out / "retrieval_eval.csv", observations, ["baseline", "question_id", "audio_id", "condition", "answerable",
              "category", "expected_action", "status", "retrieval_attempted", *metrics, "elapsed_ms", "encode_ms", "search_ms", "recorded_asr_ms"])
    summary_fields = list(dict.fromkeys(k for row in summary for k in row))
    write_csv(out / "summary.csv", summary, summary_fields)
    error_fields = list(errors[0]) if errors else ["baseline", "question_id", "audio_id", "condition", "category", "status", "reasons",
                  "question_text", "transcript", "gold_chunk_ids", "top10_chunk_ids", "query_text_difference_counts", "candidate_review",
                  "review_status", "confirmed_cause", "review_notes"]
    write_csv(out / "error_cases.csv", errors, error_fields)
    errors_n = sum(r["status"] != "ok" for r in observations)
    unanswerable = defaultdict(Counter)
    for row in observations:
        if not row["answerable"]:
            key = (row["baseline"], row["category"], row["expected_action"])
            unanswerable[key]["n"] += 1
            unanswerable[key]["nonempty_ok"] += int(row["status"] == "ok" and bool(row["ranking"]))
            unanswerable[key]["empty_ok"] += int(row["status"] == "ok" and not row["ranking"])
            unanswerable[key]["errors"] += int(row["status"] != "ok")
    report.update(status="fixture_completed" if dataset.scope == "fixture" else "completed_with_errors" if errors_n else "completed",
                  coverage_complete=True, m5_complete=False,
                  official_metrics_available=dataset.scope == "official",
                  gate_note="Automated retrieval metrics/coverage only; error analysis and release review remain separate milestone evidence",
                  actual_b0=len(b0), actual_b1=len(b1), error_observations=errors_n,
                  warm_latency=latency_summary(observations), diagnostics=runtime.diagnostics(),
                  error_analysis={"all_error_cases_exported": len(errors), "minimum_review_cases": min(20, len(errors)),
                                  "reviewed": 0, "status": "automatic_candidates_pending_review_not_causal_ASR_labels"},
                  unanswerable_by_category=[{"baseline": k[0], "category": k[1], "expected_action": k[2], **v}
                                           for k, v in sorted(unanswerable.items())],
                  output_sha256={name: file_hash(out / name) for name in ("predictions.jsonl", "retrieval_eval.csv", "summary.csv", "error_cases.csv")})
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
