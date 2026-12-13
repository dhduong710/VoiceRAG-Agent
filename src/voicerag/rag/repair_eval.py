"""M6 recorded-query replay and audit. This module does not implement TV4 repair."""
from copy import deepcopy
from hashlib import sha256
import json
import math
import re
from pathlib import Path

from voicerag.rag.eval_data import DatasetBlocked, read_rows
from voicerag.rag.eval_run import execute, latency_summary, write_csv
from voicerag.rag.index import file_hash

METHOD_FIELDS = ("method_id", "tv4_revision", "tv6_revision", "method_config_sha256", "term_bank_sha256", "adapter_file_sha256")


def digest_text(text):
    return sha256(text.encode("utf-8")).hexdigest()


def eligible(row):
    return (row.get("audio_id") is not None and row.get("recorded_asr_status") == "ok"
            and isinstance(row.get("transcript"), str) and bool(row["transcript"].strip()))


def load_base(run, *, scope, config_hash, index_id):
    run = Path(run)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    if (report.get("scope") != scope or report.get("status") not in {"fixture_completed", "completed", "completed_with_errors"}
            or report.get("coverage_complete") is not True
            or report.get("dataset_identity", {}).get("index_id") != index_id
            or report["dataset_identity"].get("rag_config_sha256") != config_hash):
        raise ValueError("B0/B1 report scope/index/config/accounted coverage mismatch")
    for name in ("predictions.jsonl", "summary.csv"):
        if file_hash(run / name) != report.get("output_sha256", {}).get(name):
            raise ValueError("B0/B1 output checksum mismatch: " + name)
    rows = read_rows(run / "predictions.jsonl")
    b0, b1 = ([r for r in rows if r.get("baseline") == b] for b in ("B0", "B1"))
    if (len(b0) != report.get("actual_b0") or len(b1) != report.get("actual_b1")
            or len(rows) != len(b0) + len(b1)):
        raise ValueError("Cached B0/B1 observation counts disagree")
    # Rechecking paired support protects denominator and baseline reuse.
    from voicerag.rag.eval_metrics import summarize
    summarize(b0, b1)
    return report, rows


def method_identity(lock):
    return {key: lock[key] for key in METHOD_FIELDS}


def load_repairs(path, lock_path, *, base_report, b1, bank_manifest, scope, validation_report=None):
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    if (type(lock.get("schema_version")) is not int or lock.get("schema_version") != 1 or lock.get("scope") != scope
            or base_report.get("scope") != scope or bank_manifest.get("scope") != scope
            or lock.get("base_identity") != base_report["dataset_identity"]
            or lock.get("split") != base_report["split"]
            or lock.get("base_predictions_sha256") != base_report["output_sha256"]["predictions.jsonl"]
            or lock.get("repair_outputs_sha256") != file_hash(path)
            or lock.get("term_bank_sha256") != bank_manifest["term_file_sha256"]
            or bank_manifest["index_id"] != base_report["dataset_identity"]["index_id"]):
        raise ValueError("Repair lock/source transcripts/term bank identity mismatch")
    if any(not isinstance(lock.get(k), str) or not lock[k].strip() for k in METHOD_FIELDS):
        raise ValueError("Exact method/config/TV4/TV6/adapter provenance is required")
    if any(not re.fullmatch(r"[0-9a-f]{64}", lock[k]) for k in METHOD_FIELDS if k.endswith("_sha256")):
        raise ValueError("Method/config/adapter/term checksum must be exact SHA-256")
    if scope == "fixture":
        if lock.get("status") != "scripted_fixture_only" or lock.get("execution") != "replay_scripted_fixture":
            raise ValueError("Scripted fixtures must not claim real query repair")
    elif (lock.get("status") != "locked" or lock.get("execution") != "replay_recorded_owner_outputs"
          or not isinstance(lock.get("adapter_review_record"), str) or not lock["adapter_review_record"].strip()
          or not isinstance(lock.get("term_bank_review_record"), str) or not lock["term_bank_review_record"].strip()):
        raise DatasetBlocked(["Reviewed TV4 repair outputs and TV6 adapter handoff required; real B2 remains BLOCKED"])
    if base_report["split"] == "test":
        if validation_report is None:
            raise DatasetBlocked(["B2 test requires paired validation and a reviewed method-selection lock"])
        previous = json.loads(Path(validation_report).read_text(encoding="utf-8"))
        selection = lock.get("method_selection", {})
        if (previous.get("dataset_identity") != base_report["dataset_identity"]
                or previous.get("method_identity") != method_identity(lock)
                or previous.get("scope") != scope or previous.get("execution") != lock["execution"]
                or previous.get("status") != ("fixture_replay_completed" if scope == "fixture" else "recorded_replay_completed")
                or previous.get("split") not in {"val", "validation"}
                or previous.get("all_pairs_accounted") is not True
                or selection.get("decision") != "accepted_by_review"
                or selection.get("validation_report_sha256") != file_hash(validation_report)
                or not selection.get("review_record")):
            raise ValueError("B2 test method/config is not locked to reviewed validation")
    expected = {(r["question_id"], r["audio_id"]): r for r in b1 if r["audio_id"] is not None}
    found = {}
    for record in read_rows(path):
        key = record.get("question_id"), record.get("audio_id")
        if key in found or key not in expected:
            raise ValueError("Duplicate/unknown repair question/audio join")
        raw = expected[key]
        if not eligible(raw):
            raise ValueError("Repair record must not claim to repair absent/failed/blank ASR input")
        if (record.get("method_id") != lock["method_id"] or record.get("original_transcript") != raw["transcript"]
                or record.get("original_transcript_sha256") != digest_text(raw["transcript"])):
            raise ValueError("Repair output belongs to another method/original transcript")
        if record.get("status") not in {"ok", "error"} or not isinstance(record.get("reason"), str) or not record["reason"].strip():
            raise ValueError("Explicit repair status/reason required")
        elapsed = record.get("elapsed_ms")
        if elapsed is not None and (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0):
            raise ValueError("Invalid recorded repair latency")
        if record["status"] == "ok":
            decision = record.get("decision")
            query = record.get("repaired_query")
            if (decision not in {"keep", "repair", "clarify"} or not isinstance(query, str)
                    or record.get("action") != ("clarify" if decision == "clarify" else "answer")
                    or record.get("route") != ("clarify" if decision == "clarify" else "document")
                    or decision != "clarify" and not query.strip()
                    or decision == "keep" and query != raw["transcript"]
                    or decision == "repair" and query == raw["transcript"]):
                raise ValueError("Inconsistent repair decision/query/PreparedQuery action-route; abstain unsupported")
        found[key] = record
    return lock, found


def replay(b1, records, retrieve, *, index_rows, diagnostics=lambda: {}, backend_unavailable=None):
    from voicerag.rag.repair_metrics import score_repair
    results, audit = [], []
    for source in b1:
        row = deepcopy(source)
        row.update(baseline="B2", ranking=[], retrieval_attempted=False, encode_ms=None, search_ms=None,
                   retrieval_total_ms=None, elapsed_ms=0.0, repair_action=None, recorded_repair_ms=None,
                   repaired_query=None, repair_reason=None, query_sha256=None)
        for key in ("error_type", "error_code", "backend_unavailable_before_query"): row.pop(key, None)
        record = records.get((row["question_id"], row["audio_id"]))
        if not eligible(source):
            # Preserve input error rather than a stale previous retrieval error.
            row["status"] = source["status"]
        elif record is None:
            row["status"] = "missing_repair"
        elif record["status"] != "ok":
            row.update(status="repair_error", repair_reason=record["reason"], recorded_repair_ms=record.get("elapsed_ms"))
        else:
            row.update(repair_action=record["decision"], repaired_query=record["repaired_query"],
                       repair_reason=record["reason"], recorded_repair_ms=record.get("elapsed_ms"))
            if record["decision"] == "clarify":
                row["status"] = "clarify"
            else:
                # Reuse the tested retrieval executor with a minimal inference
                # context. Clean question/gold are never passed to retrieve.
                q = {"question_id": source["question_id"], "question_text": source["question_text"],
                     "answerable": source["answerable"], "category": source["category"],
                     "expected_action": source["expected_action"], "gold_chunk_ids": source["gold_chunk_ids"]}
                pair = {"question": q, "audio": {"audio_id": source["audio_id"], "condition": source["condition"]},
                        "asr": {"transcript": record["repaired_query"], "status": "ok", "elapsed_ms": source["recorded_asr_ms"]}}
                from types import SimpleNamespace
                probe = SimpleNamespace(questions=[], pairs=[pair], coverage={"b0_expected": 0, "b1_expected": 1})
                computed = execute(probe, retrieve, index_rows=index_rows, diagnostics=diagnostics, backend_unavailable=backend_unavailable)[0]
                for key in ("status", "ranking", "retrieval_attempted", "encode_ms", "search_ms", "retrieval_total_ms", "elapsed_ms", "query_sha256",
                            "error_type", "error_code", "backend_unavailable_before_query"):
                    if key in computed: row[key] = computed[key]
        row.update(score_repair(row))
        changed = row["repair_action"] == "repair"
        audit.append({"question_id": row["question_id"], "audio_id": row["audio_id"], "condition": row["condition"],
                      "original_transcript": row["transcript"], "repaired_query": row["repaired_query"],
                      "decision": row["repair_action"], "status": row["status"], "reason": row["repair_reason"],
                      "original_transcript_sha256": digest_text(row["transcript"]) if isinstance(row["transcript"], str) else None,
                      "repaired_query_sha256": digest_text(row["repaired_query"]) if isinstance(row["repaired_query"], str) else None,
                      "meaning_review": "pending" if changed else "not_edited", "reviewer": "", "review_notes": ""})
        results.append(row)
    return results, audit


def semantic_audit(audit, review_path=None):
    """Never infer preservation of meaning from Recall, edit distance or similarity."""
    changed = {(r["question_id"], r["audio_id"]): r for r in audit if r["decision"] == "repair"}
    reviewed = {}
    if review_path:
        for item in read_rows(review_path):
            key = item.get("question_id"), item.get("audio_id")
            expected = changed.get(key)
            if (key in reviewed or expected is None
                    or item.get("original_transcript_sha256") != expected["original_transcript_sha256"]
                    or item.get("repaired_query_sha256") != expected["repaired_query_sha256"]
                    or item.get("meaning_review") not in {"intended_meaning_preserved", "meaning_changed", "uncertain"}
                    or not item.get("reviewer") or not item.get("review_notes")):
                raise ValueError("Invalid/duplicate semantic audit or query hash mismatch")
            reviewed[key] = item
    for key, item in reviewed.items():
        for field in ("meaning_review", "reviewer", "review_notes"):
            changed[key][field] = item[field]
    wrong = sum(r["meaning_review"] == "meaning_changed" for r in reviewed.values())
    uncertain = sum(r["meaning_review"] == "uncertain" for r in reviewed.values())
    known = len(reviewed) - uncertain
    return {"edited": len(changed), "reviewed": len(reviewed), "wrong": wrong, "uncertain": uncertain,
            "pending": len(changed) - len(reviewed), "known_judgments": known,
            "wrong_rate_on_known_judgments": wrong / known if known else None,
            "note": "Unknown/pending is not zero wrong edits; human/audio-intent rubric, not retrieval metrics"}


def write_replay(out, base_report, base_rows, b2, audit, lock, *, review_path=None):
    from voicerag.rag.repair_metrics import paired_changes, summarize_paired
    b1 = [r for r in base_rows if r["baseline"] == "B1"]
    summary = summarize_paired(b1, b2)
    semantic = semantic_audit(audit, review_path)
    all_rows = base_rows + b2
    (out / "predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows), encoding="utf-8")
    write_csv(out / "paired_b1_b2.csv", summary, list(dict.fromkeys(k for r in summary for k in r)))
    write_csv(out / "repair_audit.csv", audit, list(audit[0]) if audit else ["question_id", "audio_id", "status", "meaning_review"])
    report = {"schema_version": 1, "status": "fixture_replay_completed" if lock["scope"] == "fixture" else "recorded_replay_completed",
              "m6_complete": False, "real_b2_executed": False, "scope": lock["scope"], "split": base_report["split"],
              "dataset_identity": base_report["dataset_identity"], "method_identity": method_identity(lock),
              "execution": lock["execution"], "all_pairs_accounted": len(b1) == len(b2),
              "b0_observations_reused": sum(r["baseline"] == "B0" for r in base_rows), "b1_pairs": len(b1), "b2_pairs": len(b2),
              "delta": "B2 minus B1", "paired_changes": paired_changes(b1, b2), "semantic_audit": semantic,
              "clarify_pairs": sum(r["status"] == "clarify" for r in b2), "missing_repair_pairs": sum(r["status"] == "missing_repair" for r in b2),
              "b2_latency": latency_summary([{**r, "baseline": "B1"} for r in b2])["B1"],
              "repair_latency": "Only recorded_repair_ms is provider timing; file replay time is not repair inference latency",
              "selection": {"decision": "retain_B1_default", "reason": "No automatic method acceptance from replay/fixture; real validation and semantic/rubric review required"},
              "output_sha256": {name: file_hash(out / name) for name in ("predictions.jsonl", "paired_b1_b2.csv", "repair_audit.csv")}}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
