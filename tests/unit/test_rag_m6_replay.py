"""M6 exact repairs and semantic-audit guards, no model I/O."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from voicerag.common.schemas import Passage
from voicerag.rag.eval_data import DatasetBlocked
from voicerag.rag.index import file_hash
from voicerag.rag.repair_eval import digest_text, load_base, load_repairs, method_identity, replay, semantic_audit


def sample():
    def row(aid, transcript, status="ok"):
        return {"baseline": "B1", "question_id": "q", "audio_id": aid, "condition": "synthetic", "transcript": transcript,
                "question_text": "CLEAN QUESTION MUST NEVER BE SENT TO REPAIR OR RETRIEVE", "answerable": True,
                "gold_chunk_ids": ["c"], "expected_action": "answer", "category": "synthetic", "status": status,
                "recorded_asr_status": "ok" if status == "ok" else "NO_SPEECH", "recorded_asr_ms": None,
                "ranking": [{"chunk_id": "c", "doc_id": "d", "page": 1, "score": 1.0}] if status == "ok" else [],
                "retrieval_attempted": status == "ok", "query_sha256": digest_text(transcript),
                "encode_ms": 123, "search_ms": 456, "elapsed_ms": 789}
    rows = [row("keep", "raw keep"), row("change", "raw noisy"), row("clarify", "raw uncertain"),
            row("missing", "raw missing repair"), row("failed", "", "asr_no_speech")]
    records = {}
    for source, decision, query in ((rows[0], "keep", "raw keep"), (rows[1], "repair", "corpus term corrected"), (rows[2], "clarify", "")):
        records[("q", source["audio_id"])] = {"question_id": "q", "audio_id": source["audio_id"], "method_id": "fixture-method",
            "original_transcript": source["transcript"], "original_transcript_sha256": digest_text(source["transcript"]),
            "status": "ok", "reason": "Scripted fixture", "elapsed_ms": None, "decision": decision, "repaired_query": query,
            "route": "clarify" if decision == "clarify" else "document", "action": "clarify" if decision == "clarify" else "answer"}
    return rows, records


def inputs(tmp_path):
    rows, records = sample()
    base = {"scope": "fixture", "split": "validation", "dataset_identity": {"index_id": "index", "scope": "fixture"},
            "output_sha256": {"predictions.jsonl": "a" * 64}}
    bank = {"scope": "fixture", "term_file_sha256": "b" * 64, "index_id": "index"}
    path = tmp_path / "repairs.jsonl"; lockpath = tmp_path / "lock.json"
    lock = {"schema_version": 1, "scope": "fixture", "split": "validation", "status": "scripted_fixture_only", "execution": "replay_scripted_fixture",
            "base_identity": deepcopy(base["dataset_identity"]), "base_predictions_sha256": "a" * 64,
            "method_id": "fixture-method", "tv4_revision": "scripted-not-owner", "tv6_revision": "fixture-adapter",
            "method_config_sha256": "c" * 64, "term_bank_sha256": "b" * 64, "adapter_file_sha256": "d" * 64}
    def publish(values=None):
        path.write_text("".join(json.dumps(r) + "\n" for r in (values if values is not None else records.values())), encoding="utf-8")
        lock["repair_outputs_sha256"] = file_hash(path); lockpath.write_text(json.dumps(lock), encoding="utf-8")
    publish()
    return rows, records, base, bank, path, lockpath, lock, publish


@pytest.mark.parametrize("defect", ["duplicate", "unknown", "transcript", "hash", "method", "abstain", "route", "keep_changed", "fake_repair", "latency", "failed_asr"])
def test_repair_outputs_cannot_mix_inputs_or_invent_decisions(tmp_path, defect):
    rows, records, base, bank, path, lockpath, lock, publish = inputs(tmp_path)
    values = deepcopy(list(records.values()))
    if defect == "duplicate": values.append(deepcopy(values[0]))
    elif defect == "unknown": values[0]["audio_id"] = "unknown"
    elif defect == "transcript": values[0]["original_transcript"] = "clean question instead of ASR"
    elif defect == "hash": values[0]["original_transcript_sha256"] = "wrong"
    elif defect == "method": values[0]["method_id"] = "other"
    elif defect == "abstain": values[0]["action"] = "abstain"
    elif defect == "route": values[2]["route"] = "document"
    elif defect == "keep_changed": values[0]["repaired_query"] = "changed"
    elif defect == "fake_repair": values[1]["repaired_query"] = values[1]["original_transcript"]
    elif defect == "latency": values[0]["elapsed_ms"] = float("nan")
    elif defect == "failed_asr": values[0]["audio_id"] = "failed"
    publish(values)
    with pytest.raises(ValueError): load_repairs(path, lockpath, base_report=base, b1=rows, bank_manifest=bank, scope="fixture")


def test_missing_repair_and_clarify_remain_in_denominator_without_retrieval_or_stale_timing():
    from voicerag.rag.repair_metrics import summarize_paired
    rows, records = sample(); calls = []
    metadata = [{"chunk_id": "c", "doc_id": "d", "page_start": 1, "text": "synthetic evidence"}]
    def retrieve(query, k):
        calls.append((query, k)); return [Passage("c", "d", 1, "synthetic evidence", 1.0)]
    b2, audit = replay(rows, records, retrieve, index_rows=metadata, diagnostics=lambda: {"last_timings": {"encode_ms": 3, "search_ms": 1, "total_ms": 4}})
    assert calls == [("raw keep", 10), ("corpus term corrected", 10)]
    assert [r["status"] for r in b2] == ["ok", "ok", "clarify", "missing_repair", "asr_no_speech"]
    assert all(r["transcript"] == source["transcript"] for r, source in zip(b2, rows))
    assert all(r["encode_ms"] is None and r["query_sha256"] is None for r in b2[2:])
    assert len(b2) == len(rows) and all(r["recall_at_5"] == 0 for r in b2[2:])
    summary = summarize_paired(rows, b2)
    assert next(r for r in summary if r["aggregation"] == "audio" and r["condition_scope"] == "all" and r["baseline"] == "B2")["n"] == 5
    assert semantic_audit(audit)["wrong_rate_on_known_judgments"] is None


def test_semantic_review_is_hash_bound_and_pending_is_not_zero_error(tmp_path):
    rows, records = sample()
    _, audit = replay(rows, records, lambda *_: [], index_rows=[])
    pending = semantic_audit(audit)
    assert pending["edited"] == pending["pending"] == 1 and pending["reviewed"] == 0
    changed = next(r for r in audit if r["decision"] == "repair")
    review = {**changed, "meaning_review": "meaning_changed", "reviewer": "synthetic test reviewer", "review_notes": "Fixture-only rubric test"}
    path = tmp_path / "review.jsonl"; path.write_text(json.dumps(review))
    result = semantic_audit(audit, path)
    assert result["wrong"] == 1 and result["wrong_rate_on_known_judgments"] == 1
    review["repaired_query_sha256"] = "changed-after-audit"; path.write_text(json.dumps(review))
    with pytest.raises(ValueError): semantic_audit(audit, path)


def test_lock_tamper_and_test_selection_gate(tmp_path):
    rows, records, base, bank, path, lockpath, lock, publish = inputs(tmp_path)
    with path.open("a") as f: f.write("\n")
    with pytest.raises(ValueError): load_repairs(path, lockpath, base_report=base, b1=rows, bank_manifest=bank, scope="fixture")
    publish(); base["split"] = lock["split"] = "test"; publish()
    with pytest.raises(DatasetBlocked): load_repairs(path, lockpath, base_report=base, b1=rows, bank_manifest=bank, scope="fixture")
    prior = {"status": "running", "scope": "fixture", "execution": lock["execution"], "dataset_identity": base["dataset_identity"],
             "method_identity": method_identity(lock), "split": "validation", "all_pairs_accounted": True}
    prior_path = tmp_path / "prior.json"; prior_path.write_text(json.dumps(prior))
    lock["method_selection"] = {"decision": "accepted_by_review", "validation_report_sha256": file_hash(prior_path), "review_record": "synthetic unit only"}; publish()
    with pytest.raises(ValueError, match="not locked"):
        load_repairs(path, lockpath, base_report=base, b1=rows, bank_manifest=bank, scope="fixture", validation_report=prior_path)
