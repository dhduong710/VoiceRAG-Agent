"""M8 private report export and citation provenance checks; never a release approval."""
from copy import deepcopy
import json
import math
from pathlib import Path

from voicerag.rag.eval_data import DatasetBlocked, INPUTS, read_rows
from voicerag.rag.eval_metrics import score_row, summarize
from voicerag.rag.eval_run import write_csv
from voicerag.rag.index import file_hash
from voicerag.rag.repair_eval import load_base
from voicerag.rag.repair_metrics import score_repair, summarize_paired


def check_test_freeze(lock_path, *, data_root, cases, validation_report, repair_validation_report,
                      index_manifest, config_hash, code_state):
    """Check externally reviewed pretest lock; never read QA gold or ASR text."""
    lock_path = Path(lock_path)
    if not lock_path.is_file():
        raise DatasetBlocked(["Reviewed pretest freeze missing; do not open or run held-out test"])
    lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
    review = lock.get("review", {})
    if (type(lock.get("schema_version")) is not int or lock["schema_version"] != 1
            or lock.get("scope") != "official" or lock.get("status") != "approved_for_test"
            or lock.get("split") != "test" or lock.get("baselines") != ["B0", "B1", "B2"]
            or review.get("validation_selection") != "accepted"
            or any(not isinstance(review.get(k), str) or not review[k].strip() for k in ("reviewer", "record", "live_b2_handoff_record"))):
        raise DatasetBlocked(["Reviewed validation selection, live B2 handoff and exact B0/B1/B2 pretest freeze required"])
    if (code_state.get("git_dirty") is not False or not code_state.get("git_commit")
            or lock.get("code_commit") != code_state["git_commit"]
            or lock.get("rag_config_sha256") != config_hash or lock.get("index_id") != index_manifest["index_id"]
            or lock.get("corpus_hash") != index_manifest["corpus_hash"]
            or lock.get("embedding") != index_manifest["embedding"]):
        raise ValueError("Pretest code/config/corpus/index/model freeze mismatch or dirty checkout")
    paths = {key: Path(data_root) / relative for key, relative in INPUTS.items()}
    hashes = {key: file_hash(path) for key, path in paths.items()}
    if lock.get("input_sha256") != hashes or lock.get("cases_sha256") != file_hash(cases):
        raise ValueError("Frozen dataset or case-list checksum mismatch")
    asr = lock.get("asr_selection", {})
    policy = lock.get("retrieval_policy", {})
    if (not isinstance(asr, dict) or any(not isinstance(asr.get(k), str) or not asr[k].strip() for k in ("model_id", "checkpoint_version"))
            or not isinstance(asr.get("decoding_parameters"), dict) or not asr["decoding_parameters"]
            or not isinstance(policy, dict) or policy.get("search_k") != 10 or "min_score" not in policy):
        raise ValueError("Exact ASR revision/decoder and top10 retrieval policy required")
    identity = {"scope": "official", "index_id": index_manifest["index_id"], "rag_config_sha256": config_hash,
                "input_sha256": hashes, "asr_selection": lock.get("asr_selection"), "retrieval_policy": lock.get("retrieval_policy")}
    for name, path in (("validation_report", validation_report), ("repair_validation_report", repair_validation_report)):
        if lock.get(name + "_sha256") != file_hash(path):
            raise ValueError("Frozen validation evidence checksum mismatch: " + name)
        source = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if source.get("scope") != "official" or source.get("split") not in {"val", "validation"} or source.get("dataset_identity") != identity:
            raise ValueError("Freeze requires matching official validation, never fixture/test metrics")
        if name == "validation_report":
            release = source.get("lock", {})
            reviewed = release.get("review", {})
            if (source.get("coverage_complete") is not True or source.get("status") not in {"completed", "completed_with_errors"}
                    or source.get("official_metrics_available") is not True or release.get("status") != "locked"
                    or release.get("scope") != "official" or release.get("corpus_hash") != index_manifest["corpus_hash"]
                    or any(release.get(k) != identity[k] for k in ("input_sha256", "index_id", "asr_selection", "retrieval_policy", "rag_config_sha256"))
                    or reviewed.get("corpus") != "frozen" or reviewed.get("gold") != "approved"
                    or reviewed.get("splits") != "locked" or not reviewed.get("record")):
                raise ValueError("Reviewed M5 validation/release lock missing")
        elif (source.get("all_pairs_accounted") is not True or source.get("status") != "recorded_replay_completed"
              or source.get("execution") != "replay_recorded_owner_outputs" or not source.get("method_identity")
              or source["method_identity"] != lock.get("method_identity")):
            raise ValueError("B2 validation/method freeze mismatch")
    # Only IDs/splits/conditions are parsed, not question_text, gold or transcripts.
    splits = read_rows(paths["splits"])
    if len({r["question_id"] for r in splits}) != len(splits):
        raise ValueError("Duplicate question in frozen split map")
    selected = {r["question_id"] for r in splits if r["split"] == "test"}
    if not selected: raise ValueError("Frozen test question set must be nonempty")
    recordings = read_rows(paths["audio"])
    if len({r["audio_id"] for r in recordings}) != len(recordings):
        raise ValueError("Duplicate audio in frozen manifest")
    expected = set()
    for qid in selected:
        expected.add(("B0", qid, None, None))
        audio = [r for r in recordings if r["question_id"] == qid]
        for row in audio:
            if row.get("split") != "test" or not row.get("audio_id") or not row.get("condition"):
                raise ValueError("Test audio split/condition mismatch")
        for baseline in ("B1", "B2"):
            expected.update((baseline, qid, r["audio_id"], r["condition"]) for r in audio)
            if not audio: expected.add((baseline, qid, None, None))
    case_rows = read_rows(cases)
    if any(set(r) != {"baseline", "question_id", "audio_id", "condition"} for r in case_rows):
        raise ValueError("Freeze cases contain only baseline/question/audio/condition, no labels or text")
    actual = [(r["baseline"], r["question_id"], r["audio_id"], r["condition"]) for r in case_rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Fixed case list differs from complete B0/B1/B2 test support")
    return {"status": "pretest_freeze_verified", "m8_complete": False, "test_executed": False,
            "freeze_sha256": file_hash(lock_path), "questions": len(selected), "cases": len(expected),
            "gold_or_transcript_parsed": False, "review": review,
            "note": "Preflight only. Owner live B2, real QA, rerun and release reviews remain required"}


def verified_outputs(run, report, names):
    for name in names:
        if file_hash(run / name) != report.get("output_sha256", {}).get(name):
            raise ValueError("Source output checksum mismatch: " + name)


def audit_rankings(rows, index_rows):
    """Index/source location only; not PDF visual inspection or QA grounding."""
    mapping = {r["chunk_id"]: r for r in index_rows}
    if len(mapping) != len(index_rows):
        raise ValueError("Duplicate index mapping IDs")
    audit = []
    for row in rows:
        if any(cid not in mapping for cid in row["gold_chunk_ids"]):
            raise ValueError("Gold ID outside fixed index")
        expected = score_repair(row) if row["baseline"] == "B2" else score_row(row)
        for key, value in expected.items():
            stored = row.get(key)
            if (value is None and stored is not None or value is not None
                    and (type(stored) not in (int, float) or not math.isfinite(stored) or abs(stored - value) > 1e-12)):
                raise ValueError("Stored metrics differ from prediction ranking: " + key)
        ranking = row["ranking"]
        if len(ranking) > 10 or len({p["chunk_id"] for p in ranking}) != len(ranking):
            raise ValueError("Duplicate/over-depth prediction ranking")
        if row["status"] != "ok" and ranking:
            raise ValueError("Non-success observations must not contain stale citations")
        order = []
        for rank, passage in enumerate(ranking, 1):
            source = mapping.get(passage["chunk_id"])
            if (source is None or (passage.get("doc_id"), passage.get("page")) != (source["doc_id"], source["page_start"])
                    or type(passage.get("score")) not in (int, float) or not math.isfinite(passage["score"])):
                raise ValueError("Citation/source physical page or score mismatch")
            order.append((passage["score"], passage["chunk_id"]))
            audit.append({"baseline": row["baseline"], "question_id": row["question_id"], "audio_id": row["audio_id"],
                          "rank": rank, "in_top5_prefix": rank <= 5, "chunk_id": passage["chunk_id"],
                          "doc_id": source["doc_id"], "physical_pdf_page": source["page_start"],
                          "source_sha256": source["source_hash"], "index_location_check": "passed",
                          "pdf_visual_review": "not_performed_by_exporter", "qa_grounding_review": "pending_TV4"})
        if order != sorted(order, key=lambda p: (-p[0], p[1])):
            raise ValueError("Prediction ranking order/tie break mismatch")
    return audit


def export_handover(out, *, base_run, repair_run, scope, index_manifest, index_rows, config_hash):
    """Export already-run results. No inference, selection, freeze or test opening."""
    out, base_run = Path(out), Path(base_run)
    source, rows = load_base(base_run, scope=scope, config_hash=config_hash, index_id=index_manifest["index_id"])
    if source.get("split") not in {"val", "validation", "test"}:
        raise ValueError("Exact source split required")
    identity = source["dataset_identity"]
    if scope == "official":
        lock = source.get("lock", {})
        review = lock.get("review", {})
        if (source.get("official_metrics_available") is not True or index_manifest.get("corpus_scope") != "official"
                or type(lock.get("schema_version")) is not int or lock["schema_version"] != 1 or lock.get("scope") != "official"
                or lock.get("status") != "locked" or lock.get("corpus_hash") != index_manifest["corpus_hash"]
                or any(lock.get(k) != identity.get(k) or identity.get(k) is None for k in
                       ("input_sha256", "index_id", "asr_selection", "retrieval_policy", "rag_config_sha256"))
                or review.get("corpus") != "frozen" or review.get("gold") != "approved"
                or review.get("splits") != "locked" or not review.get("record")):
            raise DatasetBlocked(["Official export requires the reviewed M5 source lock; candidate origin is not approval"])
    verified_outputs(base_run, source, ("predictions.jsonl", "retrieval_eval.csv", "summary.csv", "error_cases.csv"))
    b0, b1 = ([r for r in rows if r["baseline"] == name] for name in ("B0", "B1"))
    summary = [{"comparison": "B0_minus_B1", **r} for r in summarize(b0, b1)]
    snapshots = {"B0_B1": {"path": str(base_run.resolve()), "report_sha256": file_hash(base_run / "report.json"),
                            "predictions_sha256": file_hash(base_run / "predictions.jsonl"), "split": source["split"],
                            "execution": "retrieval_only_recorded_ASR" if scope == "official" else "real_E5_scripted_ASR_fixture"}}
    b2, repair_report = [], None
    if repair_run is not None:
        repair_run = Path(repair_run)
        repair_report = json.loads((repair_run / "report.json").read_text(encoding="utf-8"))
        if (repair_report.get("scope") != scope or repair_report.get("dataset_identity") != identity
                or repair_report.get("split") != source["split"] or repair_report.get("all_pairs_accounted") is not True
                or repair_report.get("status") != ("fixture_replay_completed" if scope == "fixture" else "recorded_replay_completed")
                or repair_report.get("execution") != ("replay_scripted_fixture" if scope == "fixture" else "replay_recorded_owner_outputs")):
            raise ValueError("B2 report scope/split/identity/execution mismatch")
        verified_outputs(repair_run, repair_report, ("predictions.jsonl", "paired_b1_b2.csv", "repair_audit.csv"))
        repaired = read_rows(repair_run / "predictions.jsonl")
        b2 = [r for r in repaired if r.get("baseline") == "B2"]
        if [r for r in repaired if r.get("baseline") != "B2"] != rows:
            raise ValueError("B2 run changed cached B0/B1 observations")
        summary.extend({"comparison": "B2_minus_B1", **r} for r in summarize_paired(b1, b2))
        snapshots["B2"] = {"path": str(repair_run.resolve()), "report_sha256": file_hash(repair_run / "report.json"),
                           "predictions_sha256": file_hash(repair_run / "predictions.jsonl"), "split": source["split"],
                           "execution": repair_report["execution"], "live_repair_inference_measured_here": False}
    rows = deepcopy(rows + b2)
    audit = audit_rankings(rows, index_rows)
    # Validate everything above before producing any scored output.
    write_csv(out / "retrieval_eval.csv", rows, ["baseline", "question_id", "audio_id", "condition", "answerable",
              "category", "expected_action", "status", "retrieval_attempted", "recall_at_5", "mrr_at_10",
              "hit_at_5", "ndcg_at_5", "elapsed_ms", "encode_ms", "search_ms", "retrieval_total_ms",
              "recorded_asr_ms", "recorded_repair_ms"])
    write_csv(out / "metrics.csv", summary, list(dict.fromkeys(k for row in summary for k in row)))
    citation_fields = list(audit[0]) if audit else ["baseline", "question_id", "audio_id", "chunk_id", "physical_pdf_page", "index_location_check"]
    write_csv(out / "citation_audit.csv", audit, citation_fields)
    report = {"schema_version": 1, "status": "fixture_handover_verified" if scope == "fixture" else "official_report_exported_not_released",
              "scope": scope, "split": source["split"], "m8_complete": False, "release_status": "NOT_RELEASED",
              "dataset_identity": identity, "sources": snapshots,
              "observation_counts": {name: sum(r["baseline"] == name for r in rows) for name in ("B0", "B1", "B2")},
              "source_cases_retained": True, "citation_locations_checked": len(audit), "new_inference_calls": 0,
              "citation_check_scope": "retrieval/index provenance only; top5 prefix is not integrated QA citations or TV4 grounding review",
              "case_list_role": "postrun_export_not_pretest_freeze",
              "latency": {"B0_B1_source_warm": source.get("warm_latency"),
                          "B2_source_retrieval": repair_report.get("b2_latency") if repair_report else None,
                          "note": "Source timings only; export and recorded repair replay are not live repair/QA/E2E latency"},
              "semantic_audit": repair_report.get("semantic_audit") if repair_report else None,
              "pending_release_gates": ["reviewed pretest corpus/model/config/code/splits/case freeze and validation selection",
                  "fixed official B0/B1/B2 test results, with live owner B2 runner evidence", "real top5 integrated QA and TV4 grounding/citation review",
                  "TV6 >=10 real demo questions with follow-up/no-evidence/history/cancel traces",
                  "independent reviewer clean-environment index rebuild and test rerun", "draft PR, owner review and release approval"],
              "file_mapping": {"retrieval_eval.csv": "TV3 per-observation B0/B1 and optional B2 retrieval, recomputed/checked metrics",
                               "metrics.csv": "TV3 paired summaries; comparison column separates B0-B1 from B2-B1",
                               "run_manifest.json": "TV3 export provenance; distinct from TV6 experiment manifest.json",
                               "TV6 scores.csv/summary.csv": "Owner QA/experiment outputs, not generated or overwritten here"}}
    report["output_sha256"] = {name: file_hash(out / name) for name in ("retrieval_eval.csv", "metrics.csv", "citation_audit.csv")}
    for name, run in (("B0_B1", base_run), ("B2", repair_run)):
        if run is not None and (file_hash(Path(run) / "report.json") != snapshots[name]["report_sha256"]
                                or file_hash(Path(run) / "predictions.jsonl") != snapshots[name]["predictions_sha256"]):
            raise ValueError("Source changed during export")
    (out / "handover_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
