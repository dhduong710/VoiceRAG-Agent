"""M7 one-factor validation ablations over a complete unfiltered dense cache."""
from copy import deepcopy
import json
import math
from pathlib import Path
from time import perf_counter

from voicerag.rag.eval_data import DatasetBlocked, read_rows
from voicerag.rag.eval_metrics import summarize
from voicerag.rag.eval_run import write_csv
from voicerag.rag.index import file_hash


def variants(plan):
    if (type(plan.get("schema_version")) is not int or plan["schema_version"] != 1
            or not isinstance(plan.get("plan_id"), str) or not plan["plan_id"].strip()
            or plan.get("baseline") != {"k": 5, "min_score": None}):
        raise ValueError("Expected named M7 plan with reference k5/no cutoff")
    ks, cutoffs = plan.get("k_values"), plan.get("threshold_values")
    if (not isinstance(ks, list) or not ks or any(type(k) is not int or not 1 <= k <= 10 for k in ks)
            or len(ks) != len(set(ks)) or 5 not in ks
            or not isinstance(cutoffs, list) or not cutoffs or None not in cutoffs):
        raise ValueError("Unique k grid 1..10 and threshold grid including baseline required")
    seen = set()
    for value in cutoffs:
        if value is not None and (type(value) not in (int, float) or not -1 <= value <= 1 or not math.isfinite(value)):
            raise ValueError("Cutoffs must be finite cosine values, not booleans")
        if value in seen: raise ValueError("Duplicate cutoff")
        seen.add(value)
    result = [{"variant_id": "baseline", "axis": "reference", "k": 5, "min_score": None}]
    result.extend({"variant_id": f"k_{k}", "axis": "k", "k": k, "min_score": None} for k in ks if k != 5)
    result.extend({"variant_id": "cutoff_" + str(value), "axis": "min_score", "k": 5, "min_score": value}
                  for value in cutoffs if value is not None)
    if len(result) < 2: raise ValueError("Declare at least one actual ablation, not only a reference")
    return result


def load_cache(base_run, *, scope, index_manifest, index_rows, rag_config_hash):
    base_run = Path(base_run)
    report = json.loads((base_run / "report.json").read_text(encoding="utf-8"))
    # Reject held-out test before opening labels/rankings from predictions.
    if report.get("split") not in {"val", "validation"}:
        raise DatasetBlocked(["M7 ablations accept validation only; never tune on test"])
    identity = report.get("dataset_identity", {})
    if (report.get("scope") != scope or identity.get("scope") != scope
            or report.get("status") not in {"fixture_completed", "completed", "completed_with_errors"}
            or report.get("coverage_complete") is not True
            or report.get("search_k") != 10
            or identity.get("index_id") != index_manifest["index_id"]
            or identity.get("rag_config_sha256") != rag_config_hash):
        raise ValueError("Source validation report does not match scope/index/config/top10 cache")
    if scope == "official" and (not report.get("official_metrics_available") or index_manifest.get("corpus_scope") != "official"):
        raise ValueError("Synthetic/candidate cache must not be promoted to official validation")
    if scope == "official":
        lock = report.get("lock", {})
        review = lock.get("review", {})
        hashes = identity.get("input_sha256")
        asr = identity.get("asr_selection", {})
        if (not isinstance(hashes, dict) or set(hashes) != {"questions", "splits", "audio", "asr"}
                or any(not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h) for h in hashes.values())
                or not isinstance(asr, dict)
                or any(not isinstance(asr.get(key), str) or not asr[key].strip() for key in ("model_id", "checkpoint_version"))
                or not isinstance(asr.get("decoding_parameters"), dict) or not asr["decoding_parameters"]
                or type(lock.get("schema_version")) is not int or lock["schema_version"] != 1
                or lock.get("scope") != "official" or lock.get("status") != "locked"
                or lock.get("corpus_id") != index_manifest.get("corpus_id")
                or lock.get("index_id") != index_manifest["index_id"]
                or lock.get("corpus_hash") != index_manifest["corpus_hash"]
                or lock.get("input_sha256") != identity.get("input_sha256")
                or lock.get("rag_config_sha256") != rag_config_hash
                or lock.get("asr_selection") != identity.get("asr_selection")
                or lock.get("retrieval_policy") != identity.get("retrieval_policy")
                or review.get("corpus") != "frozen" or review.get("gold") != "approved"
                or review.get("splits") != "locked" or not isinstance(review.get("record"), str) or not review["record"].strip()):
            raise DatasetBlocked(["Reviewed official release lock is required; corpus origin scope is not freeze/approval"])
    policy = identity.get("retrieval_policy", {})
    if policy.get("search_k") != 10 or "min_score" not in policy or policy["min_score"] is not None:
        raise DatasetBlocked(["Unfiltered min_score:null top10 required; a filtered cache cannot recover discarded neighbors"])
    if file_hash(base_run / "predictions.jsonl") != report.get("output_sha256", {}).get("predictions.jsonl"):
        raise ValueError("Source predictions checksum mismatch")
    rows = read_rows(base_run / "predictions.jsonl")
    b0 = [r for r in rows if r.get("baseline") == "B0"]
    b1 = [r for r in rows if r.get("baseline") == "B1"]
    if (len(rows) != len(b0) + len(b1) or len(b0) != report.get("actual_b0") or len(b1) != report.get("actual_b1")):
        raise ValueError("Cached observation counts/baselines disagree")
    summarize(b0, b1)
    mapping = {r["chunk_id"]: r for r in index_rows}
    if len(mapping) != len(index_rows) or len(index_rows) != index_manifest["count"]:
        raise ValueError("Index mapping cardinality mismatch")
    depth = min(10, len(index_rows))
    for row in rows:
        if any(cid not in mapping for cid in row["gold_chunk_ids"]):
            raise ValueError("Gold IDs do not belong to this fixed index; chunk remapping must be reviewed")
        ranking = row["ranking"]
        if row["status"] != "ok":
            if ranking: raise ValueError("Failed observations must not carry stale rankings")
            continue
        if len(ranking) != depth or len({p["chunk_id"] for p in ranking}) != len(ranking):
            raise ValueError("Cache is not a complete unfiltered top10 ranking")
        for p in ranking:
            source = mapping.get(p["chunk_id"])
            if (source is None or (p.get("doc_id"), p.get("page")) != (source["doc_id"], source["page_start"])
                    or type(p.get("score")) not in (int, float) or not math.isfinite(p["score"])):
                raise ValueError("Invalid cached score or source metadata")
        keys = [(p["score"], p["chunk_id"]) for p in ranking]
        if keys != sorted(keys, key=lambda x: (-x[0], x[1])):
            raise ValueError("Cached dense rank order/tie break is invalid")
    return report, rows


def fine_tune_decision(source, *, data_root, training_source):
    """Evidence inventory, never starts training or fabricates semantic review."""
    data_root = Path(data_root).resolve()
    candidates = {name: data_root / relative for name, relative in {
        "qa_gold_release_supplied": "retrieval/evaluation_lock.json",
        "train_pairs_supplied": "retrieval/train_pairs.jsonl",
        "negative_semantic_review_supplied": "audits/train_negative_review.json",
        "training_resource_budget_supplied": "retrieval/training_budget.json",
    }.items()}
    checks = {
        "official_b0_b1_validation_present": source.get("scope") == "official" and source.get("status") == "completed",
        "official_stability_reviewed": source.get("stability_review", {}).get("status") == "reviewed_stable",
        **{name: path.is_file() for name, path in candidates.items()},
    }
    missing = [key for key, value in checks.items() if not value]
    return {"decision": "NO_GO" if missing else "REVIEW_REQUIRED_NOT_AUTO_GO", "training_executed": False,
            "b3_executed": False, "b4_executed": False, "prerequisite_inventory": checks,
            "blocking_inventory": missing,
            "data_root": str(data_root),
            "candidate_evidence": {name: {"path": str(path), "sha256": file_hash(path) if path.is_file() else None}
                                   for name, path in candidates.items()},
            "b2_workstream": "TV4 repair/TV6 adapter owners assigned; delivered real method pending per M6 ticket",
            "b2_note": "An owner handling B2 may satisfy that prerequisite; B2 pending alone is not the reason to ban fine-tuning",
            "training_source_sha256": file_hash(training_source),
            "training_source_status": "not executed or certified by this ablation task",
            "review_note": "File presence is not approval. Train-only gold/negative audit and measured resource budget need owner review before any training",
            "action": "Skip optional B3/B4 and preserve B0/B1/B2 work; complete ablations/error analysis"}


def run_ablation(out, source, rows, plan, *, no_go):
    from voicerag.rag.ablation_metrics import score_variant, summarize_variant
    declared = variants(plan)
    # Serialize protocol before examining results or deriving a winner.
    (out / "ablation_config.json").write_text(json.dumps({"plan": plan, "source_identity": source["dataset_identity"],
        "source_split": source["split"], "variants": declared, "source_rank_depth": 10,
        "metrics": "Recall@k/MRR@k/Hit@k/NDCG@k use effective prefix k, not mislabeled fixed MRR@10",
        "no_variant_retrieval_latency": True}, ensure_ascii=False, indent=2), encoding="utf-8")
    baseline = [r for r in rows if r["baseline"] == "B0"]
    audio = [r for r in rows if r["baseline"] == "B1"]
    before = json.dumps(rows, sort_keys=True, ensure_ascii=False)
    summaries, observations = [], []
    started = perf_counter()
    for v in declared:
        summaries.extend({**v, **r} for r in summarize_variant(baseline, audio, k=v["k"], min_score=v["min_score"]))
        for row in rows:
            selected = ([p for p in row["ranking"] if v["min_score"] is None or p["score"] >= v["min_score"]][:v["k"]]
                        if row["status"] == "ok" else [])
            observations.append({**v, "baseline": row["baseline"], "question_id": row["question_id"], "audio_id": row["audio_id"],
                "condition": row["condition"], "status": row["status"], "answerable": row["answerable"], "category": row["category"],
                "expected_action": row["expected_action"], "gold_chunk_ids": row["gold_chunk_ids"],
                "ranking": deepcopy(selected), "source_query_sha256": row.get("query_sha256"),
                "source_rank_depth": len(row["ranking"]), "new_retrieval_performed": False,
                **score_variant(row, k=v["k"], min_score=v["min_score"])})
    assert json.dumps(rows, sort_keys=True, ensure_ascii=False) == before, "Source cache was mutated"
    elapsed = (perf_counter() - started) * 1000
    fields = list(dict.fromkeys(k for r in summaries for k in r))
    write_csv(out / "ablation.csv", summaries, fields)
    (out / "ablation_predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in observations), encoding="utf-8")
    (out / "go_no_go.json").write_text(json.dumps(no_go, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {"schema_version": 1, "status": "fixture_ablation_completed" if source["scope"] == "fixture" else "validation_ablation_completed",
              "m7_complete": False, "scope": source["scope"], "split": source["split"], "dataset_identity": source["dataset_identity"],
              "variants": declared, "variants_n": len(declared), "source_observations": len(rows),
              "derived_observations": len(observations), "summary_rows": len(summaries),
              "source_immutable": True, "all_source_cases_retained": len(observations) == len(rows) * len(declared),
              "selection": {"decision": "retain_baseline", "k": 5, "min_score": None,
                  "reason": "Fixture/cache coverage tradeoffs do not select production settings; official validation and context/resource review required"},
              "latency": {"cache_processing_ms": elapsed, "new_query_calls": 0,
                          "source_warm_latency_reference": source.get("warm_latency"),
                          "note": "No per-k/threshold inference latency measured; processing time is not retrieval runtime"},
              "training_executed": False, "fine_tuning_decision": no_go["decision"],
              "not_run": {"chunking": "Requires reviewed equivalent evidence/span mapping; old gold IDs/counts cannot be reused",
                          "BM25_hybrid": "Optional; no additional retriever introduced", "B3_B4": "Optional NO-GO prerequisites"},
              "output_sha256": {name: file_hash(out / name) for name in ("ablation_config.json", "ablation.csv", "ablation_predictions.jsonl", "go_no_go.json")}}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
