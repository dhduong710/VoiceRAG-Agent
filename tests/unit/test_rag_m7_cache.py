"""M7 controlled-cache/validation gates, not a training or accuracy test."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from voicerag.rag.ablation import fine_tune_decision, load_cache, run_ablation, variants
from voicerag.rag.eval_data import DatasetBlocked
from voicerag.rag.index import file_hash

ROOT = Path(__file__).resolve().parents[2]


def cached(tmp_path):
    index = [{"chunk_id": f"c{i:02}", "doc_id": "synthetic", "page_start": i + 1} for i in range(12)]
    ranking = [{"chunk_id": r["chunk_id"], "doc_id": r["doc_id"], "page": r["page_start"], "score": 1.0 - i * .05} for i, r in enumerate(index[:10])]
    def row(baseline, q, aid=None, status="ok"):
        return {"baseline": baseline, "question_id": q, "audio_id": aid, "condition": "clean" if aid else None,
                "answerable": q == "q1", "gold_chunk_ids": ["c06"] if q == "q1" else [], "category": "synthetic",
                "expected_action": "answer" if q == "q1" else "abstain", "status": status,
                "ranking": deepcopy(ranking) if status == "ok" else [], "query_sha256": None}
    rows = [row("B0", "q1"), row("B0", "q2"), row("B1", "q1", "a1"),
            row("B1", "q1", "a2", "asr_no_speech"), row("B1", "q2", "a3")]
    report = {"scope": "fixture", "split": "validation", "status": "fixture_completed", "coverage_complete": True,
              "search_k": 10, "actual_b0": 2, "actual_b1": 3,
              "dataset_identity": {"scope": "fixture", "index_id": "index", "rag_config_sha256": "config-hash",
                                   "retrieval_policy": {"search_k": 10, "min_score": None}}}
    f = SimpleNamespace(root=tmp_path, index=index, rows=rows, report=report,
                        manifest={"index_id": "index", "count": 12, "corpus_scope": "pilot"})
    publish(f)
    return f


def publish(f):
    path = f.root / "predictions.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in f.rows), encoding="utf-8")
    f.report["output_sha256"] = {"predictions.jsonl": file_hash(path)}
    (f.root / "report.json").write_text(json.dumps(f.report), encoding="utf-8")


def load(f):
    return load_cache(f.root, scope="fixture", index_manifest=f.manifest, index_rows=f.index, rag_config_hash="config-hash")


@pytest.mark.parametrize("defect", ["cutoff", "missing_cutoff", "search_depth", "short", "duplicate", "unknown_gold", "metadata", "nonfinite", "order", "index", "config", "stale_error"])
def test_cache_integrity_and_unfiltered_depth_required(tmp_path, defect):
    f = cached(tmp_path)
    if defect == "cutoff": f.report["dataset_identity"]["retrieval_policy"]["min_score"] = .5
    elif defect == "missing_cutoff": f.report["dataset_identity"]["retrieval_policy"].pop("min_score")
    elif defect == "search_depth": f.report["search_k"] = 5
    elif defect == "short": f.rows[0]["ranking"].pop()
    elif defect == "duplicate": f.rows[0]["ranking"][1] = deepcopy(f.rows[0]["ranking"][0])
    elif defect == "unknown_gold":
        for row in f.rows:
            if row["answerable"]: row["gold_chunk_ids"] = ["not-in-index"]
    elif defect == "metadata": f.rows[0]["ranking"][0]["page"] = 999
    elif defect == "nonfinite": f.rows[0]["ranking"][0]["score"] = float("nan")
    elif defect == "order": f.rows[0]["ranking"].reverse()
    elif defect == "index": f.report["dataset_identity"]["index_id"] = "other"
    elif defect == "config": f.report["dataset_identity"]["rag_config_sha256"] = "other"
    elif defect == "stale_error": f.rows[3]["ranking"] = deepcopy(f.rows[0]["ranking"])
    publish(f)
    with pytest.raises(ValueError): load(f)


def test_test_run_is_blocked_before_predictions_are_read(tmp_path):
    f = cached(tmp_path); f.report["split"] = "test"; publish(f)
    (f.root / "predictions.jsonl").unlink()
    with pytest.raises(DatasetBlocked, match="validation only"): load(f)


def test_source_checksum_mismatch_and_scope_promotion_fail(tmp_path):
    f = cached(tmp_path)
    with (f.root / "predictions.jsonl").open("a") as stream: stream.write("\n")
    with pytest.raises(ValueError, match="checksum"): load(f)
    publish(f)
    with pytest.raises(ValueError):
        load_cache(f.root, scope="official", index_manifest=f.manifest, index_rows=f.index, rag_config_hash="config-hash")


def test_official_flags_alone_cannot_promote_candidate_cache(tmp_path):
    f = cached(tmp_path)
    f.report.update(scope="official", official_metrics_available=True, status="completed")
    f.report["dataset_identity"]["scope"] = "official"
    f.manifest.update(corpus_scope="official", corpus_hash="candidate-hash")
    publish(f)
    with pytest.raises(DatasetBlocked, match="release lock"):
        load_cache(f.root, scope="official", index_manifest=f.manifest, index_rows=f.index, rag_config_hash="config-hash")


def test_official_cache_binds_reviewed_lock_and_complete_identity(tmp_path):
    f = cached(tmp_path)
    f.report.update(scope="official", official_metrics_available=True, status="completed")
    identity = f.report["dataset_identity"]
    identity.update(scope="official", input_sha256={key: "a" * 64 for key in ("questions", "splits", "audio", "asr")},
                    asr_selection={"model_id": "unit-model", "checkpoint_version": "unit-revision", "decoding_parameters": {"language": "vi"}})
    f.manifest.update(corpus_scope="official", corpus_id="unit-corpus", corpus_hash="unit-hash")
    lock = {"schema_version": 1, "scope": "official", "status": "locked", "corpus_id": "unit-corpus",
            "corpus_hash": "unit-hash", "review": {"corpus": "frozen", "gold": "approved", "splits": "locked", "record": "unit-only"},
            **{key: deepcopy(identity[key]) for key in ("index_id", "rag_config_sha256", "input_sha256", "asr_selection", "retrieval_policy")}}
    f.report["lock"] = lock; publish(f)
    report, rows = load_cache(f.root, scope="official", index_manifest=f.manifest, index_rows=f.index, rag_config_hash="config-hash")
    assert len(rows) == 5 and report["scope"] == "official"  # Entirely fabricated gate unit, never a release.
    identity["input_sha256"].pop("audio"); lock["input_sha256"].pop("audio"); publish(f)
    with pytest.raises(DatasetBlocked, match="release lock"):
        load_cache(f.root, scope="official", index_manifest=f.manifest, index_rows=f.index, rag_config_hash="config-hash")


def test_one_factor_variants_and_bad_plans():
    plan = json.loads((ROOT / "evaluation/retrieval/ablation_plan.json").read_text())
    declared = variants(plan)
    assert len(declared) == 8
    for variant in declared[1:]:
        assert (variant["k"] != 5) + (variant["min_score"] is not None) == 1
    for invalid in ({**plan, "k_values": [True, 5]}, {**plan, "threshold_values": [None, 10 ** 1000]},
                    {**plan, "k_values": [5], "threshold_values": [None]}, {**plan, "threshold_values": [None, .8, .8]}):
        with pytest.raises(ValueError): variants(invalid)


def test_ablation_does_not_mutate_cache_or_select_fixture_defaults(tmp_path):
    f = cached(tmp_path); source, rows = load(f)
    before = deepcopy(rows)
    plan = json.loads((ROOT / "evaluation/retrieval/ablation_plan.json").read_text())
    training = tmp_path / "training.py"; training.write_text('"""pending"""')
    decision = fine_tune_decision(source, data_root=tmp_path / "absent", training_source=training)
    out = tmp_path / "out"; out.mkdir()
    report = run_ablation(out, source, rows, plan, no_go=decision)
    assert rows == before and report["source_immutable"] and report["all_source_cases_retained"]
    assert report["derived_observations"] == 8 * len(rows)
    assert report["m7_complete"] is False and report["selection"]["decision"] == "retain_baseline"
    assert report["latency"]["new_query_calls"] == 0 and report["training_executed"] is False
    assert report["fine_tuning_decision"] == "NO_GO"


def test_file_presence_alone_never_authorizes_training(tmp_path):
    for relative in ("retrieval/evaluation_lock.json", "retrieval/train_pairs.jsonl", "audits/train_negative_review.json", "retrieval/training_budget.json"):
        path = tmp_path / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_text("{}")
    training = tmp_path / "training.py"; training.write_text('"""pending"""')
    result = fine_tune_decision({"scope": "official", "status": "completed", "stability_review": {"status": "reviewed_stable"}}, data_root=tmp_path, training_source=training)
    assert result["decision"] == "REVIEW_REQUIRED_NOT_AUTO_GO" and result["training_executed"] is False
    assert result["data_root"] == str(tmp_path.resolve())
    assert all(item["sha256"] and Path(item["path"]).is_file() for item in result["candidate_evidence"].values())


def cli():
    spec = importlib.util.spec_from_file_location("ablation_cli", ROOT / "scripts/run_retrieval_ablation.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_cli_missing_inputs_and_test_block_without_model(tmp_path, monkeypatch):
    module = cli()
    def forbidden(*args, **kwargs): pytest.fail("Cannot load runtime before validation-only gate")
    monkeypatch.setattr(module, "RAGService", forbidden)
    monkeypatch.setattr(module, "environment", lambda _: {"scope": "unit"})
    for name, args in (("missing", []), ("test", ["--base-run", str(tmp_path / "test-source")])):
        if name == "test":
            source = tmp_path / "test-source"; source.mkdir(); (source / "report.json").write_text('{"split":"test"}')
        out = tmp_path / name
        monkeypatch.setattr(sys, "argv", ["ablation.py", "--out", str(out), *args])
        assert module.main() == 2
        report = json.loads((out / "report.json").read_text())
        assert report["status"] == "M7_BLOCKED" and report["m7_complete"] is False
        assert not (out / "ablation.csv").exists()
