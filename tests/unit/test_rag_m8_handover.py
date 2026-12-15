"""M8 export integrity and honest release boundaries, all authored unit data."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from voicerag.common.schemas import Passage
from voicerag.rag.eval_data import DatasetBlocked
from voicerag.rag.eval_run import run_evaluation
from voicerag.rag.handover import export_handover
from voicerag.rag.index import file_hash
from voicerag.rag.repair_eval import replay, write_replay

ROOT = Path(__file__).resolve().parents[2]


def sample(tmp_path):
    mapping = [{"chunk_id": "c", "doc_id": "unit", "page_start": 7, "source_hash": "a" * 64, "text": "authored evidence"}]
    questions = [{"question_id": qid, "question_text": qid, "category": "synthetic", "expected_action": "answer" if answerable else "abstain",
                  "answerable": answerable, "gold_chunk_ids": ["c"] if answerable else []} for qid, answerable in (("q1", True), ("q2", False))]
    pairs = [{"question": questions[qi], "audio": {"audio_id": aid, "condition": "synthetic"},
              "asr": {"status": status, "transcript": "authored raw", "elapsed_ms": None}}
             for qi, aid, status in ((0, "a1", "ok"), (0, "a2", "NO_SPEECH"), (1, "a3", "ok"))]
    lock = {"scope": "fixture", "index_id": "unit-index", "rag_config_sha256": "unit-config", "input_sha256": {"unit": "a" * 64},
            "retrieval_policy": {"search_k": 10, "min_score": None}, "asr_selection": {"model_id": "authored"}}
    data = SimpleNamespace(questions=questions, pairs=pairs, lock=lock, scope="fixture", split="validation",
                           coverage={"b0_expected": 2, "b1_expected": 3}, input_sha256=lock["input_sha256"])
    def retrieve(query, k):
        return [Passage("c", "unit", 7, "authored evidence", .9)]
    runtime = SimpleNamespace(retrieve=retrieve, diagnostics=lambda: {}, _load=lambda: SimpleNamespace(index=SimpleNamespace(rows=mapping)))
    base = tmp_path / "base"; base.mkdir()
    report = run_evaluation(None, data, runtime, base, cold_phase={}, index_phase={})
    rows = [json.loads(line) for line in (base / "predictions.jsonl").read_text().splitlines()]
    b1 = [r for r in rows if r["baseline"] == "B1"]
    records = {("q1", "a1"): {"status": "ok", "decision": "keep", "reason": "unit", "repaired_query": "authored raw"},
               ("q2", "a3"): {"status": "ok", "decision": "clarify", "reason": "unit", "repaired_query": ""}}
    b2, audit = replay(b1, records, retrieve, index_rows=mapping)
    repair = tmp_path / "repair"; repair.mkdir()
    method = {k: "unit" for k in ("method_id", "tv4_revision", "tv6_revision", "method_config_sha256", "term_bank_sha256", "adapter_file_sha256")}
    write_replay(repair, report, rows, b2, audit, {**method, "scope": "fixture", "execution": "replay_scripted_fixture"})
    return SimpleNamespace(mapping=mapping, base=base, repair=repair, report=report,
                           index={"index_id": "unit-index", "corpus_hash": "unit-corpus"})


def export(f, out, repair=True, scope="fixture"):
    out.mkdir()
    return export_handover(out, base_run=f.base, repair_run=f.repair if repair else None, scope=scope,
                           index_manifest=f.index, index_rows=f.mapping, config_hash="unit-config")


def change(run, edit):
    report = json.loads((run / "report.json").read_text())
    rows = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
    edit(report, rows)
    (run / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report["output_sha256"]["predictions.jsonl"] = file_hash(run / "predictions.jsonl")
    (run / "report.json").write_text(json.dumps(report))


def test_export_keeps_errors_and_clarify_with_location_only_audit(tmp_path):
    f = sample(tmp_path)
    before = {p: file_hash(p) for directory in (f.base, f.repair) for p in directory.iterdir()}
    out = tmp_path / "out"; report = export(f, out)
    assert report["status"] == "fixture_handover_verified" and report["m8_complete"] is False
    assert report["release_status"] == "NOT_RELEASED" and report["new_inference_calls"] == 0
    assert report["observation_counts"] == {"B0": 2, "B1": 3, "B2": 3}
    assert report["case_list_role"] == "postrun_export_not_pretest_freeze"
    assert all(file_hash(p) == digest for p, digest in before.items())
    import csv
    with (out / "retrieval_eval.csv").open(newline="") as stream: rows = list(csv.DictReader(stream))
    assert len(rows) == 8 and sum(r["status"] == "asr_no_speech" for r in rows) == 2
    assert sum(r["status"] == "clarify" for r in rows) == 1
    assert "pending_TV4" in (out / "citation_audit.csv").read_text()
    assert report["pending_release_gates"] and all(file_hash(out / k) == v for k, v in report["output_sha256"].items())


def test_b0_b1_only_export_does_not_invent_b2(tmp_path):
    f = sample(tmp_path); report = export(f, tmp_path / "out", repair=False)
    assert report["observation_counts"]["B2"] == 0 and report["semantic_audit"] is None


@pytest.mark.parametrize("defect", ["page", "doc", "unknown", "nonfinite", "metric", "stale", "gold", "duplicate", "order"])
def test_corrupt_predictions_cannot_be_exported_even_with_updated_checksum(tmp_path, defect):
    f = sample(tmp_path)
    def edit(report, rows):
        if defect == "page": rows[0]["ranking"][0]["page"] = 99
        elif defect == "doc": rows[0]["ranking"][0]["doc_id"] = "other"
        elif defect == "unknown": rows[0]["ranking"][0]["chunk_id"] = "other"
        elif defect == "nonfinite": rows[0]["ranking"][0]["score"] = float("nan")
        elif defect == "metric": rows[0]["mrr_at_10"] = .5
        elif defect == "stale": rows[3]["ranking"] = deepcopy(rows[0]["ranking"])
        elif defect == "gold":
            for r in rows:
                if r["answerable"]: r["gold_chunk_ids"] = ["other"]
        elif defect == "duplicate": rows[0]["ranking"].append(deepcopy(rows[0]["ranking"][0]))
        elif defect == "order":
            f.mapping.append({**f.mapping[0], "chunk_id": "b"})
            rows[0]["ranking"].append({"chunk_id": "b", "doc_id": "unit", "page": 7, "score": .9})
    change(f.base, edit)
    out = tmp_path / "out"
    with pytest.raises(ValueError): export(f, out, repair=False)
    assert not (out / "retrieval_eval.csv").exists()


@pytest.mark.parametrize("defect", ["split", "index", "scope", "execution", "base_rows", "missing_pair"])
def test_b2_must_match_exact_base_support_and_execution(tmp_path, defect):
    f = sample(tmp_path)
    def edit(report, rows):
        if defect == "split": report["split"] = "test"
        elif defect == "index": report["dataset_identity"]["index_id"] = "other"
        elif defect == "scope": report["scope"] = "official"
        elif defect == "execution": report["execution"] = "live_repair"
        elif defect == "base_rows": rows[0]["query_sha256"] = "other"
        elif defect == "missing_pair": rows.pop()
    change(f.repair, edit)
    out = tmp_path / "out"
    with pytest.raises(ValueError): export(f, out)
    assert not (out / "retrieval_eval.csv").exists()


def test_fixture_scope_cannot_be_promoted_and_source_csv_tamper_fails(tmp_path):
    f = sample(tmp_path)
    with pytest.raises(ValueError): export(f, tmp_path / "official", scope="official")
    with (f.base / "error_cases.csv").open("a") as stream: stream.write("tampered\n")
    with pytest.raises(ValueError, match="checksum"): export(f, tmp_path / "out")


def test_cli_inventory_blocks_without_scores_and_existing_out_is_preserved(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("handover_cli", ROOT / "scripts/prepare_rag_handover.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    index = SimpleNamespace(manifest={"index_id": "unit-index"})
    monkeypatch.setattr(module, "RAGService", lambda _: SimpleNamespace(readiness=lambda **_: {"model_checked": False}, _load=lambda: SimpleNamespace(index=index)))
    monkeypatch.setattr(module, "load_settings", lambda _: None)
    monkeypatch.setattr(module, "environment", lambda _: {"scope": "authored unit"})
    monkeypatch.setattr(module.subprocess, "check_output", lambda *_, **__: "unit-packages")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["handover.py", "--out", str(out)])
    assert module.main() == 2
    assert json.loads((out / "handover_report.json").read_text())["status"] == "M8_BLOCKED"
    assert not (out / "metrics.csv").exists() and (out / "run_manifest.json").exists()
    before = file_hash(out / "handover_report.json")
    with pytest.raises(SystemExit) as exc: module.main()
    assert exc.value.code == 2 and file_hash(out / "handover_report.json") == before
