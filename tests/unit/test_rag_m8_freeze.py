"""Synthetic pretest lock checks; never approve a real release."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from voicerag.rag.eval_data import DatasetBlocked, INPUTS
from voicerag.rag.handover import check_test_freeze
from voicerag.rag.index import file_hash

ROOT = Path(__file__).resolve().parents[2]


def fixture(tmp_path):
    for relative in INPUTS.values():
        path = tmp_path / relative; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("GOLD OR TRANSCRIPT MUST NEVER BE PARSED BY FREEZE CHECK")
    (tmp_path / INPUTS["splits"]).write_text("question_id,split\nq1,test\nq2,test\nq3,validation\n")
    (tmp_path / INPUTS["audio"]).write_text("audio_id,question_id,condition,split\na1,q1,clean,test\na3,q3,clean,validation\n")
    cases = tmp_path / "cases.jsonl"
    rows = [{"baseline": b, "question_id": qid, "audio_id": aid if b != "B0" else None, "condition": condition if b != "B0" else None}
            for b in ("B0", "B1", "B2") for qid, aid, condition in (("q1", "a1", "clean"), ("q2", None, None))]
    cases.write_text("".join(json.dumps(r) + "\n" for r in rows))
    index = {"index_id": "unit-index", "corpus_hash": "unit-corpus", "embedding": {"revision": "unit-only"}}
    identity = {"scope": "official", "input_sha256": {k: file_hash(tmp_path / p) for k, p in INPUTS.items()},
                "index_id": "unit-index", "rag_config_sha256": "unit-config",
                "asr_selection": {"model_id": "unit", "checkpoint_version": "unit-only", "decoding_parameters": {"language": "vi"}},
                "retrieval_policy": {"search_k": 10, "min_score": None}}
    release = {**identity, "status": "locked", "corpus_hash": "unit-corpus",
               "review": {"corpus": "frozen", "gold": "approved", "splits": "locked", "record": "synthetic unit only"}}
    method = {"method_id": "unit-only"}
    val = tmp_path / "validation.json"; repair = tmp_path / "repair-validation.json"
    val.write_text(json.dumps({"scope": "official", "split": "validation", "dataset_identity": identity, "status": "completed",
                               "coverage_complete": True, "official_metrics_available": True, "lock": release}))
    repair.write_text(json.dumps({"scope": "official", "split": "validation", "dataset_identity": identity,
                                  "status": "recorded_replay_completed", "all_pairs_accounted": True,
                                  "execution": "replay_recorded_owner_outputs", "method_identity": method}))
    lock = {"schema_version": 1, "scope": "official", "status": "approved_for_test", "split": "test", "baselines": ["B0", "B1", "B2"],
            **{k: v for k, v in identity.items() if k != "scope"}, "code_commit": "unit-commit", **index, "method_identity": method,
            "cases_sha256": file_hash(cases), "validation_report_sha256": file_hash(val), "repair_validation_report_sha256": file_hash(repair),
            "review": {"validation_selection": "accepted", "reviewer": "unit-only", "record": "fabricated unit", "live_b2_handoff_record": "fabricated unit"}}
    path = tmp_path / "freeze.json"; path.write_text(json.dumps(lock))
    args = {"data_root": tmp_path, "cases": cases, "validation_report": val, "repair_validation_report": repair,
            "index_manifest": index, "config_hash": "unit-config", "code_state": {"git_dirty": False, "git_commit": "unit-commit"}}
    return path, lock, args


def test_preflight_hashes_but_never_parses_qa_gold_or_transcripts(tmp_path):
    path, _, args = fixture(tmp_path)
    report = check_test_freeze(path, **args)
    assert report["status"] == "pretest_freeze_verified" and report["cases"] == 6 and report["questions"] == 2
    assert report["gold_or_transcript_parsed"] is False and report["test_executed"] is False and report["m8_complete"] is False


@pytest.mark.parametrize("defect", ["draft", "review", "b2_handoff", "dirty", "unknown_dirty", "commit", "config", "index", "model", "dataset", "cases_hash", "cases_coverage", "cases_duplicate", "cases_text", "validation_test", "validation_fixture", "b2_method", "b2_execution"])
def test_freeze_rejects_unreviewed_changed_or_leaking_protocol(tmp_path, defect):
    path, lock, args = fixture(tmp_path)
    if defect == "draft": lock["status"] = "DRAFT_NOT_APPROVED"
    elif defect == "review": lock["review"]["validation_selection"] = "pending"
    elif defect == "b2_handoff": lock["review"]["live_b2_handoff_record"] = ""
    elif defect == "dirty": args["code_state"]["git_dirty"] = True
    elif defect == "unknown_dirty": args["code_state"]["git_dirty"] = None
    elif defect == "commit": args["code_state"]["git_commit"] = "changed"
    elif defect == "config": args["config_hash"] = "changed"
    elif defect == "index": args["index_manifest"]["index_id"] = "changed"
    elif defect == "model": lock["embedding"] = {"revision": "changed"}
    elif defect == "dataset": (tmp_path / INPUTS["questions"]).write_text("changed gold")
    elif defect == "cases_hash": args["cases"].write_text("changed")
    elif defect in {"cases_coverage", "cases_duplicate", "cases_text"}:
        rows = [json.loads(line) for line in args["cases"].read_text().splitlines()]
        if defect == "cases_coverage": rows.pop()
        elif defect == "cases_duplicate": rows.append(deepcopy(rows[0]))
        else: rows[0]["question_text"] = "forbidden in ID-only case list"
        args["cases"].write_text("".join(json.dumps(r) + "\n" for r in rows)); lock["cases_sha256"] = file_hash(args["cases"])
    elif defect in {"validation_test", "validation_fixture", "b2_method", "b2_execution"}:
        name = "validation_report" if defect.startswith("validation") else "repair_validation_report"
        report = json.loads(args[name].read_text())
        if defect == "validation_test": report["split"] = "test"
        elif defect == "validation_fixture": report["scope"] = "fixture"
        elif defect == "b2_method": report["method_identity"] = {"method_id": "changed"}
        else: report["execution"] = "replay_scripted_fixture"
        args[name].write_text(json.dumps(report)); lock[name + "_sha256"] = file_hash(args[name])
    path.write_text(json.dumps(lock))
    with pytest.raises(ValueError): check_test_freeze(path, **args)


def test_missing_and_draft_cli_block_before_runtime_or_dataset_access(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("freeze_cli", ROOT / "scripts/check_rag_test_freeze.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    def forbidden(*_, **__): pytest.fail("Runtime must not load for missing or draft pretest freeze")
    monkeypatch.setattr(module, "RAGService", forbidden)
    for name, path in (("missing", tmp_path / "absent.json"), ("draft", ROOT / "evaluation/retrieval/test_freeze.example.json")):
        out = tmp_path / name
        monkeypatch.setattr(sys, "argv", ["freeze.py", "--freeze", str(path), "--validation-report", "missing-val", "--repair-validation-report", "missing-b2", "--out", str(out)])
        assert module.main() == 2
        assert json.loads((out / "report.json").read_text())["status"] == "M8_BLOCKED"
