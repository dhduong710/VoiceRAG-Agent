"""M6 support stays corpus-only, provenance-bound and separate from test labels."""
from copy import deepcopy
import csv
import json

import pytest

from voicerag.rag.repair_support import (
    export_support, file_sha256, term_candidates, validation_error_candidates,
)


def rows():
    return [{"chunk_id": f"c{i}", "doc_id": f"d{i % 2}", "page_start": i + 1,
             "text": "CNN dropout. Dropout regularization prevents overfitting.",
             "source_hash": "a" * 64, "quality_flags": ["layout_unverified"]} for i in range(7)]


def manifest():
    return {"index_id": "fixture-index", "corpus_id": "fixture-corpus", "corpus_hash": "b" * 64,
            "corpus_scope": "pilot", "corpus_status": "synthetic_fixture_only", "embedding": {"model_id": "fixture"}}


def validation_run(tmp_path):
    root = tmp_path / "validation"
    root.mkdir()
    predictions = [
        {"baseline": "B0", "question_id": "q0", "audio_id": None, "status": "retrieval_error", "ranking": []},
        {"baseline": "B1", "question_id": "good", "audio_id": "a0", "status": "ok", "answerable": True,
         "recall_at_5": 1.0, "ranking": [{"chunk_id": "c0"}]},
        {"baseline": "B1", "question_id": "miss", "audio_id": "a1", "status": "ok", "answerable": True,
         "recall_at_5": 0.5, "ranking": [{"chunk_id": "c1"}], "transcript": "scripted fixture query",
         "question_text": "synthetic clean query", "gold_chunk_ids": ["private-label-not-exported"]},
        {"baseline": "B1", "question_id": "failed", "audio_id": "a2", "status": "asr_no_speech", "ranking": [],
         "answerable": True, "transcript": "", "recorded_asr_status": "NO_SPEECH"},
        {"baseline": "B1", "question_id": "outside", "audio_id": "a3", "status": "ok", "answerable": False,
         "ranking": [{"chunk_id": "c2"}], "transcript": "outside fixture query", "category": "unanswerable"},
        {"baseline": "B1", "question_id": "empty", "audio_id": "a4", "status": "ok", "answerable": False, "ranking": []},
    ]
    (root / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in predictions), encoding="utf-8")
    with (root / "error_cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["baseline", "question_id", "audio_id", "review_status"])
        writer.writeheader()
        writer.writerow({"baseline": "B1", "question_id": "miss", "audio_id": "a1", "review_status": "pending"})
    report = {"scope": "fixture", "split": "validation", "status": "fixture_completed", "coverage_complete": True,
              "dataset_identity": {"index_id": manifest()["index_id"], "scope": "fixture"},
              "lock": {"corpus_hash": manifest()["corpus_hash"]},
              "output_sha256": {name: file_sha256(root / name) for name in ("predictions.jsonl", "error_cases.csv")}}
    (root / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return root, report


def test_terms_are_deterministic_with_exact_provenance_and_no_qa_input():
    corpus = rows()
    expected = term_candidates(corpus)
    corpus[0]["question_text"] = "forbidden-gold-answer"
    corpus[0]["answer_reference"] = "forbidden-gold-answer"
    assert term_candidates(list(reversed(corpus))) == expected
    dropout = next(t for t in expected if t["term"] == "dropout")
    assert dropout["forms"] == ["Dropout", "dropout"]
    assert dropout["count"] == 14 and dropout["doc_frequency"] == 2 and dropout["chunk_frequency"] == 7
    assert len(dropout["sources"]) == 5 and dropout["sources"][0]["page"] == 1
    assert dropout["sources"][0]["quality_flags"] == ["layout_unverified"]
    assert all(t["status"] == "requires_tv4_review" for t in expected)
    assert "forbidden" not in json.dumps(expected)
    assert term_candidates(corpus, max_terms=1, min_count=14) == [dropout]


@pytest.mark.parametrize("kwargs", [{"max_terms": 0}, {"min_count": False}])
def test_term_options_reject_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        term_candidates(rows(), **kwargs)


def test_validation_sidecar_exports_only_b1_error_candidates(tmp_path):
    run, _ = validation_run(tmp_path)
    cases, stats = validation_error_candidates(run, manifest())
    assert {r["question_id"] for r in cases} == {"miss", "failed", "outside"}
    assert stats["scope"] == "fixture" and stats["observed_b1"] == 5
    assert all(r["scope"] == "fixture" and r["split"] == "validation" for r in cases)
    assert "gold_chunk_ids" not in json.dumps(cases) and "private-label" not in json.dumps(cases)
    assert all(r["usage"].startswith("analysis_only") for r in cases)


@pytest.mark.parametrize("defect", ["test", "index", "scope", "coverage"])
def test_rejects_test_wrong_index_scope_and_unaccounted_run(tmp_path, defect):
    run, report = validation_run(tmp_path)
    if defect == "test": report["split"] = "test"
    elif defect == "index": report["dataset_identity"]["index_id"] = "different-index"
    elif defect == "scope": report["scope"] = "official"
    else: report["coverage_complete"] = False
    (run / "report.json").write_text(json.dumps(report), encoding="utf-8")
    if defect == "test":
        # The split check must reject before touching prediction/test-label bytes.
        (run / "predictions.jsonl").unlink()
    with pytest.raises(ValueError):
        validation_error_candidates(run, manifest())


@pytest.mark.parametrize("name", ["predictions.jsonl", "error_cases.csv"])
def test_tampered_validation_file_is_rejected_before_publish(tmp_path, name):
    run, _ = validation_run(tmp_path)
    with (run / name).open("a", encoding="utf-8") as stream:
        stream.write("tampered")
    out = tmp_path / "bank"
    with pytest.raises(ValueError, match="checksum"):
        export_support(rows(), manifest(), out, validation_run=run)
    assert not out.exists()


def test_bank_preserves_candidate_scope_and_bound_term_hash_without_overwrite(tmp_path):
    out = tmp_path / "bank"
    current = deepcopy(manifest())
    current.update(corpus_scope="official", corpus_status="candidate_not_frozen")
    bank = export_support(rows(), current, out)
    assert bank["scope"] == "official" and bank["corpus_status"] == "candidate_not_frozen"
    assert bank["term_file_sha256"] == file_sha256(out / "term_candidates.jsonl")
    assert bank["index_id"] == current["index_id"] and bank["corpus_hash"] == current["corpus_hash"]
    assert bank["glossary_approved"] is False and bank["m6_complete"] is False
    with pytest.raises(FileExistsError):
        export_support(rows(), current, out)


def test_fixture_errors_cannot_be_attached_to_lecture_bank(tmp_path):
    run, _ = validation_run(tmp_path)
    lecture = {**manifest(), "corpus_scope": "official", "corpus_status": "candidate_not_frozen"}
    with pytest.raises(ValueError, match="scope"):
        export_support(rows(), lecture, tmp_path / "lecture-bank", validation_run=run)
