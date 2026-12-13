"""M5 data-integrity, exact joins and failure-retention tests; no model I/O."""
from copy import deepcopy
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from voicerag.common.schemas import Passage
from voicerag.rag.eval_data import INPUTS, DatasetBlocked, evaluation_identity, load_dataset, require_validation_report
from voicerag.rag.eval_run import execute, error_cases, latency_summary
from voicerag.rag.index import file_hash


def fixture(tmp_path):
    questions = [{"question_id": f"q{i}", "question_text": query, "answer_reference": "Synthetic reference" if i < 3 else "",
                  "answerable": i < 3, "gold_chunk_ids": [f"c{i-1:02}"] if i < 3 else [], "split": "validation",
                  "category": "factual" if i < 3 else "ambiguous", "expected_action": "answer" if i < 3 else "clarify",
                  "source_version": "pilot_test"} for i, query in ((1, "normal"), (2, "explode"), (3, "outside"))]
    audio = [{"audio_id": aid, "question_id": qid, "condition": condition, "source_audio_id": source, "split": "validation"}
             for aid, qid, condition, source in (("a1", "q1", "clean", ""), ("a2", "q1", "noisy-light", "a1"),
                                                 ("a3", "q2", "clean", ""), ("a4", "q3", "clean", ""))]
    selection = {"model_id": "synthetic", "checkpoint_version": "fixture-revision", "decoding_parameters": {"beam_size": 5}}
    asr = [{**a, **deepcopy(selection), "status": "ok", "elapsed_ms": 1,
            "transcript": "" if a["audio_id"] == "a2" else next(q["question_text"] for q in questions if q["question_id"] == a["question_id"])} for a in audio]
    chunks = [{"chunk_id": f"c{i:02}", "doc_id": "doc", "page_start": i + 1, "text": f"Synthetic {i}"} for i in range(12)]
    manifest = {"corpus_id": "pilot_test", "corpus_hash": "a" * 64, "index_id": "b" * 64,
                "corpus_scope": "pilot", "corpus_status": "candidate_not_frozen"}
    lock = {"schema_version": 1, "scope": "fixture", "status": "synthetic_fixture_only", "asr_selection": selection,
            "rag_config_sha256": "c" * 64, "retrieval_policy": {"search_k": 10, "min_score": None, "threshold_validation_id": None},
            "corpus_id": manifest["corpus_id"], "corpus_hash": manifest["corpus_hash"], "index_id": manifest["index_id"]}
    return SimpleNamespace(root=tmp_path, questions=questions, audio=audio, asr=asr, chunks=chunks, manifest=manifest, lock=lock)


def publish(f):
    split = [{"question_id": q["question_id"], "split": q["split"]} for q in f.questions]
    for label, rows in (("questions", f.questions), ("audio", f.audio), ("asr", f.asr), ("splits", split)):
        path = f.root / INPUTS[label]; path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".csv":
            fields = list(dict.fromkeys(k for row in rows for k in row)) or ["audio_id", "question_id", "condition"]
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
        else: path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    f.lock["input_sha256"] = {name: file_hash(f.root / relative) for name, relative in INPUTS.items()}
    path = f.root / "retrieval/evaluation_lock.json"; path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(f.lock), encoding="utf-8")


def load(f, **kwargs):
    return load_dataset(f.root, index_manifest=f.manifest, index_rows=f.chunks, split="validation",
                        model_id=f.lock["asr_selection"]["model_id"], scope="fixture",
                        retrieval_policy={"search_k": 10, "min_score": None, "threshold_validation_id": None}, rag_config_sha256="c" * 64, **kwargs)


@pytest.mark.parametrize("defect,pattern", [
    ("duplicate_qa", "Duplicate question_id"), ("gold_unknown", "Unknown/duplicate gold"),
    ("gold_duplicate", "Unknown/duplicate gold"), ("gold_flag", "Unknown/duplicate gold"),
    ("audio_unknown_q", "Audio question/split"), ("audio_split", "Audio question/split"),
    ("source_other_q", "augmentation source"), ("cycle", "Cyclic"),
    ("duplicate_asr", "Duplicate audio_id"), ("decoder", "Mixed ASR"), ("revision", "Mixed ASR"),
    ("asr_question", "join metadata"), ("asr_status", "Explicit ASR"),
    ("nonfinite", "Nonfinite JSON"), ("group_split", "group crosses"),
    ("bool_decoder", "Mixed ASR"),
    ("split_group_alias", "group crosses"),
])
def test_rejects_integrity_and_leakage_defects(tmp_path, defect, pattern):
    f = fixture(tmp_path)
    if defect == "duplicate_qa": f.questions.append(deepcopy(f.questions[0]))
    elif defect == "gold_unknown": f.questions[0]["gold_chunk_ids"] = ["unknown"]
    elif defect == "gold_duplicate": f.questions[0]["gold_chunk_ids"] *= 2
    elif defect == "gold_flag": f.questions[0]["answerable"] = 1
    elif defect == "audio_unknown_q": f.audio[0]["question_id"] = "unknown"
    elif defect == "audio_split": f.audio[0]["split"] = "test"
    elif defect == "source_other_q": f.audio[1]["source_audio_id"] = "a3"
    elif defect == "cycle": f.audio[0]["source_audio_id"] = "a2"
    elif defect == "duplicate_asr": f.asr.append(deepcopy(f.asr[0]))
    elif defect == "decoder": f.asr[0]["decoding_parameters"]["beam_size"] = 1
    elif defect == "bool_decoder":
        f.lock["asr_selection"]["decoding_parameters"]["beam_size"] = 1
        for r in f.asr: r["decoding_parameters"]["beam_size"] = 1
        f.asr[0]["decoding_parameters"]["beam_size"] = True
    elif defect == "revision": f.asr[0]["checkpoint_version"] = "other"
    elif defect == "asr_question": f.asr[0]["question_id"] = "q2"
    elif defect == "asr_status": f.asr[0].pop("status")
    elif defect == "nonfinite": f.asr[0]["elapsed_ms"] = float("nan")
    elif defect == "group_split":
        f.questions[0]["group_id"] = f.questions[1]["group_id"] = "same-family"
        f.questions[1]["split"] = "test"
    elif defect == "split_group_alias":
        f.questions[0]["split_group"] = f.questions[1]["split_group"] = "same-owner-family"
        f.questions[1]["split"] = "test"
    publish(f)
    with pytest.raises(ValueError, match=pattern): load(f)


def test_lock_hash_wrong_model_and_official_promotion_are_rejected(tmp_path):
    f = fixture(tmp_path); publish(f)
    with (tmp_path / INPUTS["questions"]).open("a") as stream: stream.write("\n")
    with pytest.raises(ValueError, match="lock differs"): load(f)
    publish(f)
    f.lock["asr_selection"]["model_id"] = "wrong-model"; publish(f)
    with pytest.raises(ValueError, match="no records"): load(f)
    f.lock["asr_selection"]["model_id"] = "synthetic"
    f.lock.update(scope="official", status="locked"); publish(f)
    with pytest.raises(DatasetBlocked, match="reviewed frozen"):
        load_dataset(f.root, index_manifest=f.manifest, index_rows=f.chunks, split="validation", model_id="synthetic", scope="official",
                     retrieval_policy=f.lock["retrieval_policy"], rag_config_sha256="c" * 64)


def test_missing_asr_and_audio_remain_explicit_without_fake_audio_ids(tmp_path):
    f = fixture(tmp_path)
    f.asr = [r for r in f.asr if r["audio_id"] not in {"a2", "a3"}]
    f.audio = [r for r in f.audio if r["audio_id"] != "a3"]
    publish(f); data = load(f)
    assert data.coverage["audio_without_selected_asr"] == ["a2"]
    assert data.coverage["questions_without_audio"] == ["q2"]
    missing = next(p for p in data.pairs if p["question"]["question_id"] == "q2")
    assert missing["audio"] is None and missing["asr"] is None


def test_self_root_and_exact_split_aliases(tmp_path):
    f = fixture(tmp_path); f.audio[0]["source_audio_id"] = "a1"; f.asr[0]["source_audio_id"] = "a1"
    publish(f); assert load(f).coverage["selected_audio"] == 4
    with pytest.raises(ValueError, match="no questions"):
        load_dataset(f.root, index_manifest=f.manifest, index_rows=f.chunks, split="val", model_id="synthetic", scope="fixture",
                     retrieval_policy=f.lock["retrieval_policy"], rag_config_sha256="c" * 64)


def test_execute_once_per_question_keeps_errors_and_never_reuses_blank_timings(tmp_path):
    f = fixture(tmp_path); publish(f); data = load(f)
    calls = []
    def retrieve(query, k):
        calls.append((query, k))
        if query == "explode": raise RuntimeError("synthetic error")
        return [Passage(r["chunk_id"], r["doc_id"], r["page_start"], r["text"], 1 - i / 100) for i, r in enumerate(f.chunks[:10])]
    rows = execute(data, retrieve, index_rows=f.chunks,
                   diagnostics=lambda: {"last_timings": {"encode_ms": 7, "search_ms": 2, "total_ms": 9}})
    assert len(rows) == 7 and len([r for r in rows if r["baseline"] == "B0"]) == 3
    assert len(calls) == 6 and all(k == 10 for _, k in calls)
    blank = next(r for r in rows if r["audio_id"] == "a2")
    assert blank["status"] == "asr_empty" and blank["encode_ms"] is None and not blank["retrieval_attempted"]
    failures = [r for r in rows if r["status"] == "retrieval_error"]
    assert len(failures) == 2 and all(r["recall_at_5"] == 0 and r["encode_ms"] is None for r in failures)
    assert latency_summary(rows)["B0"]["actual_calls"] == 3
    assert latency_summary(rows)["B1"]["actual_calls"] == 3
    unanswerable = [r for r in rows if not r["answerable"]]
    assert all(r["mrr_at_10"] is None for r in unanswerable)
    assert len(error_cases(rows)) >= 3


def test_model_readiness_failure_retains_every_locked_observation_without_retries(tmp_path):
    f = fixture(tmp_path); publish(f); data = load(f)
    def forbidden(*args): pytest.fail("Unavailable model must not be retried for each locked query")
    rows = execute(data, forbidden, index_rows=f.chunks,
                   backend_unavailable={"error_type": "VoiceRAGError", "error_code": "MODEL_UNAVAILABLE"})
    assert len(rows) == 7 and all(not r["retrieval_attempted"] for r in rows)
    assert all(r["status"] == "retrieval_error" for r in rows if r["baseline"] == "B0")
    assert all(r["recall_at_5"] == 0 for r in rows if r["answerable"])
    assert next(r for r in rows if r["audio_id"] == "a2")["status"] == "asr_empty"


@pytest.mark.parametrize("defect", ["duplicate", "unknown", "nan", "metadata"])
def test_bad_ranker_results_are_errors_not_silent_misses(tmp_path, defect):
    f = fixture(tmp_path); publish(f); data = load(f)
    def retrieve(query, k):
        p = Passage("c00", "doc", 1, "Synthetic 0", 1.0)
        if defect == "duplicate": return [p, p]
        if defect == "unknown": p.chunk_id = "unknown"
        if defect == "nan": p.score = float("nan")
        if defect == "metadata": p.page = 999
        return [p]
    rows = execute(data, retrieve, index_rows=f.chunks)
    assert all(r["status"] == "retrieval_error" for r in rows if r["retrieval_attempted"])
    assert len(rows) == 7


@pytest.mark.parametrize("changed", ["index_id", "retrieval_policy", "rag_config_sha256"])
def test_test_split_needs_matching_completed_validation_report(tmp_path, changed):
    f = fixture(tmp_path); publish(f); data = load(f); data.split = "test"
    with pytest.raises(DatasetBlocked): require_validation_report(None, data)
    path = tmp_path / "validation.json"
    report = {"status": "fixture_completed", "split": "validation", "coverage_complete": True,
              "dataset_identity": deepcopy(evaluation_identity(data))}
    path.write_text(json.dumps(report)); require_validation_report(path, data)
    report["dataset_identity"][changed] = {"search_k": 10, "min_score": .5} if changed == "retrieval_policy" else "other"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="does not match"): require_validation_report(path, data)
