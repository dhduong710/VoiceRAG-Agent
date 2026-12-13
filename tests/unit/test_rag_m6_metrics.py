"""Closed-form M6 paired metrics. No repair model, speech or retrieval inference."""
from copy import deepcopy

import pytest

from voicerag.rag.eval_metrics import METRICS
from voicerag.rag.repair_metrics import paired_changes, score_repair, summarize_paired


def observation(qid, aid, *, baseline="B1", condition="clean", status="ok", action=None,
                ids=("gold",), answerable=True, gold=("gold",)):
    return {"baseline": baseline, "question_id": qid, "audio_id": aid, "condition": condition,
            "status": status, "repair_action": action, "answerable": answerable,
            "gold_chunk_ids": list(gold), "retrieval_attempted": status in {"ok", "retrieval_error"},
            "ranking": [{"chunk_id": cid, "doc_id": "synthetic", "page": 1, "score": 0.5} for cid in ids]}


def repaired(row, **updates):
    value = deepcopy(row)
    value.update(baseline="B2", repair_action="keep")
    value.update(updates)
    if "status" in updates and "retrieval_attempted" not in updates:
        value["retrieval_attempted"] = updates["status"] in {"ok", "retrieval_error"}
    return value


def summary(rows, baseline="B2", aggregation="question", condition="ALL", scope="all"):
    return next(r for r in rows if (r["baseline"], r["aggregation"], r["condition"], r["condition_scope"])
                == (baseline, aggregation, condition, scope))


def test_clarify_remains_zero_in_denominator_but_is_not_an_error_or_empty_search():
    first = [observation("q", "a")]
    second = [repaired(first[0], status="clarify", repair_action="clarify", ranking=[])]
    value = summary(summarize_paired(first, second))
    assert value["n"] == value["answerable_n"] == 1
    assert all(value[key] == 0 for key in METRICS)
    assert value["clarify_rate"] == 1 and value["retrieval_coverage_rate"] == 0
    assert value["repair_error_rate"] == value["retrieval_error_rate"] == value["empty_success_rate"] == 0
    assert paired_changes(first, second)["recall_at_5"] == {"improved": 0, "regressed": 1, "tied": 0, "n": 1}


def test_uneven_audio_weighting_keeps_question_and_audio_views_distinct():
    first = [observation("a", "a1", ids=("miss",)), observation("a", "a2", ids=("miss",)), observation("b", "b1")]
    second = [repaired(first[0], ranking=observation("x", "x")["ranking"], repair_action="repair"),
              repaired(first[1], ranking=observation("x", "x")["ranking"], repair_action="repair"),
              repaired(first[2], ranking=[])]
    rows = summarize_paired(first, second)
    assert summary(rows, "B1")["recall_at_5"] == 0.5
    assert summary(rows)["recall_at_5"] == 0.5
    assert summary(rows, "B1", "audio")["recall_at_5"] == pytest.approx(1 / 3)
    assert summary(rows, "B2", "audio")["recall_at_5"] == pytest.approx(2 / 3)
    assert summary(rows)["changed_rate"] == 0.5
    assert summary(rows, "B2", "audio")["changed_rate"] == pytest.approx(2 / 3)
    assert summary(rows, "delta_B2_minus_B1", "audio")["recall_at_5"] == pytest.approx(1 / 3)
    assert paired_changes(first, second)["hit_at_5"] == {"improved": 2, "regressed": 1, "tied": 0, "n": 3}


def test_missing_repair_and_repair_errors_are_retained_separately_from_retrieval_errors():
    first = [observation("q", f"a{i}") for i in range(3)]
    second = [repaired(row, status=status, repair_action=None, ranking=[])
              for row, status in zip(first, ("missing_repair", "repair_error", "retrieval_error"))]
    value = summary(summarize_paired(first, second))
    assert value["n"] == 1 and value["recall_at_5"] == 0
    assert value["repair_error_rate"] == pytest.approx(2 / 3)
    assert value["retrieval_error_rate"] == value["retrieval_coverage_rate"] == pytest.approx(1 / 3)
    assert value["clarify_rate"] == value["input_unavailable_rate"] == 0


def test_missing_audio_placeholder_is_in_question_all_and_not_audio_support():
    first = [observation("missing", None, condition=None, status="missing_audio", ids=()), observation("present", "p")]
    second = [repaired(row, repair_action=None if row["audio_id"] is None else "keep") for row in first]
    rows = summarize_paired(first, second)
    assert summary(rows)["n"] == 2 and summary(rows)["recall_at_5"] == 0.5
    assert summary(rows)["input_unavailable_rate"] == 0.5
    assert summary(rows, "B2", "audio")["n"] == 1
    assert summary(rows, "B2", "audio")["recall_at_5"] == 1
    assert paired_changes(first, second)["mrr_at_10"]["n"] == 2


def test_unanswerable_null_and_input_errors_do_not_invent_semantic_rates():
    first = [observation("u", "u1", answerable=False, gold=()),
             observation("q", "a1", status="asr_no_speech", ids=())]
    second = [repaired(first[0], status="clarify", repair_action="clarify", ranking=[]), repaired(first[1], repair_action=None)]
    rows = summarize_paired(first, second)
    value = summary(rows)
    assert value["answerable_n"] == value["unanswerable_n"] == 1
    assert value["input_unavailable_rate"] == value["clarify_rate"] == 0.5
    assert all(score_repair(second[0])[key] is None for key in METRICS)
    assert paired_changes(first, second)["recall_at_5"] == {"improved": 0, "regressed": 0, "tied": 1, "n": 1}
    assert not any("semantic" in key or "wrong" in key for key in value)


def test_literal_all_and_condition_matched_deltas_do_not_mix_support():
    first = [observation("a", "a1", condition="ALL", ids=("miss",)), observation("b", "b1", condition="noisy")]
    second = [repaired(first[0], ranking=observation("x", "x")["ranking"], repair_action="repair"), repaired(first[1])]
    rows = summarize_paired(first, second)
    assert summary(rows)["n"] == 2
    value = summary(rows, "delta_B2_minus_B1", condition="ALL", scope="literal")
    assert value["n"] == 1 and value["recall_at_5"] == 1
    assert summary(rows, "delta_B2_minus_B1", condition="noisy", scope="literal")["recall_at_5"] == 0


@pytest.mark.parametrize("defect", ["missing", "extra", "duplicate", "condition", "gold", "answerable"])
def test_pairs_cannot_be_dropped_duplicated_or_relabelled(defect):
    first = [observation("q", "a")]
    second = [repaired(first[0])]
    if defect == "missing": second = []
    elif defect == "extra": second.append(repaired(observation("other", "other")))
    elif defect == "duplicate": second.append(deepcopy(second[0]))
    elif defect == "condition": second[0]["condition"] = "changed"
    elif defect == "gold": second[0]["gold_chunk_ids"] = ["other"]
    else: second[0].update(answerable=False, gold_chunk_ids=[])
    with pytest.raises(ValueError): summarize_paired(first, second)
    with pytest.raises(ValueError): paired_changes(first, second)


def test_clarify_cannot_claim_retrieval_was_attempted():
    first = [observation("q", "a")]
    second = [repaired(first[0], status="clarify", repair_action="clarify", ranking=[], retrieval_attempted=True)]
    with pytest.raises(ValueError, match="cannot attempt"):
        summarize_paired(first, second)


def test_retrieval_error_cannot_hide_an_attempt_and_duplicate_left_key_is_rejected():
    first = [observation("q", "a")]
    with pytest.raises(ValueError, match="must have been attempted"):
        summarize_paired(first, [repaired(first[0], status="retrieval_error", retrieval_attempted=False)])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_paired(first + deepcopy(first), [repaired(first[0])])


def test_explicit_backend_failure_before_query_is_retained_without_fake_attempts():
    first = [observation("q", "a", status="retrieval_error", ids=())]
    first[0].update(retrieval_attempted=False, backend_unavailable_before_query=True)
    second = [repaired(first[0], repair_action="repair")]
    rows = summarize_paired(first, second)
    for baseline in ("B1", "B2"):
        value = summary(rows, baseline)
        assert value["n"] == 1 and value["recall_at_5"] == 0
        assert value["retrieval_error_rate"] == 1 and value["retrieval_coverage_rate"] == 0
    assert paired_changes(first, second)["recall_at_5"]["tied"] == 1
    for invalid_flag in (False, 1, "true", None):
        invalid = deepcopy(second)
        invalid[0]["backend_unavailable_before_query"] = invalid_flag
        with pytest.raises(ValueError, match="must have been attempted"):
            summarize_paired(first, invalid)


def test_rank_ten_repair_gain_and_reordered_inputs_are_stable():
    first = [observation("a", "a1", ids=()), observation("b", "b1")]
    second = [repaired(first[0], ranking=observation("x", "x", ids=[f"miss{i}" for i in range(9)] + ["gold"])["ranking"], repair_action="repair"),
              repaired(first[1])]
    counts = paired_changes(first, second)
    assert counts["mrr_at_10"] == {"improved": 1, "regressed": 0, "tied": 1, "n": 2}
    assert counts["recall_at_5"] == {"improved": 0, "regressed": 0, "tied": 2, "n": 2}
    assert summarize_paired(first, second) == summarize_paired(list(reversed(first)), list(reversed(second)))


def test_failed_repair_ignores_stale_hit_and_unknown_status_is_rejected():
    row = repaired(observation("q", "a"), status="repair_error", repair_action=None)
    assert all(value == 0 for value in score_repair(row).values())
    with pytest.raises(ValueError, match="Unknown"):
        score_repair({**row, "status": "invented"})


def test_empty_pairs_and_missing_only_audio_have_explicit_zero_support():
    assert summarize_paired([], []) == []
    first = [observation("q", None, condition=None, status="missing_audio", ids=())]
    value = summary(summarize_paired(first, [repaired(first[0], repair_action=None)]), aggregation="audio")
    assert value["n"] == 0 and value["recall_at_5"] is None
