"""Closed-form retrieval metric and paired-weighting regressions, no inference."""
from math import log2

import pytest

from voicerag.rag.eval_metrics import METRICS, score_row, summarize


def observation(qid, *, baseline="B0", audio=None, condition=None, ids=("gold",),
                gold=("gold",), answerable=True, status="ok"):
    return {"baseline": baseline, "question_id": qid, "audio_id": audio,
            "condition": condition, "answerable": answerable, "category": "synthetic",
            "expected_action": "answer" if answerable else "abstain", "status": status,
            "gold_chunk_ids": list(gold),
            "ranking": [{"chunk_id": cid, "doc_id": "synthetic", "page": 1, "score": 0.5}
                        for cid in ids]}


def b1(qid, audio, condition="clean", **kwargs):
    return observation(qid, baseline="B1", audio=audio, condition=condition, **kwargs)


def summary(rows, baseline, aggregation="question", condition="ALL", scope="all"):
    return next(r for r in rows if (r["baseline"], r["aggregation"], r["condition"], r["condition_scope"])
                == (baseline, aggregation, condition, scope))


@pytest.mark.parametrize("rank", [6, 10])
def test_gold_beyond_five_still_counts_for_mrr_ten(rank):
    result = score_row(observation("q", ids=[f"miss{i}" for i in range(rank - 1)] + ["gold"]))
    assert result == {"recall_at_5": 0.0, "mrr_at_10": 1 / rank, "hit_at_5": 0.0, "ndcg_at_5": 0.0}


def test_multiple_gold_recall_differs_from_hit_and_ndcg_has_full_ideal():
    result = score_row(observation("q", ids=("miss", "a", "other", "b"), gold=("a", "b", "c")))
    assert result["recall_at_5"] == pytest.approx(2 / 3)
    assert result["hit_at_5"] == 1 and result["mrr_at_10"] == 0.5
    assert result["ndcg_at_5"] == pytest.approx((1 / log2(3) + 1 / log2(5)) / (1 + 1 / log2(3) + 0.5))


def test_gold_after_ten_is_a_miss_and_failed_row_keeps_zero_despite_stale_hit():
    assert all(value == 0 for value in score_row(observation("q", ids=[f"miss{i}" for i in range(10)] + ["gold"])).values())
    assert all(value == 0 for value in score_row(observation("q", status="retrieval_error")).values())


def test_question_macro_avoids_audio_count_weighting_and_keeps_paired_support():
    clean = [observation("a"), observation("b", ids=("miss",))]
    recorded = [b1("a", "a1", ids=("miss",)), b1("a", "a2", ids=("miss",)), b1("b", "b1")]
    rows = summarize(clean, recorded)
    assert summary(rows, "B0")["recall_at_5"] == 0.5
    assert summary(rows, "B1")["recall_at_5"] == 0.5
    assert summary(rows, "B0", "audio")["recall_at_5"] == pytest.approx(2 / 3)
    assert summary(rows, "B1", "audio")["recall_at_5"] == pytest.approx(1 / 3)
    assert summary(rows, "B0")["n"] == summary(rows, "B1")["n"] == 2
    assert summary(rows, "B0", "audio")["n"] == summary(rows, "B1", "audio")["n"] == 3
    assert clean[0]["audio_id"] is None  # Cached observations are not mutated or duplicated.


def test_condition_delta_uses_only_its_own_question_support_and_can_be_negative():
    clean = [observation("a", ids=("miss",)), observation("b")]
    recorded = [b1("a", "a-noisy", "noise10"), b1("b", "b-clean", "clean")]
    rows = summarize(clean, recorded)
    noisy = summary(rows, "delta_B0_minus_B1", condition="noise10", scope="literal")
    assert noisy["n"] == 1 and noisy["recall_at_5"] == -1
    assert summary(rows, "B0", condition="noise10", scope="literal")["recall_at_5"] == 0


def test_missing_audio_and_errors_remain_in_question_all_but_not_audio_placeholders():
    clean = [observation("a"), observation("b")]
    recorded = [b1("a", "a1"), b1("a", "a2", status="missing_asr", ids=()),
                b1("b", None, None, status="missing_audio", ids=())]
    rows = summarize(clean, recorded)
    result = summary(rows, "B1")
    assert result["n"] == 2 and result["answerable_n"] == 2
    assert result["recall_at_5"] == 0.25  # mean(mean(1,0),0)
    assert result["error_rate"] == 0.75
    assert result["empty_rate"] == 0  # Failed attempts are not successful empty retrieval.
    assert result["nonempty_rate"] + result["empty_rate"] + result["error_rate"] == 1
    assert summary(rows, "B1", "audio")["n"] == 2
    assert summary(rows, "B1", "audio")["recall_at_5"] == 0.5


def test_unanswerable_metrics_are_null_and_nonempty_is_only_retrieval_indicator():
    clean = [observation("u", answerable=False, gold=())]
    recorded = [b1("u", "u1", answerable=False, gold=()),
                b1("u", "u2", answerable=False, gold=(), ids=(), status="asr_no_speech")]
    rows = summarize(clean, recorded)
    result = summary(rows, "B1")
    assert all(result[key] is None for key in METRICS)
    assert result["answerable_n"] == 0 and result["unanswerable_n"] == 1
    assert result["unanswerable_nonempty_rate"] == 0.5
    assert result["status_asr_no_speech_rate"] == 0.5
    assert all(score_row(recorded[1])[key] is None for key in METRICS)


def test_empty_retrieval_and_technical_error_are_distinct():
    clean = [observation("a")]
    recorded = [b1("a", "a1", ids=()), b1("a", "a2", status="retrieval_error")]
    result = summary(summarize(clean, recorded), "B1")
    assert result["recall_at_5"] == 0 and result["empty_rate"] == 0.5 and result["error_rate"] == 0.5
    assert result["nonempty_rate"] == 0  # Stale ranking on a failed row never counts.


def test_literal_all_does_not_collide_with_all_conditions():
    rows = summarize([observation("a")], [b1("a", "a1", "ALL")])
    assert summary(rows, "B1")["n"] == 1
    assert summary(rows, "B1", condition="ALL", scope="literal")["n"] == 1


def test_missing_only_audio_summary_reports_zero_support_not_fake_metrics():
    rows = summarize([observation("a")], [b1("a", None, None, ids=(), status="missing_audio")])
    result = summary(rows, "B1", "audio")
    assert result["n"] == 0 and result["recall_at_5"] is None and result["error_rate"] is None


def test_bad_pairing_and_duplicate_cached_questions_are_rejected():
    with pytest.raises(ValueError, match="cached B0"):
        summarize([observation("a"), observation("a")], [b1("a", "a1")])
    with pytest.raises(ValueError, match="cached B0"):
        summarize([observation("a")], [b1("unknown", "a1")])
    with pytest.raises(ValueError, match="retain every"):
        summarize([observation("a")], [])
    with pytest.raises(ValueError, match="unique audio"):
        summarize([observation("a")], [b1("a", "a1"), b1("a", "a1")])


def test_duplicate_ranking_or_inconsistent_gold_are_not_scored_as_success():
    with pytest.raises(ValueError, match="duplicate ranked"):
        score_row(observation("a", ids=("gold", "gold")))
    with pytest.raises(ValueError, match="consistent answerable"):
        score_row(observation("a", gold=()))


def test_input_order_does_not_change_summary_values():
    clean = [observation("a"), observation("b", ids=("miss",))]
    recorded = [b1("a", "a1"), b1("b", "b1", "noise20", ids=())]
    assert summarize(clean, recorded) == summarize(list(reversed(clean)), list(reversed(recorded)))
