"""Closed-form cached-prefix M7 metrics; no model or training operations."""
from copy import deepcopy
from math import log2

import pytest

from voicerag.rag.ablation_metrics import METRICS, score_variant, summarize_variant


def observation(qid, *, baseline="B0", audio=None, condition=None, ids=("gold",), scores=None,
                gold=("gold",), answerable=True, status="ok"):
    scores = scores if scores is not None else [1 - i / 20 for i in range(len(ids))]
    return {"baseline": baseline, "question_id": qid, "audio_id": audio, "condition": condition,
            "answerable": answerable, "gold_chunk_ids": list(gold), "status": status,
            "ranking": [{"chunk_id": cid, "doc_id": "synthetic", "page": 1, "score": score}
                        for cid, score in zip(ids, scores)]}


def recorded(qid, audio, condition="clean", **kwargs):
    return observation(qid, baseline="B1", audio=audio, condition=condition, **kwargs)


def summary(rows, baseline="B1", aggregation="question", condition="ALL", scope="all"):
    return next(row for row in rows if (row["baseline"], row["aggregation"], row["condition"], row["condition_scope"])
                == (baseline, aggregation, condition, scope))


@pytest.mark.parametrize("rank", [6, 10])
def test_rank_six_and_ten_require_the_corresponding_k(rank):
    row = observation("q", ids=[f"miss{i}" for i in range(rank - 1)] + ["gold"])
    assert all(value == 0 for value in score_variant(row, k=5).values())
    at_rank = score_variant(row, k=rank)
    assert at_rank["recall_at_k"] == 1 and at_rank["mrr_at_k"] == 1 / rank
    assert set(at_rank) == set(METRICS) and "mrr_at_10" not in at_rank


def test_multigold_at_one_and_three_uses_gold_denominator_and_k_specific_ideal():
    row = observation("q", ids=("a", "miss", "b"), gold=("a", "b", "c", "d"))
    one = score_variant(row, k=1)
    assert one["recall_at_k"] == 0.25 and one["hit_at_k"] == one["ndcg_at_k"] == 1
    three = score_variant(row, k=3)
    assert three["recall_at_k"] == 0.5 and three["mrr_at_k"] == 1
    assert three["ndcg_at_k"] == pytest.approx((1 + 0.5) / (1 + 1 / log2(3) + 0.5))


def test_threshold_is_inclusive_and_preserves_rank_order_among_ties_at_fixed_k():
    row = observation("q", ids=("miss", "gold", "other"), scores=(0.9, 0.5, 0.5))
    assert score_variant(row, k=3, min_score=0.5)["mrr_at_k"] == 0.5
    assert score_variant(row, k=1, min_score=0.5)["mrr_at_k"] == 0
    assert score_variant(row, k=3, min_score=0.50001)["recall_at_k"] == 0


def test_threshold_empty_success_is_distinct_from_error_and_unanswerable_is_null():
    clean = [observation("a", scores=(0.2,)), observation("u", answerable=False, gold=(), scores=(0.2,))]
    noisy = [recorded("a", "a1", status="retrieval_error"),
             recorded("u", "u1", answerable=False, gold=(), scores=(0.2,))]
    rows = summarize_variant(clean, noisy, k=5, min_score=0.5)
    value = summary(rows)
    assert value["recall_at_k"] == 0 and value["error_rate"] == value["empty_rate"] == 0.5
    assert value["unanswerable_nonempty_rate"] == 0 and value["nonempty_rate"] == 0
    assert value["empty_rate"] + value["error_rate"] + value["nonempty_rate"] == 1
    assert all(value is None for value in score_variant(noisy[1], k=5).values())


def test_uneven_audio_support_uses_cached_b0_without_changing_question_weight():
    clean = [observation("a"), observation("b", ids=("miss",))]
    noisy = [recorded("a", "a1", ids=("miss",)), recorded("a", "a2", ids=("miss",)), recorded("b", "b1")]
    rows = summarize_variant(clean, noisy, k=3)
    assert summary(rows, "B0")["recall_at_k"] == summary(rows)["recall_at_k"] == 0.5
    assert summary(rows, "B0", "audio")["recall_at_k"] == pytest.approx(2 / 3)
    assert summary(rows, "B1", "audio")["recall_at_k"] == pytest.approx(1 / 3)
    assert summary(rows, "B0")["n"] == summary(rows)["n"] == 2


def test_missing_audio_and_missing_asr_are_retained_without_fake_audio_support():
    clean = [observation("a"), observation("b")]
    noisy = [recorded("a", "a1", status="missing_asr", ids=()),
             recorded("b", None, None, status="missing_audio", ids=())]
    rows = summarize_variant(clean, noisy, k=10)
    value = summary(rows)
    assert value["n"] == 2 and value["error_rate"] == 1 and value["recall_at_k"] == 0
    assert summary(rows, aggregation="audio")["n"] == 1


def test_negative_delta_and_literal_all_have_exact_condition_support():
    clean = [observation("a", ids=("miss",)), observation("b")]
    noisy = [recorded("a", "a1", "ALL"), recorded("b", "b1", "noise20")]
    rows = summarize_variant(clean, noisy, k=1)
    value = summary(rows, "delta_B0_minus_B1", condition="ALL", scope="literal")
    assert value["n"] == 1 and value["recall_at_k"] == -1
    assert value["k"] == 1 and value["min_score"] is None
    assert summary(rows)["n"] == 2


@pytest.mark.parametrize("k", [0, 11, -1, True, 1.0, "5", None])
def test_invalid_k_is_rejected(k):
    with pytest.raises(ValueError, match="k must"):
        score_variant(observation("q"), k=k)


@pytest.mark.parametrize("cutoff", [True, False, float("nan"), float("inf"), -1.01, 1.01, 10 ** 400, "0.5"])
def test_invalid_threshold_is_rejected(cutoff):
    with pytest.raises(ValueError, match="min_score"):
        score_variant(observation("q"), k=5, min_score=cutoff)


@pytest.mark.parametrize("defect", ["nan", "infinite", "bool_score", "duplicate"])
def test_bad_cached_scores_and_duplicate_ids_are_rejected(defect):
    row = observation("q")
    if defect == "duplicate": row["ranking"].append(deepcopy(row["ranking"][0]))
    else: row["ranking"][0]["score"] = {"nan": float("nan"), "infinite": float("inf"), "bool_score": True}[defect]
    with pytest.raises(ValueError): score_variant(row, k=5)


def test_zero_threshold_is_distinct_from_no_threshold_and_inputs_are_not_mutated():
    clean = [observation("a", scores=(-0.2,))]
    noisy = [recorded("a", "a1", scores=(-0.2,))]
    saved = deepcopy((clean, noisy))
    assert summary(summarize_variant(clean, noisy, k=5))["nonempty_rate"] == 1
    assert summary(summarize_variant(clean, noisy, k=5, min_score=0))["empty_rate"] == 1
    assert (clean, noisy) == saved


def test_pair_validation_still_rejects_missing_or_duplicate_cached_questions():
    with pytest.raises(ValueError, match="cached B0"):
        summarize_variant([observation("a"), observation("a")], [recorded("a", "a1")], k=5)
    with pytest.raises(ValueError, match="retain every"):
        summarize_variant([observation("a")], [], k=5)


def test_order_independence_and_zero_audio_support():
    clean = [observation("a"), observation("b")]
    noisy = [recorded("a", "a1"), recorded("b", None, None, status="missing_audio", ids=())]
    assert summarize_variant(clean, noisy, k=5) == summarize_variant(list(reversed(clean)), list(reversed(noisy)), k=5)
    rows = summarize_variant([clean[1]], [noisy[1]], k=5)
    assert summary(rows, aggregation="audio")["n"] == 0
    assert summary(rows, aggregation="audio")["recall_at_k"] is None
