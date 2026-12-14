"""M7 metrics derived from cached top10 rankings, without retrieval or tuning.

Exports: METRICS, RATES, score_variant and summarize_variant.
score_variant returns recall_at_k, mrr_at_k, hit_at_k and ndcg_at_k. A finite
inclusive score cutoff is applied before taking the first k cached results.
Non-ok answerable rows contribute zero; unanswerable metrics are None.

summarize_variant returns CSV dictionaries containing aggregation
(question/audio), condition, condition_scope (all/literal), baseline
(B0/B1/delta_B0_minus_B1), k, min_score, n, answerable_n, unanswerable_n,
the four metrics and the five RATES below. Empty/nonempty rates refer only to
successful retrieval after the variant filter, while errors remain separate.
Unanswerable nonempty is a retrieval indicator, not semantic false evidence.

Question views first average within question/condition, then equally across
questions. Audio views reuse the cached B0 on exactly the B1 audio support;
null missing-audio placeholders enter question ALL only. Delta counts retain
support counts. No input rows are mutated and no execution latency is inferred.
The caller must separately verify complete, compatible unfiltered cache and
validation-only provenance before treating these as defensible ablations.
"""
from collections import defaultdict
from math import isfinite, log2
from statistics import mean

from voicerag.rag.eval_metrics import score_row, summarize as validate_support


METRICS = ("recall_at_k", "mrr_at_k", "hit_at_k", "ndcg_at_k")
RATES = ("ok_rate", "error_rate", "nonempty_rate", "empty_rate", "unanswerable_nonempty_rate")
VALUES = METRICS + RATES


def _options(k, min_score):
    if type(k) is not int or not 1 <= k <= 10:
        raise ValueError("k must be an integer from 1 to 10, not bool")
    if min_score is not None and (type(min_score) not in (int, float)
                                  or not -1 <= min_score <= 1 or not isfinite(min_score)):
        raise ValueError("min_score must be finite in [-1,1] or None, not bool")


def _ranking(row, k, min_score):
    ranking = row.get("ranking")
    if not isinstance(ranking, list):
        raise ValueError("Every observation requires a ranking list")
    if row["status"] != "ok":
        return []
    if len(ranking) > 10:
        raise ValueError("A variant requires a cached top10 ranking, not additional candidates")
    ids = set()
    for passage in ranking:
        cid = passage.get("chunk_id") if isinstance(passage, dict) else None
        score = passage.get("score") if isinstance(passage, dict) else None
        if (not isinstance(cid, str) or not cid.strip() or cid in ids
                or type(score) not in (int, float) or not isfinite(score)):
            raise ValueError("Invalid/duplicate cached chunk ID or nonfinite score")
        ids.add(cid)
    return [p for p in ranking if min_score is None or p["score"] >= min_score][:k]


def _values(row, k, min_score):
    # Reuse M5 validation and its error/unanswerable policy, not its @5/@10
    # metric values: every metric below is explicitly calculated at this k.
    score_row(row)
    ranking = _ranking(row, k, min_score)
    if not row["answerable"]:
        metrics = dict.fromkeys(METRICS)
    elif row["status"] != "ok":
        metrics = dict.fromkeys(METRICS, 0.0)
    else:
        gold = set(row["gold_chunk_ids"])
        hits = [rank for rank, p in enumerate(ranking, 1) if p["chunk_id"] in gold]
        ideal = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))
        metrics = {"recall_at_k": len(hits) / len(gold),
                   "mrr_at_k": 1 / hits[0] if hits else 0.0,
                   "hit_at_k": float(bool(hits)),
                   "ndcg_at_k": sum(1 / log2(rank + 1) for rank in hits) / ideal}
    ok = row["status"] == "ok"
    return {**metrics, "ok_rate": float(ok), "error_rate": float(not ok),
            "nonempty_rate": float(ok and bool(ranking)), "empty_rate": float(ok and not ranking),
            "unanswerable_nonempty_rate": float(ok and bool(ranking)) if not row["answerable"] else None}


def score_variant(row, *, k, min_score=None):
    """Score the filtered cached prefix at k, with no @10 label for shorter lists."""
    _options(k, min_score)
    values = _values(row, k, min_score)
    return {key: values[key] for key in METRICS}


def _average(values):
    present = [value for value in values if value is not None]
    return mean(present) if present else None


def _summary(units):
    return {"n": len(units), "answerable_n": sum(u[0] for u in units),
            "unanswerable_n": sum(not u[0] for u in units),
            **{key: _average(u[1][key] for u in units) for key in VALUES}}


def summarize_variant(b0, b1, *, k, min_score=None):
    """Apply one variant on exact M5 paired support; never duplicate B0 inference."""
    _options(k, min_score)
    b0, b1 = list(b0), list(b1)
    validate_support(b0, b1)
    if not b0:
        return []
    clean = {row["question_id"]: row for row in b0}
    clean_values = {qid: _values(row, k, min_score) for qid, row in clean.items()}
    recorded = [(row, _values(row, k, min_score)) for row in b1]
    conditions = sorted({row["condition"] for row in b1 if row["condition"] is not None})
    result = []
    for aggregation in ("question", "audio"):
        for condition, scope in [("ALL", "all"), *((c, "literal") for c in conditions)]:
            selected = [(row, values) for row, values in recorded
                        if (scope == "all" or row["condition"] == condition)
                        and (aggregation != "audio" or row["audio_id"] is not None)]
            if aggregation == "audio":
                units0 = [(row["answerable"], clean_values[row["question_id"]]) for row, _ in selected]
                units1 = [(row["answerable"], values) for row, values in selected]
            else:
                grouped = defaultdict(list)
                for row, values in selected:
                    grouped[row["question_id"]].append(values)
                units0, units1 = [], []
                for qid in sorted(grouped):
                    answerable = clean[qid]["answerable"]
                    units0.append((answerable, clean_values[qid]))
                    units1.append((answerable, {key: _average(v[key] for v in grouped[qid]) for key in VALUES}))
            first, second = _summary(units0), _summary(units1)
            delta = {key: first[key] for key in ("n", "answerable_n", "unanswerable_n")}
            delta.update({key: first[key] - second[key] if first[key] is not None and second[key] is not None else None
                          for key in VALUES})
            common = {"aggregation": aggregation, "condition": condition, "condition_scope": scope,
                      "k": k, "min_score": min_score}
            result.extend({**common, "baseline": baseline, **values}
                          for baseline, values in (("B0", first), ("B1", second), ("delta_B0_minus_B1", delta)))
    return result
