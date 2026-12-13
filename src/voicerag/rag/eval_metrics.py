"""Retrieval-only M5 metrics over an explicitly paired, locked observation set.

``score_row`` returns recall_at_5, mrr_at_10, hit_at_5 and ndcg_at_5.
Unanswerable rows have None metrics; non-ok answerable rows contribute zero.

``summarize`` returns CSV dictionaries with aggregation, condition,
condition_scope (all/literal), baseline, n, answerable_n, unanswerable_n,
the four metrics, ok_rate, error_rate, nonempty_rate, empty_rate,
unanswerable_nonempty_rate and status_<status>_rate for every known status.
Counts describe paired support units: audio observations or unique questions.
For question summaries, rates/metrics first average recordings within each
question and condition, then weight questions equally. Audio summaries reuse
cached B0 values on the exact B1 audio support; they do not represent new B0
executions. Missing-audio placeholders enter question ALL only.

Empty/nonempty mean successful retrieval only; together with error_rate they
partition the support. error_rate includes every non-ok status, including ASR
failures. Unanswerable nonempty is a retrieval indicator, not semantic false
evidence or an LLM abstention metric. Delta rows subtract B1 from B0; their
counts remain support counts. Timings must be summarized separately from the
unique original executions, never from these reused B0 support units.
"""
from collections import defaultdict
from math import log2
from statistics import mean


STATUSES = (
    "ok", "missing_asr", "missing_audio", "asr_no_speech", "asr_bad_audio",
    "asr_error", "asr_empty", "retrieval_error",
)
METRICS = ("recall_at_5", "mrr_at_10", "hit_at_5", "ndcg_at_5")
RATES = ("ok_rate", "error_rate", "nonempty_rate", "empty_rate",
         "unanswerable_nonempty_rate") + tuple(f"status_{s}_rate" for s in STATUSES)
VALUES = METRICS + RATES


def score_row(row):
    """Score one ranking; reject ambiguous gold and duplicate ranked IDs."""
    answerable, gold = row.get("answerable"), row.get("gold_chunk_ids")
    if (type(answerable) is not bool or not isinstance(gold, list)
            or any(not isinstance(g, str) or not g.strip() for g in gold)
            or len(gold) != len(set(gold)) or bool(gold) != answerable):
        raise ValueError("Expected unique gold IDs and a consistent answerable flag")
    if row.get("status") not in STATUSES:
        raise ValueError("Unknown observation status")
    if row["status"] != "ok":
        return dict.fromkeys(METRICS, 0.0 if answerable else None)
    ranking = row.get("ranking")
    if not isinstance(ranking, list):
        raise ValueError("Expected a ranked list")
    ids = [p.get("chunk_id") if isinstance(p, dict) else None for p in ranking]
    if (any(not isinstance(cid, str) or not cid.strip() for cid in ids)
            or len(ids) != len(set(ids))):
        raise ValueError("Invalid or duplicate ranked chunk IDs")
    if not answerable:
        return dict.fromkeys(METRICS)
    relevant = set(gold)
    hits = [rank for rank, cid in enumerate(ids[:10], 1) if cid in relevant]
    hits5 = [rank for rank in hits if rank <= 5]
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(5, len(gold)) + 1))
    return {
        "recall_at_5": len(hits5) / len(gold),
        "mrr_at_10": 1 / hits[0] if hits else 0.0,
        "hit_at_5": float(bool(hits5)),
        "ndcg_at_5": sum(1 / log2(rank + 1) for rank in hits5) / ideal,
    }


def _average(values):
    present = [v for v in values if v is not None]
    return mean(present) if present else None


def _features(row):
    values = score_row(row)
    ranking = row.get("ranking")
    if not isinstance(ranking, list):
        raise ValueError("Expected a ranked list, including failed observations")
    ok = row["status"] == "ok"
    values.update(ok_rate=float(ok), error_rate=float(not ok),
                  nonempty_rate=float(ok and bool(ranking)), empty_rate=float(ok and not ranking),
                  unanswerable_nonempty_rate=(float(ok and bool(ranking)) if not row["answerable"] else None))
    values.update({f"status_{s}_rate": float(row["status"] == s) for s in STATUSES})
    return values


def _support_summary(units):
    return {"n": len(units), "answerable_n": sum(u[0] for u in units),
            "unanswerable_n": sum(not u[0] for u in units),
            **{key: _average(u[1][key] for u in units) for key in VALUES}}


def summarize(b0, b1):
    """Return B0/B1/delta rows on identical support, ALL then literal conditions.

    B0 must contain exactly one row per question. B1 must retain every B0
    question, using a missing_audio/None placeholder when it has no recordings.
    Actual audio IDs must be unique and have a nonempty literal condition.
    """
    b0, b1 = list(b0), list(b1)
    clean = {}
    for row in b0:
        qid = row.get("question_id")
        if (row.get("baseline") != "B0" or row.get("audio_id") is not None
                or not isinstance(qid, str) or not qid.strip() or qid in clean):
            raise ValueError("Expected exactly one cached B0 row per question")
        clean[qid] = row
    audio_ids, seen_questions = set(), set()
    for row in b1:
        qid, aid, condition = row.get("question_id"), row.get("audio_id"), row.get("condition")
        if row.get("baseline") != "B1" or qid not in clean:
            raise ValueError("B1 observation is missing its cached B0 question")
        if (row.get("answerable") != clean[qid].get("answerable")
                or set(row.get("gold_chunk_ids", [])) != set(clean[qid].get("gold_chunk_ids", []))):
            raise ValueError("Paired observations disagree on gold or answerability")
        if aid is None:
            if row.get("status") != "missing_audio" or condition is not None:
                raise ValueError("Null audio is reserved for missing_audio placeholders")
        elif (not isinstance(aid, str) or not aid.strip() or aid in audio_ids
              or not isinstance(condition, str) or not condition.strip()):
            raise ValueError("Expected unique audio IDs and nonempty literal conditions")
        else:
            audio_ids.add(aid)
        seen_questions.add(qid)
    if seen_questions != set(clean):
        raise ValueError("B1 must retain every B0 question, including missing-audio placeholders")
    if not clean:
        return []
    b0_values = {qid: _features(row) for qid, row in clean.items()}
    b1_values = [(row, _features(row)) for row in b1]
    conditions = sorted({r["condition"] for r in b1 if r["condition"] is not None})
    result = []
    for aggregation in ("question", "audio"):
        for condition, scope in [("ALL", "all"), *((c, "literal") for c in conditions)]:
            selected = [(r, v) for r, v in b1_values
                        if (scope == "all" or r["condition"] == condition)
                        and (aggregation != "audio" or r["audio_id"] is not None)]
            if aggregation == "audio":
                units0 = [(r["answerable"], b0_values[r["question_id"]]) for r, _ in selected]
                units1 = [(r["answerable"], v) for r, v in selected]
            else:
                grouped = defaultdict(list)
                for row, values in selected:
                    grouped[row["question_id"]].append(values)
                units0, units1 = [], []
                for qid in sorted(grouped):
                    answerable = clean[qid]["answerable"]
                    units0.append((answerable, b0_values[qid]))
                    units1.append((answerable, {key: _average(v[key] for v in grouped[qid]) for key in VALUES}))
            first, second = _support_summary(units0), _support_summary(units1)
            delta = {key: first[key] for key in ("n", "answerable_n", "unanswerable_n")}
            delta.update({key: first[key] - second[key] if first[key] is not None and second[key] is not None else None
                          for key in VALUES})
            common = {"aggregation": aggregation, "condition": condition, "condition_scope": scope}
            result.extend({**common, "baseline": baseline, **values}
                          for baseline, values in (("B0", first), ("B1", second), ("delta_B0_minus_B1", delta)))
    return result
