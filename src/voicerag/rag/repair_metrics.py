"""Paired M6 retrieval metrics; policy clarification never becomes a search error.

score_repair returns the four M5 METRICS. Non-ok answerable observations score
zero, including clarify; unanswerable observations score None.

summarize_paired returns CSV rows with aggregation (question/audio), condition,
condition_scope (all/literal), baseline (B1/B2/delta_B2_minus_B1), n,
answerable_n, unanswerable_n, the four METRICS and the eight RATES below.
Question views first average within question/condition, then equally across
questions. Audio views exclude null missing-audio placeholders. Every view
uses identical paired support. Delta counts are support counts, not differences.

changed_rate means B2 repair_action == repair, not a judgment of correctness.
Input-unavailable, repair-error and retrieval-error rates remain distinct from
clarify. Successful empty/nonempty rates count actual successful retrieval;
retrieval_coverage_rate counts attempted retrieval, including retrieval errors.
An explicit backend_unavailable_before_query=True retrieval error is retained
without claiming an attempt when shared model readiness failed before queries.
No latency or semantic wrong-rate is inferred here.

paired_changes returns {metric: {improved, regressed, tied, n}} for answerable
observation pairs (including missing-audio placeholders), with tolerance 1e-12.
"""
from collections import defaultdict
from statistics import mean

from voicerag.rag.eval_metrics import METRICS, STATUSES, score_row


B2_STATUSES = STATUSES + ("clarify", "missing_repair", "repair_error")
INPUT_UNAVAILABLE = frozenset(("missing_audio", "missing_asr", "asr_no_speech",
                               "asr_bad_audio", "asr_error", "asr_empty"))
RATES = ("clarify_rate", "changed_rate", "input_unavailable_rate", "repair_error_rate",
         "retrieval_error_rate", "nonempty_success_rate", "empty_success_rate",
         "retrieval_coverage_rate")
VALUES = METRICS + RATES


def score_repair(row):
    """Score retrieval without dropping a clarification, repair error or input error."""
    if row.get("status") not in B2_STATUSES:
        raise ValueError("Unknown B2 observation status")
    if row["status"] == "ok":
        return score_row(row)
    # Reuse the validated zero/None metric rule only; preserve the source status
    # in every observation and rate, so clarify is never reported as an error.
    return score_row({**row, "status": "retrieval_error"})


def _paired(b1, b2):
    def indexed(rows, baseline, statuses):
        found = {}
        for row in rows:
            qid, aid, condition = row.get("question_id"), row.get("audio_id"), row.get("condition")
            if (row.get("baseline") != baseline or not isinstance(qid, str) or not qid.strip()
                    or row.get("status") not in statuses):
                raise ValueError("Invalid baseline, question ID or observation status")
            if aid is None:
                if condition is not None or row["status"] != "missing_audio":
                    raise ValueError("Null audio is reserved for missing_audio placeholders")
            elif (not isinstance(aid, str) or not aid.strip()
                  or not isinstance(condition, str) or not condition.strip()):
                raise ValueError("Actual audio needs a nonempty ID and literal condition")
            key = qid, aid
            if key in found:
                raise ValueError("Duplicate paired observation key")
            if row.get("repair_action") not in (None, "keep", "repair", "clarify"):
                raise ValueError("Unknown repair action")
            if not isinstance(row.get("ranking"), list):
                raise ValueError("Every observation needs a ranking list")
            if type(row.get("retrieval_attempted")) is not bool:
                raise ValueError("Every observation needs explicit retrieval_attempted bool")
            unavailable_before_query = (row["status"] == "retrieval_error"
                                        and row.get("backend_unavailable_before_query") is True)
            if (row["status"] in {"ok", "retrieval_error"} and not row["retrieval_attempted"]
                    and not unavailable_before_query):
                raise ValueError("Successful or failed retrieval must have been attempted")
            if row["status"] not in {"ok", "retrieval_error"} and row["retrieval_attempted"]:
                raise ValueError("Skipped input/repair/clarify observations cannot attempt retrieval")
            score_repair(row)
            found[key] = row
        return found

    left, right = indexed(b1, "B1", STATUSES), indexed(b2, "B2", B2_STATUSES)
    if set(left) != set(right):
        raise ValueError("B1 and B2 must contain exactly the same paired keys; no observations may be dropped")
    question_labels = {}
    pairs = []
    for key in sorted(left, key=lambda k: (k[0], k[1] is not None, k[1] or "")):
        first, second = left[key], right[key]
        if (first["condition"] != second["condition"] or first["answerable"] != second["answerable"]
                or set(first["gold_chunk_ids"]) != set(second["gold_chunk_ids"])):
            raise ValueError("Paired condition/gold/answerability mismatch")
        labels = first["answerable"], frozenset(first["gold_chunk_ids"])
        if key[0] in question_labels and question_labels[key[0]] != labels:
            raise ValueError("Question gold/answerability differs across audio observations")
        question_labels[key[0]] = labels
        pairs.append((first, second))
    return pairs


def _features(row):
    values = score_repair(row)
    status = row["status"]
    values.update(
        clarify_rate=float(status == "clarify"),
        changed_rate=float(row["baseline"] == "B2" and row.get("repair_action") == "repair"),
        input_unavailable_rate=float(status in INPUT_UNAVAILABLE),
        repair_error_rate=float(status in {"missing_repair", "repair_error"}),
        retrieval_error_rate=float(status == "retrieval_error"),
        nonempty_success_rate=float(status == "ok" and bool(row["ranking"])),
        empty_success_rate=float(status == "ok" and not row["ranking"]),
        retrieval_coverage_rate=float(row["retrieval_attempted"]),
    )
    return values


def _average(values):
    present = [v for v in values if v is not None]
    return mean(present) if present else None


def _summary(units):
    return {"n": len(units), "answerable_n": sum(u[0] for u in units),
            "unanswerable_n": sum(not u[0] for u in units),
            **{key: _average(u[1][key] for u in units) for key in VALUES}}


def summarize_paired(b1, b2):
    """Compare exact B1/B2 support; positive deltas mean larger B2 values."""
    pairs = _paired(b1, b2)
    if not pairs:
        return []
    features = [(left, _features(left), _features(right)) for left, right in pairs]
    conditions = sorted({row["condition"] for row, _, _ in features if row["condition"] is not None})
    result = []
    for aggregation in ("question", "audio"):
        for condition, scope in [("ALL", "all"), *((c, "literal") for c in conditions)]:
            selected = [(r, left, right) for r, left, right in features
                        if (scope == "all" or r["condition"] == condition)
                        and (aggregation != "audio" or r["audio_id"] is not None)]
            if aggregation == "audio":
                units1 = [(r["answerable"], left) for r, left, _ in selected]
                units2 = [(r["answerable"], right) for r, _, right in selected]
            else:
                grouped = defaultdict(list)
                for row, left, right in selected:
                    grouped[row["question_id"]].append((row, left, right))
                units1, units2 = [], []
                for qid in sorted(grouped):
                    group = grouped[qid]
                    answerable = group[0][0]["answerable"]
                    units1.append((answerable, {key: _average(item[1][key] for item in group) for key in VALUES}))
                    units2.append((answerable, {key: _average(item[2][key] for item in group) for key in VALUES}))
            first, second = _summary(units1), _summary(units2)
            delta = {key: first[key] for key in ("n", "answerable_n", "unanswerable_n")}
            delta.update({key: second[key] - first[key] if first[key] is not None and second[key] is not None else None
                          for key in VALUES})
            common = {"aggregation": aggregation, "condition": condition, "condition_scope": scope}
            result.extend({**common, "baseline": baseline, **values}
                          for baseline, values in (("B1", first), ("B2", second), ("delta_B2_minus_B1", delta)))
    return result


def paired_changes(b1, b2):
    """Count per-observation answerable gains/losses/ties, never semantic correctness."""
    result = {key: {"improved": 0, "regressed": 0, "tied": 0, "n": 0} for key in METRICS}
    for left, right in _paired(b1, b2):
        if not left["answerable"]:
            continue
        first, second = score_repair(left), score_repair(right)
        for key in METRICS:
            difference = second[key] - first[key]
            outcome = "improved" if difference > 1e-12 else "regressed" if difference < -1e-12 else "tied"
            result[key][outcome] += 1
            result[key]["n"] += 1
    return result
