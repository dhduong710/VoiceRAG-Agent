"""Load held-out QA/audio pairs and score document QA baselines."""
from collections import Counter
import csv
from dataclasses import dataclass
import json
from math import log2
from pathlib import Path
import re
from statistics import mean, median
from time import perf_counter
from unicodedata import normalize

from voicerag.agent.cancel import CancelToken
from voicerag.agent.mock import ANSWER, QUESTION, PASSAGE
from voicerag.agent.orchestrator import StageFailure, Turn

BASELINES = ("B0", "B1", "B2")


def read_rows(path, *, csv_format=False):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        if csv_format:
            return list(csv.DictReader(stream))
        rows = []
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            rows.append(row)
        return rows


def string(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or empty {key}: {row.get('question_id', row.get('audio_id', '?'))}")
    return value.strip()


def index(rows, key):
    result = {}
    for row in rows:
        identifier = string(row, key)
        if identifier in result:
            raise ValueError(f"Duplicate {key}: {identifier}")
        result[identifier] = row
    return result


@dataclass(frozen=True)
class Case:
    question_id: str
    audio_id: str
    condition: str
    question: str
    transcript: str
    reference: str
    gold_chunks: list[str]
    answerable: bool
    confidence: float | None = None
    asr_ms: float | None = None


def load_cases(questions, audio, asr, splits, *, split, model_id, corpus_id):
    qas = index(read_rows(questions), "question_id")
    recordings = index(read_rows(audio, csv_format=True), "audio_id")
    split_map = index(read_rows(splits, csv_format=True), "question_id")
    if set(qas) != set(split_map):
        raise ValueError("split_map.csv and questions.jsonl must contain the same question IDs")
    selected = set()
    for qid, row in qas.items():
        label = string(row, "split")
        if label not in {"train", "val", "validation", "test"} or label != string(split_map[qid], "split"):
            raise ValueError(f"Invalid or inconsistent split for {qid}")
        if label == split:
            selected.add(qid)
    outputs = index((row for row in read_rows(asr) if row.get("model_id") == model_id), "audio_id")
    if set(outputs) - set(recordings):
        raise ValueError("Selected ASR outputs contain audio IDs absent from the audio manifest")
    cases = []
    for audio_id, recording in recordings.items():
        qid = string(recording, "question_id")
        if qid not in qas:
            raise ValueError(f"{audio_id} refers to unknown question {qid}")
        source_id = recording.get("source_audio_id")
        if source_id and (source_id not in recordings or recordings[source_id]["question_id"] != qid):
            raise ValueError(f"{audio_id} has a missing source recording or a different question ID")
        if qid not in selected:
            continue
        qa = qas[qid]
        if string(qa, "source_version") != corpus_id:
            raise ValueError(f"{qid} belongs to a different corpus version")
        chunks = qa.get("gold_chunk_ids")
        answerable = qa.get("answerable")
        if (not isinstance(chunks, list) or any(not isinstance(c, str) or not c.strip() for c in chunks)
                or not isinstance(answerable, bool) or bool(chunks) != answerable):
            raise ValueError(f"Invalid gold_chunk_ids or answerable flag for {qid}")
        prediction = outputs.get(audio_id)
        if prediction is None or not isinstance(prediction.get("transcript"), str):
            raise ValueError(f"Missing ASR output for {audio_id} (model {model_id})")
        reference = string(qa, "answer_reference") if answerable else ""
        confidence = prediction.get("confidence_proxy")
        elapsed = prediction.get("elapsed_ms")
        for key, value in (("confidence_proxy", confidence), ("elapsed_ms", elapsed)):
            if value is not None and (type(value) not in (int, float) or not float("-inf") < value < float("inf")
                                      or (key == "elapsed_ms" and value < 0)):
                raise ValueError(f"Invalid {key} for {audio_id}")
        cases.append(Case(qid, audio_id, string(recording, "condition"),
                          string(qa, "question_text"), prediction["transcript"].strip(),
                          reference, chunks, answerable, confidence, elapsed))
    missing = selected - {case.question_id for case in cases}
    if missing or not cases:
        raise ValueError(f"Selected split has no paired audio/ASR for: {', '.join(sorted(missing)) or split}")
    return sorted(cases, key=lambda case: (case.question_id, case.audio_id))


def mock_cases():
    return [
        Case("MOCK-Q1", "MOCK-clean", "mock_clean", QUESTION, QUESTION,
             ANSWER, [PASSAGE.chunk_id], True),
        Case("MOCK-Q1", "MOCK-noisy", "mock_noisy", QUESTION, "Over fitting là gì?",
             ANSWER, [PASSAGE.chunk_id], True),
        Case("MOCK-Q2", "MOCK-unknown", "mock_clean", "Bài giảng nói gì về học phí?",
             "Bài giảng nói gì về học phí?", "", [], False),
    ]


def words(text):
    return re.findall(r"[^\W_]+", normalize("NFC", text).casefold())


def score(case, row, top_k):
    result = {}
    action = row.get("action")
    if case.answerable:
        gold = set(case.gold_chunks)
        ranked = list(dict.fromkeys(row["retrieved_chunk_ids"]))[:top_k]
        hits = [i for i, chunk_id in enumerate(ranked, 1) if chunk_id in gold]
        dcg = sum(1 / log2(rank + 1) for rank in hits)
        ideal = sum(1 / log2(rank + 1) for rank in range(1, min(len(gold), top_k) + 1))
        actual, expected = words(row.get("answer") or ""), words(case.reference)
        overlap = sum((Counter(actual) & Counter(expected)).values())
        citations = set(row["citation_ids"])
        result.update({
            "recall_at_1": int(1 in hits) / len(gold),
            "recall_at_k": len(hits) / len(gold),
            "mrr_at_k": 1 / hits[0] if hits else 0.0,
            "ndcg_at_k": dcg / ideal,
            "answer_exact": int(action == "answer" and actual == expected),
            "answer_token_f1": 2 * overlap / (len(actual) + len(expected)) if action == "answer" and overlap else 0.0,
            "citation_precision": len(citations & gold) / len(citations) if citations else 0.0,
            "citation_recall": len(citations & gold) / len(gold),
        })
    else:
        result["correct_abstain"] = int(action == "abstain")
        result["clarify_rate"] = int(action == "clarify")
    return result


async def evaluate(pipeline, cases, mode, baselines=BASELINES):
    rows = []
    for case in cases:
        for baseline in baselines:
            turn = Turn(transcript=case.question if baseline == "B0" else case.transcript)
            turn.confidence = None if baseline == "B0" else case.confidence
            status, error = "ok", None
            start = perf_counter()
            try:
                if not turn.transcript:
                    status, error = "failed", "NO_SPEECH"
                else:
                    await pipeline.answer(turn, [], CancelToken(), evaluation=baseline)
            except StageFailure as exc:
                status, error = "failed", exc.code.value
            row = {
                "mode": mode, "baseline": baseline, "question_id": case.question_id,
                "audio_id": case.audio_id, "condition": case.condition, "answerable": case.answerable,
                "route": turn.route,
                "status": status, "error": error, "transcript": turn.transcript,
                "retrieval_query": turn.query, "action": turn.answer.action if turn.answer else None,
                "answer": turn.answer.text if turn.answer else None,
                "retrieved_chunk_ids": [p.chunk_id for p in turn.passages],
                "citation_ids": [p.chunk_id for p in turn.answer.citations] if turn.answer else [],
                "recorded_asr_ms": case.asr_ms if baseline != "B0" else None,
                "stage_timings_ms": turn.timings, "elapsed_ms": round((perf_counter() - start) * 1000, 3),
            }
            row.update(score(case, row, pipeline.top_k))
            rows.append(row)
    return rows


def p95(values):
    from math import ceil
    return sorted(values)[ceil(len(values) * 0.95) - 1]


METRICS = (
    "recall_at_1", "recall_at_k", "mrr_at_k", "ndcg_at_k", "answer_exact",
    "answer_token_f1", "citation_precision", "citation_recall", "correct_abstain", "clarify_rate",
)


def summarize(rows):
    summary = []
    for baseline in sorted({r["baseline"] for r in rows}):
        for condition in (None, *sorted({r["condition"] for r in rows if r["baseline"] == baseline})):
            group = [r for r in rows if r["baseline"] == baseline
                     and (condition is None or r["condition"] == condition)]
            durations = [r["elapsed_ms"] for r in group]
            row = dict(mode=group[0]["mode"], baseline=baseline, condition=condition or "ALL",
                       n=len(group), answerable_n=sum(r["answerable"] for r in group),
                       failed_n=sum(r["status"] != "ok" for r in group),
                       qa_p50_ms=median(durations), qa_p95_ms=p95(durations))
            for metric in METRICS:
                values = [r[metric] for r in group if metric in r]
                row[metric] = round(mean(values), 6) if values else None
            summary.append(row)
    return summary


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
