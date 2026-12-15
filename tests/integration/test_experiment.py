"""Catch accidental fixture scoring or mismatched inputs across B0, B1 and B2."""
import asyncio
import json

import pytest

from voicerag.agent.mock import ANSWER, PASSAGE, QUESTION
from voicerag.agent.orchestrator import Pipeline
from voicerag.agent.services import load_services
from voicerag.evaluation import evaluate, load_cases, mock_cases, summarize


def test_baselines_paired_by_audio_and_repair_only_b2():
    pipeline = Pipeline(load_services("mock"))
    try:
        data = asyncio.run(evaluate(pipeline, mock_cases(), "mock"))
    finally:
        pipeline.close()
    assert len(data) == 9 and {r["mode"] for r in data} == {"mock"}
    noisy = [r for r in data if r["audio_id"] == "MOCK-noisy"]
    assert [r["baseline"] for r in noisy] == ["B0", "B1", "B2"]
    assert [r["recall_at_k"] for r in noisy] == [1, 0, 1]
    assert noisy[1]["transcript"] == noisy[2]["transcript"]
    assert noisy[1]["retrieval_query"] != noisy[2]["retrieval_query"]
    assert all(r["correct_abstain"] == 1 for r in data if not r["answerable"])
    assert len(summarize(data)) == 9


def test_validate_requires_unambiguous_audio_and_split_ids(tmp_path):
    questions, audio, asr, splits = [tmp_path / name for name in ("qa", "audio", "asr", "splits")]
    qa = dict(question_id="Q1", question_text=QUESTION, answer_reference=ANSWER,
              gold_chunk_ids=[PASSAGE.chunk_id], answerable=True, split="test", source_version="corpus_v1")
    questions.write_text(json.dumps(qa) + "\n", encoding="utf-8")
    audio.write_text("audio_id,question_id,condition,source_audio_id\nA1,Q1,clean,\n", encoding="utf-8")
    splits.write_text("question_id,split\nQ1,test\n", encoding="utf-8")
    prediction = json.dumps(dict(audio_id="A1", model_id="model_1", transcript=QUESTION, elapsed_ms=10))
    asr.write_text(prediction + "\n", encoding="utf-8")
    options = dict(split="test", model_id="model_1", corpus_id="corpus_v1")
    assert load_cases(questions, audio, asr, splits, **options)[0].asr_ms == 10
    splits.write_text("question_id,split\nQ1,train\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inconsistent split"):
        load_cases(questions, audio, asr, splits, **options)
    splits.write_text("question_id,split\nQ1,test\n", encoding="utf-8")
    asr.write_text((prediction + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate audio_id"):
        load_cases(questions, audio, asr, splits, **options)
