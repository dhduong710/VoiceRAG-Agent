from concurrent.futures import CancelledError
from dataclasses import asdict
import csv
import json
from pathlib import Path
import sys

import pytest

from voicerag.agent.cancel import CancelToken
from voicerag.llm.backend import GenerationResult, LLMConfig, LocalLLMBackend
from voicerag.llm.general import answer_general
from voicerag.llm.prompts import build_general_prompt, PROMPTS


def test_baseline_exact():
    assert PROMPTS['baseline_v1'] == ('Bạn là VoiceRAG-Agent. Trả lời bằng tiếng Việt, ngắn gọn, dễ hiểu, '
        'giữ thuật ngữ chuyên ngành tiếng Anh khi phù hợp. '
        'Nếu không chắc chắn, hãy nói rõ. Không bịa nguồn trích dẫn.')


def test_prompt_separates_user():
    q = 'CNN là gì?'
    messages = build_general_prompt(q)
    assert messages == [{'role': 'system', 'content': PROMPTS['baseline_v1']}, {'role': 'user', 'content': q}]
    assert PROMPTS['general_v2'] != PROMPTS['baseline_v1']


@pytest.mark.parametrize('question', ['', '   ', None])
def test_empty_question(question):
    with pytest.raises(ValueError):
        build_general_prompt(question)


def test_unknown_profile():
    with pytest.raises(ValueError):
        build_general_prompt('hello', 'unknown')


def test_general_calls_backend(monkeypatch):
    b = LocalLLMBackend(LLMConfig()); token = CancelToken()
    expected = GenerationResult('Hello', 1, 10, 2, 'stop')
    def generate(messages, cancel_token=None):
        assert messages == build_general_prompt('Hi', 'baseline_v1')
        assert cancel_token is token
        return expected
    monkeypatch.setattr(b, 'generate', generate)
    assert answer_general('Hi', b, 'baseline_v1', token) is expected


def test_cancelled():
    token = CancelToken(); token.cancel()
    with pytest.raises(CancelledError):
        answer_general('Hi', LocalLLMBackend(LLMConfig()), cancel_token=token)


def test_paired_benchmark_and_manual_scores(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / 'scripts'))
    from benchmark_general_qa import run, score
    from benchmark_llm_pilot import QUESTIONS
    cases = json.loads((root / 'evaluation/qa/general_pilot_v1.json').read_text(encoding="utf-8"))
    assert [(c['id'], c['question']) for c in cases[:10]] == QUESTIONS
    class FakeBackend:
        config = LLMConfig()
        def generate(self, messages, cancel_token=None):
            return GenerationResult('mock', 10, 20, 5, 'stop')
    out = tmp_path / 'run'
    assert run(FakeBackend(), cases, out, 1, 'gpu') == 0
    summary = json.loads((out / 'summary.json').read_text(encoding="utf-8"))
    assert all(s['attempts'] == 16 for s in summary.values())
    with pytest.raises(ValueError, match='Incomplete'):
        score(out)
    with (out / 'review.csv').open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f); rows = list(reader); fields = reader.fieldnames
    for r in rows:
        r.update(accuracy_0_2='2', voice_0_1='1')
    with (out / 'review.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    score(out)
    assert json.loads((out / 'quality_summary.json').read_text(encoding="utf-8"))['all']['general_v2']['full_correct_rate'] == 1
    with pytest.raises(FileExistsError):
        run(FakeBackend(), cases, out, 1, 'gpu')
