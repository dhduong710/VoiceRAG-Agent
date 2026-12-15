import asyncio
from dataclasses import replace
import json

import pytest

from voicerag.agent import services
from voicerag.agent.cancel import CancelToken
from voicerag.agent.orchestrator import Pipeline, Turn
from voicerag.common.schemas import Passage, ChatMessage
from voicerag.llm.backend import GenerationResult, LLMConfig
from voicerag.llm.query_repair import RULES, repair_detailed, repair_query
from voicerag.llm.service import prepare_query, respond_prepared


@pytest.mark.parametrize('rule', RULES, ids=lambda r: r.rule_id)
def test_exact_alias(rule):
    text = 'Trong deep learning, ' + rule.alias + ' có tác dụng gì?' + (' skip connection' if rule.context else '')
    result = repair_detailed(text, [])
    assert result.prepared.transcript == text
    assert result.prepared.query == text.replace(rule.alias, rule.target, 1)
    assert result.decision == 'repair' and result.rule_ids == (rule.rule_id,)
    assert repair_query(result.prepared.query, []).query == result.prepared.query


@pytest.mark.parametrize('text', ['Dropout là gì?', 'CNN?', 'Adam?', 'resident là gì?',
    'Resident Evil là gì?', 'dịch drop out sang tiếng Việt', 'Tôi muốn drop out', 'drop out là gì?', 'over fitting là gì?',
    'Trong deep learning, over fitting và soft max là gì?', 'drop outer là gì?', 'drop out drop out là gì?',
    'Hàm ReLU hoạt động thế nào?', 'Học phí là bao nhiêu?', '  câu hỏi chưa rõ  '])
def test_keep(text):
    result = repair_detailed(text, [ChatMessage('user', 'Deep learning')], 0.01)
    assert result.decision == 'keep' and result.prepared.query == text
    assert result.prepared.transcript == text and result.prepared.route == 'document'


def test_empty_and_type():
    assert repair_query('  ', []).action == 'clarify'
    with pytest.raises(TypeError): repair_query(None, [])


def test_real_factory_wires_repair_not_normal_router(monkeypatch):
    # Avoid native audio imports; no model weights are loaded.
    monkeypatch.setattr(services, '_tv1_vad', lambda: (lambda *a: [], lambda *a: None))
    real = services.load_services('real')
    assert real.repair_query is repair_query and real.prepare_query is prepare_query
    assert services.without_documents(real).repair_query is None
    assert services.load_services('pilot').repair_query is None


def test_pipeline_only_b2_changes_retrieval_and_keeps_prompt():
    class Backend:
        config = LLMConfig()
        def count_prompt_tokens(self, messages, cancel_token=None): return 10 * len(messages)
        def generate(self, messages, cancel_token=None):
            prompts.append(json.loads(messages[-1]['content'])['question'])
            return GenerationResult(json.dumps({'action':'answer','answer':'Một kỹ thuật regularization.', 'citations':['E1']}), 1, 20, 10, 'stop')
    retrieved, prompts = [], []
    def retrieve(query, k):
        retrieved.append(query)
        return [Passage('c1','d1',1,'Dropout regularization.', .8)]
    from functools import partial
    s = replace(services.load_services('mock'), repair_query=repair_query, retrieve=retrieve,
                prepare_query=prepare_query, respond_prepared=partial(respond_prepared, backend=Backend()))
    async def check():
        pipeline = Pipeline(s)
        original = 'Trong deep learning, đờ rốp ao là gì?'
        try:
            for baseline in ('B1', 'B2', None):
                t = await pipeline.answer(Turn(transcript=original), [], CancelToken(), evaluation=baseline)
                assert t.transcript == original and t.answer.citations[0].chunk_id == 'c1'
            assert retrieved == [original, original.replace('đờ rốp ao', 'Dropout'), original]
            assert prompts == [original] * 3
        finally: pipeline.close()
    asyncio.run(check())


def test_validation_export_never_reads_gold_into_repair(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'scripts'))
    from export_tv4_repair_candidates import export, file_hash
    source = tmp_path/'predictions.jsonl'
    source.write_text(json.dumps({'baseline':'B1','question_id':'q','audio_id':'a','recorded_asr_status':'ok',
        'transcript':'Trong deep learning, drop out là gì?', 'question_text':'SECRET', 'gold_chunk_ids':['SECRET']})+'\n', encoding='utf-8')
    report = dict(split='validation',scope='official',status='completed',coverage_complete=True,actual_b1=1,
        output_sha256={'predictions.jsonl':file_hash(source)})
    (tmp_path/'report.json').write_text(json.dumps(report))
    result=export(tmp_path,tmp_path/'out')
    assert result['counts']=={'repair':1} and not result['approved_for_test']
    text=(tmp_path/'out/repair_candidates.jsonl').read_text()
    assert 'SECRET' not in text and 'Dropout' in text
    report['split']='test'
    (tmp_path/'report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError,match='never test'): export(tmp_path,tmp_path/'test-out')


def test_real_b2_test_blocked_before_loading_models(monkeypatch):
    import sys
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'scripts'))
    import run_experiment
    monkeypatch.setattr(sys, 'argv', ['run_experiment.py', '--mode', 'real', '--split', 'test'])
    monkeypatch.setattr(run_experiment, 'load_services', lambda *a, **k: pytest.fail('must not load models'))
    with pytest.raises(SystemExit) as exc: run_experiment.main()
    assert exc.value.code == 2
