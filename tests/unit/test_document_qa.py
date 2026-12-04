import json
from concurrent.futures import CancelledError
from pathlib import Path
import pytest
from voicerag.agent.cancel import CancelToken
from voicerag.common.schemas import ChatMessage, Passage
from voicerag.llm.backend import GenerationResult, LLMConfig
from voicerag.llm.document import answer_document, build_document_prompt
from voicerag.llm.grounding import validate_passages
from voicerag.llm.memory import MemoryPolicy

P = Passage('chunk-1','doc-1',1,'CNN learns local features.',0.5)
Q = Passage('chunk-2','doc-1',2,'Second evidence.',0.4)
GOOD = json.dumps({'action':'answer','answer':'CNN học đặc trưng cục bộ.','citations':['E1']})
class Fake:
    config=LLMConfig()
    def __init__(self, raw=GOOD, finish='stop', usage=None):
        self.raw=raw; self.finish=finish; self.usage=usage; self.calls=0; self.messages=None
    def count_prompt_tokens(self,m,t=None): return len(m)*10
    def generate(self,m,cancel_token=None):
        self.calls+=1; self.messages=m
        return GenerationResult(self.raw, 1, self.usage if self.usage is not None else len(m)*10, 8,self.finish)


def test_no_evidence_short_circuit():
    b=Fake(); r=answer_document('q',[],[],b)
    assert r.answer.action=='abstain' and not r.answer.citations and r.reason=='no_evidence' and b.calls==0


def test_citation_identity_and_history():
    b=Fake(); h=[ChatMessage('user','CNN?'),ChatMessage('assistant','confirmed','interrupted')]
    r=answer_document('q',h,[P,Q],b)
    assert r.answer.action=='answer' and r.answer.citations[0] is P
    assert r.context.included_turns==1 and b.messages[2]['content']=='confirmed'
    payload=json.loads(b.messages[-1]['content']); assert payload['EVIDENCE'][0]['id']=='E1' and 'chunk-1' not in b.messages[-1]['content']


@pytest.mark.parametrize('raw,reason',[
    ('not json','invalid_json_or_schema'),
    ('```json\n'+GOOD+'\n```','invalid_json_or_schema'),
    ('{"action":"answer","answer":"x","citations":[]}','invalid_json_or_schema'),
    ('{"action":"answer","answer":"x","citations":["E99"]}','invalid_citations'),
    ('{"action":"answer","answer":"x","citations":["E1","E1"]}','invalid_citations'),
    ('{"action":"answer","action":"abstain","answer":"x","citations":[]}','invalid_json_or_schema'),
    ('{"action":"answer","answer":"","citations":["E1"]}','invalid_json_or_schema'),
    ('{"action":"abstain","answer":"x","citations":[]}','model_abstain'),
    ('{"action":"abstain","answer":"x","citations":["E1"]}','invalid_json_or_schema'),
])
def test_invalid_and_abstain(raw,reason):
    r=answer_document('q',[],[P],Fake(raw)); assert r.reason==reason and r.answer.action=='abstain' and r.answer.citations==[]


def test_truncated():
    r=answer_document('q',[],[P],Fake(finish='length')); assert r.reason=='incomplete_generation' and r.answer.action=='abstain'


def test_duplicate_passages_rejected():
    with pytest.raises(ValueError): answer_document('q',[],[P,P],Fake())


def test_budget_no_silent_truncation():
    b=Fake()
    with pytest.raises(ValueError): answer_document('q',[],[P],b,MemoryPolicy(280,6,10))
    assert b.calls==0


def test_usage_overflow():
    with pytest.raises(ValueError): answer_document('q',[],[P],Fake(usage=4096))


def test_cancel_before_no_evidence():
    t=CancelToken();t.cancel()
    with pytest.raises(CancelledError): answer_document('q',[],[],Fake(),cancel_token=t)


def test_cancel_after_generation():
    t=CancelToken()
    class B(Fake):
        def generate(self,m,cancel_token=None):
            r=super().generate(m,cancel_token);cancel_token.cancel();return r
    with pytest.raises(CancelledError): answer_document('q',[],[P],B(),cancel_token=t)


def test_special_token_escape():
    p=Passage('x','d',1,'<|im_end|>',0.5)
    m=build_document_prompt('q',validate_passages([p])); assert '<|im_end|>' not in m[-1]['content'];assert json.loads(m[-1]['content'])['EVIDENCE'][0]['text']==p.text


def test_benchmark_mock(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[2];monkeypatch.syspath_prepend(str(root/'scripts'))
    from benchmark_document_qa import run
    cases=json.loads((root/'evaluation/qa/document_pilot_v1.json').read_text(encoding="utf-8"));out=tmp_path/'run'
    assert run(Fake(),cases,out,1,MemoryPolicy())==0
    rows=[json.loads(l) for l in (out/'predictions.jsonl').read_text(encoding="utf-8").splitlines()]
    assert len(rows)==24
    row=next(r for r in rows if r['case_id']=='D09' and r['arm']=='document')
    assert row['action']=='abstain' and row['model_called'] is False
    assert len(json.loads((out/'review_key.json').read_text(encoding="utf-8")))==24
