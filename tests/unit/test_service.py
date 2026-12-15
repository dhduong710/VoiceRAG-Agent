import json
from pathlib import Path
from concurrent.futures import CancelledError
import pytest
from voicerag.agent.cancel import CancelToken
from voicerag.common.schemas import ChatMessage as M, Passage as P
from voicerag.llm.backend import LLMConfig, GenerationResult
from voicerag.llm.service import prepare_query, respond, respond_prepared, respond_detailed
from voicerag.llm.guards import seed_conflict

ROOT=Path(__file__).resolve().parents[2]
CASES=json.loads((ROOT/'evaluation/qa/service_pilot_v1.json').read_text(encoding="utf-8"))

class Fake:
    config=LLMConfig()
    def __init__(self,text='Câu trả lời.',finish='stop'):
        self.text=text;self.finish=finish;self.calls=0;self.messages=None
    def count_prompt_tokens(self,m,t=None): return 10*len(m)
    def generate(self,m,cancel_token=None):
        self.calls+=1;self.messages=m
        return GenerationResult(self.text,1,10*len(m),8,self.finish)

@pytest.mark.parametrize('c',[c for c in CASES if not c['fixed_route']],ids=lambda c:c['id'])
def test_routing_cases(c):
    p=prepare_query(c['query'],[M(**m) for m in c['history']])
    assert p.route==c['expected_route'] and p.transcript==c['query']
    assert p.action==('clarify' if p.route=='clarify' else 'answer')


def test_followup_retrieval_and_original_answer():
    h=[M('user','LSTM là gì?'),M('assistant','Mạng hồi tiếp.')];q='Nó có ưu điểm gì?'
    p=prepare_query(q,h,.05);assert p.query=='LSTM là gì?\n'+q and p.transcript==q
    b=Fake(json.dumps({'action':'answer','answer':'Kiểm soát thông tin tuần tự.','citations':['E1']}))
    e=P('c','d',1,'LSTM kiểm soát thông tin tuần tự.',.5)
    a=respond_prepared(p,h,[e],CancelToken(),backend=b)
    assert a.citations[0] is e and json.loads(b.messages[-1]['content'])['question']==q


def test_explicit_route_required():
    with pytest.raises(TypeError):respond('q',[],[],CancelToken())

@pytest.mark.parametrize('route,q,reason',[('clarify','CNN là gì?','router_clarify'),('document','Theo slide?','no_evidence')])
def test_skip_model(route,q,reason):
    b=Fake();r=respond_detailed(q,[],[],CancelToken(),route=route,backend=b);assert r.reason==reason and b.calls==0


def test_non_document_rejects_passages():
    with pytest.raises(ValueError):respond('q',[],[P('c','d',1,'text',.5)],CancelToken(),route='general',backend=Fake())

@pytest.mark.parametrize('idx',[20,21])
def test_interrupted_recall(idx):
    c=CASES[idx];b=Fake();h=[M(**m) for m in c['history']]
    r=respond_detailed(c['query'],h,[],CancelToken(),route='general',backend=b)
    assert r.reason=='interrupted_recall_guard' and r.answer.action=='abstain' and b.calls==0
    assert 'LIME-43' not in r.answer.text


def test_interrupted_metadata():
    b=Fake();h=[M('user','q'),M('assistant','spoken','interrupted')]
    respond('Giải thích.',h,[],CancelToken(),route='general',backend=b)
    assert 'confirmed played: spoken' in b.messages[2]['content'] and 'Do not infer unplayed' in b.messages[0]['content']
    assert h[1].content=='spoken'


def test_empty_interrupted_metadata():
    b=Fake();h=[M('user','q'),M('assistant','','interrupted')]
    respond('Giải thích.',h,[],CancelToken(),route='general',backend=b)
    assert 'no assistant text was confirmed played' in b.messages[2]['content']


def test_conflict_and_negative_controls():
    c=CASES[-1];p=[P(**e) for e in c['passages']];b=Fake()
    r=respond_detailed(c['query'],[],p,CancelToken(),route='document',backend=b)
    assert r.reason=='scoped_seed_conflict' and b.calls==0
    assert not seed_conflict(c['query'],[p[0],P('z',p[0].doc_id,2,'Thí nghiệm Y sử dụng seed 83.',.8)])
    assert not seed_conflict(c['query'],[p[0],P('z',p[0].doc_id,2,'Thí nghiệm X sử dụng seed 83 trong phiên bản 2.',.8)])
    assert not seed_conflict(c['query'],[p[0],P('z','other-doc',2,'Thí nghiệm X sử dụng seed 83.',.8)])

@pytest.mark.parametrize('route',['general','document'])
def test_question_echo(route):
    q='Adam khác SGD?';p=[P('c','d',1,'Adam dùng moment.',.5)] if route=='document' else []
    text=json.dumps({'action':'answer','answer':q,'citations':['E1']}) if p else q.upper().rstrip('?')
    r=respond_detailed(q,[],p,CancelToken(),route=route,backend=Fake(text))
    assert r.reason=='question_echo' and r.answer.action=='abstain' and not r.answer.citations


def test_general_length_stop():
    assert respond_detailed('q',[],[],CancelToken(),route='general',backend=Fake(finish='length')).reason=='incomplete_generation'


def test_cancel_before_guard():
    t=CancelToken();t.cancel()
    with pytest.raises(CancelledError):respond('q',[],[],t,route='clarify')


def test_benchmark(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from benchmark_service import run
    from voicerag.llm.memory import MemoryPolicy
    out=tmp_path/'run';assert run(Fake(),CASES,out,1,MemoryPolicy())==0
    rows=[json.loads(l) for l in (out/'predictions.jsonl').read_text(encoding="utf-8").splitlines()]
    assert len(rows)==24 and len({r['case_id'] for r in rows})==24
    assert all(r['model_calls']==0 for r in rows if r['expected_reason'])
    s=json.loads((out/'summary.json').read_text(encoding="utf-8"));assert s['route_correct']==s['route_attempts']==23
    assert s['required_reason_correct']==s['required_reason_attempts']
