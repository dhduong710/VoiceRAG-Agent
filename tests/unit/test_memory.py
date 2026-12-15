import io,json
from concurrent.futures import CancelledError
import pytest
from voicerag.common.schemas import ChatMessage as M
from voicerag.agent.cancel import CancelToken
from voicerag.llm.backend import LLMConfig,LocalLLMBackend,GenerationResult
from voicerag.llm.memory import MemoryPolicy,build_context
from voicerag.llm.conversation import answer_conversation

def count(ms):return len(ms)*10

def pairs(n):return [m for i in range(n) for m in (M('user',f'u{i}'),M('assistant',f'a{i}'))]

def test_latest_pairs_and_budget():
    h=pairs(8); s=build_context('q',h,count,20,MemoryPolicy(100,6,10))
    assert s.included_turns==2 and s.dropped_turns==6 and s.messages[1]['content']=='u6'
    assert s.messages[-1]['content']=='q' and len(h)==16

def test_max_turns():
    assert build_context('q',pairs(8),count,10).included_turns==6

def test_interrupted_prefix():
    h=[M('user','q'),M('assistant','spoken only','interrupted')]
    s=build_context('follow',h,count,20)
    assert s.messages[2]['content']=='spoken only'

def test_empty_interrupted():
    s=build_context('q',[M('user','old'),M('assistant','','interrupted')],count,20)
    assert s.included_turns==0 and s.dropped_turns==1

@pytest.mark.parametrize('h',[[M('user','q')],[M('assistant','x'),M('user','y')],[M('user','q'),M('assistant','')]])
def test_invalid_history(h):
    with pytest.raises(ValueError):build_context('q',h,count,20)

def test_no_truncate_current_query():
    with pytest.raises(ValueError):build_context('q',[],count,20,MemoryPolicy(30,6,5))

def test_server_tokenizer(monkeypatch):
    b=LocalLLMBackend(LLMConfig()); paths=[]
    def send(req,timeout):
        paths.append(req.full_url); body=json.loads(req.data)
        if req.full_url.endswith('/apply-template'):
            assert body['chat_template_kwargs']=={'enable_thinking':False}; result={'prompt':'rendered'}
        else:
            assert body['content']=='rendered' and body['parse_special'];result={'tokens':[1,2,3]}
        return io.BytesIO(json.dumps(result).encode())
    monkeypatch.setattr(b._opener,'open',send)
    assert b.count_prompt_tokens([{'role':'user','content':'q'}])==3 and len(paths)==2

def test_cancel_before_tokenizer():
    t=CancelToken();t.cancel()
    with pytest.raises(CancelledError):LocalLLMBackend(LLMConfig()).count_prompt_tokens([],t)

def test_conversation_no_global_state():
    class B:
        config=LLMConfig()
        def count_prompt_tokens(self,m,t=None):return count(m)
        def generate(self,m,cancel_token=None):return GenerationResult('ok',1,count(m),2,'stop')
    b=B(); assert answer_conversation('q',pairs(1),b).context.included_turns==1
    assert answer_conversation('q',[],b).context.included_turns==0

def test_actual_budget_reject():
    class B:
        config=LLMConfig()
        def count_prompt_tokens(self,m,t=None):return count(m)
        def generate(self,m,cancel_token=None):return GenerationResult('ok',1,4096,2,'stop')
    with pytest.raises(ValueError):answer_conversation('q',[],B())

def test_benchmark_mock(tmp_path,monkeypatch):
    from pathlib import Path
    root=Path(__file__).resolve().parents[2];monkeypatch.syspath_prepend(str(root/'scripts'))
    from benchmark_memory import run
    class B:
        config=LLMConfig()
        def count_prompt_tokens(self,m,t=None):return count(m)
        def generate(self,m,cancel_token=None):return GenerationResult('ok',1,count(m),2,'stop')
    cases=json.loads((root/'evaluation/qa/memory_pilot_v1.json').read_text(encoding="utf-8"));out=tmp_path/'run'
    assert run(B(),cases,out,1,MemoryPolicy())==0
    rows=[json.loads(l) for l in (out/'predictions.jsonl').read_text(encoding="utf-8").splitlines()];assert len(rows)==24
    assert all(r['included_turns']==0 for r in rows if r['arm']=='no_memory')
    assert next(r for r in rows if r['case_id']=='M12' and r['arm']=='memory')['included_turns']==6
