"""Step 5 routed development pilot and labeled historical regressions; fixture retrieval only."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
from time import perf_counter
import yaml
from benchmark_general_qa import dump
from voicerag.agent.cancel import CancelToken
from voicerag.common.schemas import ChatMessage, Passage
from voicerag.common.errors import VoiceRAGError
from voicerag.llm.backend import LLMConfig, LocalLLMBackend
from voicerag.llm.memory import MemoryPolicy
from voicerag.llm.service import prepare_query, respond_detailed
from voicerag.llm.prompts import DEFAULT_PROFILE, PROMPTS
from voicerag.llm.prompt_templates.document import DOCUMENT_V1
ROOT = Path(__file__).resolve().parents[1]


class CountingBackend:
    """Observe actual generation calls, including failures; not inferred from route."""
    def __init__(self, backend):
        self.backend = backend
        self.config = backend.config
        self.calls = 0
        self.generation = None
    def count_prompt_tokens(self, messages, cancel_token=None):
        return self.backend.count_prompt_tokens(messages, cancel_token)
    def generate(self, messages, cancel_token=None):
        self.calls += 1
        self.generation = self.backend.generate(messages, cancel_token=cancel_token)
        return self.generation


def run(backend, cases, out, repeats, policy):
    out.mkdir(parents=True, exist_ok=False)
    dump(out/'cases.json', cases)
    dump(out/'effective_config.json', asdict(backend.config))
    dump(out/'run_manifest.json', {'repeats': repeats, 'order_seed': 2025, 'policy': asdict(policy),
         'general_profile': DEFAULT_PROFILE, 'fixture_retrieval': True, 'warmups': 2,
         'note': 'Development routing/guards; fixed-route regression excluded from route score; no live RAG or ASR.'})
    (out/'general_prompt.txt').write_text(PROMPTS[DEFAULT_PROFILE], encoding='utf-8')
    (out/'document_prompt.txt').write_text(DOCUMENT_V1, encoding='utf-8')
    for route in ('general','document'):
        c = next(c for c in cases if c['expected_route']==route and c['expected_action']=='answer' and not c['fixed_route'])
        respond_detailed(c['query'], [ChatMessage(**m) for m in c['history']], [Passage(**p) for p in c['passages']] if route=='document' else [], CancelToken(), route=route, backend=backend, policy=policy)
    rng = random.Random(2025)
    rows = []
    with (out/'predictions.jsonl').open('w',encoding='utf-8') as f:
        for repeat in range(1,repeats+1):
            order = list(cases); rng.shuffle(order)
            for c in order:
                h = [ChatMessage(**m) for m in c['history']]
                observed = CountingBackend(backend)
                row = dict(case_id=c['id'],group=c['group'],repeat=repeat,question=c['query'],
                           fixed_route=c['fixed_route'],expected_route=c['expected_route'],expected_action=c['expected_action'],expected_reason=c['expected_reason'],
                           route=None,retrieval_query=None,retrieval_called=False,action=None,reason=None,answer='',citations=[],status='error',error=None)
                start=perf_counter()
                try:
                    prepared=prepare_query(c['query'],h)
                    route=c['expected_route'] if c['fixed_route'] else prepared.route
                    row.update(route=route,retrieval_query=prepared.query)
                    # TV6 mock orchestration: only the chosen document route receives fixture evidence.
                    # This lookup does not measure real retrieval; labels never select a routed case's route.
                    passages=[]
                    if route=='document':
                        row['retrieval_called']=True
                        passages=[Passage(**p) for p in c['passages']]
                    result=respond_detailed(c['query'],h,passages,CancelToken(),route=route,backend=observed,policy=policy)
                    row.update(status='ok',action=result.answer.action,reason=result.reason,answer=result.answer.text,
                               citations=[p.chunk_id for p in result.answer.citations])
                except (VoiceRAGError,ValueError,TypeError) as exc:
                    row['error']=str(exc)
                g=observed.generation
                row.update(model_calls=observed.calls,elapsed_ms=(perf_counter()-start)*1000,
                           raw_output=g.text if g else None,finish_reason=g.finish_reason if g else None,
                           prompt_tokens=g.prompt_tokens if g else None,completion_tokens=g.completion_tokens if g else None,
                           generation_ms=g.elapsed_ms if g else None)
                rows.append(row);f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
                print(c['id'],repeat,row['route'],row['action'],row['reason'],row['status'],flush=True)
    routed=[r for r in rows if not r['fixed_route']]
    ok=[r for r in rows if r['status']=='ok']
    def count_correct(rr,key):return sum(r['status']=='ok' and r[key]==r['expected_'+key] for r in rr)
    required=[r for r in rows if r['expected_reason'] is not None]
    from statistics import median
    from math import ceil
    def timing(rr):
        vals=sorted(r['elapsed_ms'] for r in rr if r['status']=='ok')
        return {'n':len(vals),'p50_ms':median(vals) if vals else None,'p95_ms':vals[ceil(.95*len(vals))-1] if vals else None}
    dump(out/'summary.json', {'attempts':len(rows),'success':len(ok),'errors':len(rows)-len(ok),
        'route_attempts':len(routed),'route_correct':count_correct(routed,'route'),
        'route_confusion':{e:{(a or 'error'):sum(r['expected_route']==e and r['route']==a for r in routed) for a in ('general','document','clarify',None)} for e in ('general','document','clarify')},
        'action_correct':count_correct(rows,'action'),'required_reason_attempts':len(required),'required_reason_correct':count_correct(required,'reason'),
        'reason_counts':dict(Counter(r['reason'] or 'technical_error' for r in rows)),
        'generation_calls':sum(r['model_calls'] for r in rows),'fixture_retrieval_calls':sum(r['retrieval_called'] for r in rows),
        'all_latency':timing(rows),'model_called_latency':timing([r for r in rows if r['model_calls']]),
        'no_model_latency':timing([r for r in rows if not r['model_calls']])})
    byid={c['id']:c for c in cases}; shuffled=list(rows);rng.shuffle(shuffled);key={}
    fields=['review_id','case_id','question','history','evidence','criteria','answer','action','citations','status','accuracy_0_2','voice_0_1','semantic_grounded_0_1','notes']
    with (out/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i,r in enumerate(shuffled,1):
            rid=f'S{i:04d}';c=byid[r['case_id']];key[rid]={k:r[k] for k in ('case_id','repeat','group','route','status')}
            w.writerow(dict(review_id=rid,case_id=c['id'],question=c['query'],history=json.dumps(c['history'],ensure_ascii=False),
                            evidence=json.dumps(c['passages'] if r['retrieval_called'] else [],ensure_ascii=False),criteria=c['criteria'],answer=r['answer'],action=r['action'],citations=json.dumps(r['citations']),status=r['status'],accuracy_0_2=0 if r['status']!='ok' else '',voice_0_1=0 if r['status']!='ok' else '',semantic_grounded_0_1='',notes=''))
    dump(out/'review_key.json',key)
    return int(len(ok)!=len(rows))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--repeats',type=int,default=3);p.add_argument('--config',type=Path,default=ROOT/'configs/llm.yaml');a=p.parse_args()
    if a.repeats<1:p.error('positive repeats required')
    cases=json.loads((ROOT/'evaluation/qa/service_pilot_v1.json').read_text(encoding='utf-8'))
    policy=MemoryPolicy(context_size=int(yaml.safe_load(a.config.read_text())['context_size']))
    return run(LocalLLMBackend(LLMConfig.from_yaml(a.config)),cases,a.out,a.repeats,policy)
if __name__=='__main__':raise SystemExit(main())
