"""Paired fixed-evidence developer pilot: old Qwen4B policy vs P4.2 bundle."""
import argparse, json, random, time, hashlib, statistics, csv
from collections import Counter
from pathlib import Path
from urllib.request import urlopen
from voicerag.common.schemas import ChatMessage, Passage
from voicerag.agent.cancel import CancelToken
from voicerag.llm.backend import LLMConfig, LocalLLMBackend
from voicerag.llm.quality_policy import QualityBackend, quality_prepare, GENERAL_QUALITY, DOCUMENT_QUALITY
from voicerag.llm.service import respond_detailed, prepare_query
from voicerag.llm.application_policy import wrap_application_services
from voicerag.agent.services import load_services
from dataclasses import replace, asdict

def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    out=a.out; out.mkdir(parents=True,exist_ok=False)
    old=Path('configs/quality_upgrade/llm_4b.yaml'); new=Path('configs/quality_upgrade/llm_4b_quality.yaml')
    backends={'old':LocalLLMBackend(LLMConfig.from_yaml(old)), 'quality':QualityBackend(LLMConfig.from_yaml(new))}
    with urlopen(backends['old'].config.base_url+'/v1/models',timeout=10) as f: aliases=[x['id'] for x in json.load(f)['data']]
    assert all(b.config.model_alias in aliases for b in backends.values()), aliases
    paths=[Path('evaluation/qa')/(n+'.json') for n in ('general_pilot_v1','document_pilot_v1','memory_pilot_v1','service_pilot_v1')]
    groups=[json.loads(p.read_text()) for p in paths]
    cases=[]
    for route,group in [('general',groups[0]),('document',groups[1]),('general',groups[2])]:
        for c in group: cases.append(dict(c,route=route,query=c.get('query',c.get('question')),history=c.get('history',[]),passages=c.get('passages',[])))
    dump(out/'run_manifest.json',dict(protocol='p4_2_fixed_route_v1',model_aliases=aliases,config_hashes={str(p):sha(p) for p in [old,new,*paths]},configs={k:asdict(v.config) for k,v in backends.items()},seed=2025,n_cases=len(cases),note='Fixed explicit route; general and memory fixtures intentionally use General QA. Prompt + decoding bundle, no causal isolation. Human/AI review needed.'))
    dump(out/'cases.json',cases); dump(out/'quality_prompts.json',dict(general=GENERAL_QUALITY,document=DOCUMENT_QUALITY))
    legacy=wrap_application_services(replace(load_services('mock'),prepare_query=prepare_query))
    routes=[]
    # Old service fixture expectation is legacy routing; application intentionally defaults CNN/Adam to document.
    for c in groups[3]:
        if c.get('fixed_route'): continue
        h=[ChatMessage(**m) for m in c['history']]; q=c['query']
        routes.append(dict(id=c['id'],query=q,fixture_route=c['expected_route'],old=asdict(legacy.prepare_query(q,h)),quality=asdict(quality_prepare(legacy.prepare_query,q,h))))
    for i,q in enumerate(['Tính kích thước output với kernel 3, stride 1 và padding 1','Kernel Linux hoạt động thế nào?','Dịch từ Attention sang tiếng Việt','U-Net dùng làm gì?','Vì sao?']):
        routes.append(dict(id=f'R{i+1}',query=q,fixture_route=['document','general','general','document','clarify'][i],old=asdict(legacy.prepare_query(q,[])),quality=asdict(quality_prepare(legacy.prepare_query,q,[]))))
    dump(out/'routes.json',routes)
    rng=random.Random(2025); rows=[]
    for b in backends.values(): b.generate([{'role':'system','content':'Trả lời ngắn gọn.'},{'role':'user','content':'Chào bạn'}])
    with (out/'predictions.jsonl').open('w',encoding='utf-8') as f:
        for c in cases:
            arms=list(backends); rng.shuffle(arms)
            for arm in arms:
                t=time.perf_counter(); row=dict(id=c['id'],arm=arm,route=c['route'],status='error')
                try:
                    result=respond_detailed(c['query'],[ChatMessage(**m) for m in c['history']],[Passage(**m) for m in c['passages']],CancelToken(),route=c['route'],backend=backends[arm]); row.update(status='ok',answer=result.answer.text,action=result.answer.action,reason=result.reason,citations=[x.chunk_id for x in result.answer.citations])
                except Exception as e: row['error']=f'{type(e).__name__}: {e}'
                row['elapsed_ms']=round((time.perf_counter()-t)*1000,3); rows.append(row); f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush(); print(c['id'],arm,row['status'],row['elapsed_ms'],flush=True)
    summary={}
    for arm in backends:
        for route in ('general','document'):
            rr=[r for r in rows if r['arm']==arm and r['route']==route]; summary[arm+'_'+route]=dict(n=len(rr),status=dict(Counter(r['status'] for r in rr)),actions=dict(Counter(r.get('action','error') for r in rr)),reasons=dict(Counter(r.get('reason','error') for r in rr)),p50_ms=statistics.median(r['elapsed_ms'] for r in rr))
    dump(out/'summary.json',summary)
    if any(r['status']!='ok' for r in rows): raise SystemExit('Technical failures; inspect predictions')
if __name__=='__main__': main()
