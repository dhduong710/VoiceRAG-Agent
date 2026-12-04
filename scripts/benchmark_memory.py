"""Paired fixed-history pilot; synthetic committed histories, not B0-B2."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
from time import perf_counter
import yaml
from voicerag.common.schemas import ChatMessage
from voicerag.common.errors import VoiceRAGError
from voicerag.llm.backend import LLMConfig, LocalLLMBackend
from voicerag.llm.conversation import answer_conversation
from voicerag.llm.memory import MemoryPolicy
from voicerag.llm.prompts import DEFAULT_PROFILE, PROMPTS
from benchmark_general_qa import latency_summary
ROOT=Path(__file__).resolve().parents[1]

def dump(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def run(backend, cases, out, repeats, policy):
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'cases.json',cases); dump(out/'effective_config.json',asdict(backend.config))
    dump(out/'run_manifest.json',{'profile':DEFAULT_PROFILE,'policy':asdict(policy),'repeats':repeats,'order_seed':2025,'arms':['no_memory','memory'],'fixed_history':True})
    (out/'system_prompt.txt').write_text(PROMPTS[DEFAULT_PROFILE],encoding='utf-8')
    answer_conversation('Xin chào',[],backend,policy)
    rows=[]; rng=random.Random(2025)
    with (out/'predictions.jsonl').open('w',encoding='utf-8') as f:
        for repeat in range(1,repeats+1):
            for c in cases:
                arms=['no_memory','memory'];rng.shuffle(arms)
                for arm in arms:
                    history=[ChatMessage(**m) for m in c['history']] if arm=='memory' else []
                    t=perf_counter(); row=dict(case_id=c['id'],group=c['group'],repeat=repeat,arm=arm,question=c['query'],status='error',answer='',finish_reason=None,prompt_tokens=None,completion_tokens=None,error=None)
                    try:
                        result=answer_conversation(c['query'],history,backend,policy)
                        g,s=result.generation,result.context
                        row.update(status='ok',answer=g.text,finish_reason=g.finish_reason,prompt_tokens=g.prompt_tokens,completion_tokens=g.completion_tokens,generation_ms=g.elapsed_ms,estimated_prompt_tokens=s.prompt_tokens,included_turns=s.included_turns,dropped_turns=s.dropped_turns,selected_messages=s.messages)
                    except (VoiceRAGError,ValueError) as e: row['error']=str(e)
                    row['elapsed_ms']=(perf_counter()-t)*1000;rows.append(row)
                    f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();print(c['id'],arm,repeat,row['status'],round(row['elapsed_ms'],2),flush=True)
    dump(out/'summary.json',{a:latency_summary([r for r in rows if r['arm']==a]) for a in ['no_memory','memory']})
    shuffled=rows.copy();rng.shuffle(shuffled); key={}; byid={c['id']:c for c in cases}
    fields=['review_id','case_id','history','question','criteria','answer','status','finish_reason','accuracy_0_2','voice_0_1','notes']
    with (out/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i,r in enumerate(shuffled,1):
            rid=f'M{i:04d}'; c=byid[r['case_id']]; key[rid]={k:r[k] for k in ('case_id','group','repeat','arm','status')};failed=r['status']!='ok'
            w.writerow(dict(review_id=rid,case_id=c['id'],history=json.dumps(c['history'],ensure_ascii=False),question=c['query'],criteria=c['criteria'],answer=r['answer'],status=r['status'],finish_reason=r['finish_reason'],accuracy_0_2=0 if failed else '',voice_0_1=0 if failed else '',notes='technical error' if failed else ''))
    dump(out/'review_key.json',key)
    return int(any(r['status']!='ok' for r in rows))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--repeats',type=int,default=3);p.add_argument('--config',type=Path,default=ROOT/'configs/llm.yaml');a=p.parse_args()
    if a.repeats<1:p.error('positive repeats required')
    cases=json.loads((ROOT/'evaluation/qa/memory_pilot_v1.json').read_text());policy=MemoryPolicy(context_size=int(yaml.safe_load(a.config.read_text())['context_size']))
    return run(LocalLLMBackend(LLMConfig.from_yaml(a.config)),cases,a.out,a.repeats,policy)
if __name__=='__main__':raise SystemExit(main())
