"""P2.2 historical validation only: compare text repair with fixed dense retrieval."""
import argparse
import csv
import json
import statistics
from collections import Counter
from dataclasses import replace
from pathlib import Path
from urllib.request import build_opener, ProxyHandler
from retrieval_validation import read_jsonl, unique, sha, metrics, repair_detailed
from dual_hypothesis import confidence
from controlled_repair import SYSTEM, messages, parse_candidate, guard

ARMS=('clean_dense','primary_dense','alias_v2_dense','llm_repair','llm_guarded','llm_guarded_lowconf')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('questions','audio','primary','config','llm-config','prior','out'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): p.error('Output exists; use a new directory')
    from voicerag.rag.config import load_settings
    from voicerag.rag.service import RAGService
    from voicerag.llm.backend import LLMConfig, LocalLLMBackend
    from voicerag.asr.normalize import normalize_for_scoring
    from setup_llm import verify, RECEIPT
    import jiwer
    s=load_settings(a.config)
    if s.min_score is not None: raise ValueError('Expected original dense index without cutoff')
    chunks_path=s.corpus_dir/'corpus/chunks.jsonl'
    chunks=unique(read_jsonl(chunks_path),'chunk_id')
    qas=unique([q for q in read_jsonl(a.questions) if q['split']=='validation'],'question_id')
    with a.audio.open(encoding='utf-8-sig',newline='') as f: aud=unique(list(csv.DictReader(f)),'audio_id')
    asr_manifest=a.primary.parent/'run_manifest.json'
    m=json.loads(asr_manifest.read_text()); prior_manifest=a.prior/'run_manifest.json'
    prev=json.loads(prior_manifest.read_text())
    for path in (a.questions,a.audio,a.primary,a.config,chunks_path,asr_manifest):
        if sha(path) not in prev['inputs_sha256'].values(): raise ValueError(f'P2.1 input hash mismatch: {path}')
    if m['split']!='validation' or m['input_manifest_sha256']!=sha(a.audio) or m['samples']!=240: raise ValueError('ASR provenance mismatch')
    glossary=m['config'].get('hotwords')
    if not glossary or 'turbo' not in m['config']['model'].lower(): raise ValueError('Expected Turbo + hotwords')
    oo=unique(read_jsonl(a.primary),'audio_id')
    if len(aud)!=240 or len(qas)!=40 or set(oo)!=set(aud) or any(x['split']!='validation' for x in aud.values()): raise ValueError('Expected original validation only')
    for qid,q in qas.items():
        gold=q.get('proposed_gold_chunk_ids',q.get('gold_chunk_ids'))
        if not isinstance(gold,list) or bool(gold)!=q['answerable'] or len(gold)!=len(set(gold)) or not set(gold)<=chunks.keys(): raise ValueError('Invalid gold')
        if q.get('proposed_source_version',q.get('source_version'))!=s.corpus_id: raise ValueError('Corpus mismatch')
        if Counter(x['condition'] for x in aud.values() if x['question_id']==qid)!={'clean-original':2,'noisy-light':2,'noisy-hard':2}: raise ValueError('Incomplete audio pairs')
    for aid,x in aud.items():
        o=oo[aid]
        if any(o[k]!=x[k] for k in ('question_id','split','condition')) or o.get('source_audio_id')!=(x.get('source_audio_id') or None) or x['reference_transcript']!=qas[x['question_id']]['question_text']: raise ValueError('Paired metadata mismatch')
        if o['model_id']!=m['config']['model'] or o['checkpoint_version']!=m['config']['revision']: raise ValueError('Model identity mismatch')
    prior_path=a.prior/'predictions.jsonl'
    old_rows={(r['audio_id'],r['arm']):r for r in read_jsonl(prior_path) if r['arm'] in ARMS[:3]}
    if set(old_rows)!={(aid,arm) for aid in aud for arm in ARMS[:3]}: raise ValueError('P2.1 baseline coverage mismatch')
    model_receipt=verify()
    c=replace(LLMConfig.from_yaml(a.llm_config),temperature=0.,top_p=1.,top_k=1,min_p=0.,presence_penalty=0.,seed=42,max_tokens=192,enable_thinking=False)
    if c.model_alias!='qwen3-4b-instruct-2507': raise ValueError('Expected Qwen 4B config')
    backend=LocalLLMBackend(c)
    with build_opener(ProxyHandler({})).open(c.base_url.rstrip('/')+'/v1/models',timeout=15) as response: server_models=json.load(response)
    if c.model_alias not in {x.get('id') for x in server_models['data']}: raise ValueError('Wrong running LLM server')
    rag=RAGService(s); ready=rag.readiness()
    if ready['index_id']!=prev['rag']['index_id'] or ready['embedding']!=prev['rag']['embedding']: raise ValueError('RAG identity differs from P2.1')
    from dataclasses import asdict
    a.out.mkdir(parents=True)
    (a.out/'system_prompt.txt').write_text(SYSTEM+'\n',encoding='utf-8')
    manifest={'scope':'historical validation only; provisional labels; no test claims','status':'running','inputs_sha256':{str(x):sha(x) for x in (a.questions,a.audio,a.primary,a.config,a.llm_config,chunks_path,asr_manifest,prior_manifest,prior_path,RECEIPT,Path(__file__),Path(__file__).with_name('controlled_repair.py'))},'rag':ready,'model_receipt':model_receipt,'server_models':server_models,'generation_config':asdict(c),'glossary':glossary,'gate_logprob_max':-.25,'methods':ARMS,'note':'Cached unique transcripts; generation latency only for actual calls; not live E2E. Gold and references only evaluator.'}
    def receipt(): (a.out/'run_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    receipt()
    cache={};rank_cache={};rows=[];decisions=[];word_rows=[]
    def rank(query):
        if not query.strip():return []
        if query not in rank_cache:rank_cache[query]=[x.chunk_id for x in rag.retrieve(query,5)]
        return rank_cache[query]
    with (a.out/'generation_jobs.jsonl').open('x',encoding='utf-8') as jobs:
        for aid,x in aud.items():
            q=qas[x['question_id']];o=oo[aid];raw=o['transcript'] if o['status']=='ok' else ''
            if raw and raw not in cache:
                g=backend.generate(messages(raw,glossary))
                cand,status=parse_candidate(g.text,g.finish_reason,raw)
                ok,reason=guard(raw,cand) if status=='valid' else (False,status)
                cache[raw]=(cand,status,ok,reason)
                jobs.write(json.dumps(dict(raw=raw,model_output=g.text,candidate=cand,parse_status=status,guard=ok,guard_reason=reason,elapsed_ms=g.elapsed_ms,finish_reason=g.finish_reason,prompt_tokens=g.prompt_tokens,completion_tokens=g.completion_tokens),ensure_ascii=False)+'\n');jobs.flush()
                if len(cache)%10==0:print('Unique repair jobs:',len(cache),flush=True)
            cand,status,ok,reason=cache.get(raw,(raw,'empty',False,'empty'))
            lp=confidence(o); low=lp is not None and lp<=-.25
            guarded=cand if ok else raw; gated=cand if ok and low else raw
            alias=repair_detailed(raw,[]).prepared.query if raw.strip() else ''
            queries=dict(zip(ARMS,(q['question_text'],raw,alias,cand,guarded,gated)))
            gold=set(q.get('proposed_gold_chunk_ids',q.get('gold_chunk_ids')))
            for arm,query in queries.items():
                ids=rank(query)
                if arm in ARMS[:3] and ids!=old_rows[aid,arm]['ranked_chunk_ids']:raise ValueError(f'Baseline ranks drifted: {aid}/{arm}')
                rows.append(dict(arm=arm,question_id=x['question_id'],audio_id=aid,condition=x['condition'],answerable=q['answerable'],ranked_chunk_ids=ids,**metrics(gold,ids)))
                word_rows.append(dict(arm=arm,condition=x['condition'],ref=normalize_for_scoring(x['reference_transcript']),hyp=normalize_for_scoring(query)))
            decisions.append(dict(audio_id=aid,question_id=x['question_id'],condition=x['condition'],raw=raw,candidate=cand,guarded=guarded,gated=gated,parse_status=status,guard_reason=reason,guard=ok,low_confidence=low,primary_logprob=lp))
    def dump(name, data): (a.out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in data),encoding='utf-8')
    dump('predictions.jsonl',rows);dump('decisions.jsonl',decisions)
    base={r['audio_id']:r for r in rows if r['arm']=='primary_dense'}
    summary=[];text_summary=[]
    for arm in ARMS:
        for condition in ('all','clean-original','noisy-light','noisy-hard'):
            rr=[r for r in rows if r['arm']==arm and r['answerable'] and (condition=='all' or r['condition']==condition)]
            summary.append(dict(arm=arm,condition=condition,n=len(rr),**{k:statistics.mean(r[k] for r in rr) for k in ('hit_at_5','recall_at_5','mrr_at_5')},rescued=sum(r['hit_at_5']>base[r['audio_id']]['hit_at_5'] for r in rr),lost=sum(r['hit_at_5']<base[r['audio_id']]['hit_at_5'] for r in rr)))
            ww=[r for r in word_rows if r['arm']==arm and (condition=='all' or r['condition']==condition)]
            refs=[r['ref'] for r in ww];hyps=[r['hyp'] for r in ww]
            text_summary.append(dict(arm=arm,condition=condition,n=len(ww),wer=jiwer.wer(refs,hyps),cer=jiwer.cer([v.replace(' ','') for v in refs],[v.replace(' ','') for v in hyps])))
    for name,table in [('summary.csv',summary),('text_metrics.csv',text_summary)]:
        with (a.out/name).open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    manifest.update(status='complete',predictions=len(rows),unique_jobs=len(cache),parse_status_counts=dict(Counter(d['parse_status'] for d in decisions)),guard_reason_counts=dict(Counter(d['guard_reason'] for d in decisions)),low_confidence_count=sum(d['low_confidence'] for d in decisions));receipt()
    print('PASS: P2.2 historical validation',len(rows),'predictions')

if __name__=='__main__': main()
