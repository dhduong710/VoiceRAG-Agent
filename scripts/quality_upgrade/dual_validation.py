"""P2.1: paired hypothesis retrieval, historical validation ONLY. No training/test."""
import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from time import perf_counter
from retrieval_validation import read_jsonl, unique, sha, metrics, repair_detailed, CharIndex
from dual_hypothesis import canonical, confidence, should_try, weighted_rrf

ARMS = ('clean_dense','primary_dense','alternate_dense','alias_v2_dense','primary_char_fusion','dual_always','dual_gated','dual_gated_protected','dual_gated_lex_protected')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('questions','audio','primary','alternate','config','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): p.error('Output exists; use a new directory')
    from voicerag.rag.config import load_settings
    from voicerag.rag.service import RAGService
    s=load_settings(a.config)
    if s.min_score is not None: raise ValueError('Expected original dense index without cutoff')
    chunks_path=s.corpus_dir/'corpus/chunks.jsonl'
    chunks=unique(read_jsonl(chunks_path),'chunk_id')
    qas=unique([q for q in read_jsonl(a.questions) if q['split']=='validation'],'question_id')
    with a.audio.open(encoding='utf-8-sig',newline='') as f:
        aud=unique(list(csv.DictReader(f)),'audio_id')
    if len(aud)!=240 or len(qas)!=40 or any(x['split']!='validation' for x in aud.values()):
        raise ValueError('Expected exclusively 240 validation audio / 40 questions')
    for qid,q in qas.items():
        gold=q.get('proposed_gold_chunk_ids',q.get('gold_chunk_ids'))
        if not isinstance(gold,list) or bool(gold)!=q['answerable'] or len(gold)!=len(set(gold)) or not set(gold)<=chunks.keys(): raise ValueError('Invalid gold evidence')
        if q.get('proposed_source_version',q.get('source_version'))!=s.corpus_id: raise ValueError('Corpus mismatch')
        if Counter(x['condition'] for x in aud.values() if x['question_id']==qid)!={'clean-original':2,'noisy-light':2,'noisy-hard':2}: raise ValueError('Incomplete pairs')
    manifests=[x.parent/'run_manifest.json' for x in (a.primary,a.alternate)]
    ms=[json.loads(x.read_text()) for x in manifests]
    for m in ms:
        if m['split']!='validation' or m['input_manifest_sha256']!=sha(a.audio) or m['samples']!=240: raise ValueError('ASR provenance mismatch')
    c1,c2=[m['config'] for m in ms]
    if not c1.get('hotwords') or c2.get('hotwords') or {k:v for k,v in c1.items() if k!='hotwords'}!={k:v for k,v in c2.items() if k!='hotwords'}: raise ValueError('Expected same ASR config except primary hotwords')
    outputs=[unique(read_jsonl(x),'audio_id') for x in (a.primary,a.alternate)]
    for oo in outputs:
        if set(oo)!=set(aud): raise ValueError('ASR coverage mismatch')
        for aid,x in aud.items():
            o=oo[aid]
            if any(o[k]!=x[k] for k in ('question_id','split','condition')) or o.get('source_audio_id')!=(x.get('source_audio_id') or None) or x['reference_transcript']!=qas[x['question_id']]['question_text']: raise ValueError('Paired metadata mismatch')
            if o['model_id']!=c1['model'] or o['checkpoint_version']!=c1['revision']: raise ValueError('Model identity mismatch')
    rag=RAGService(s);ready=rag.readiness();lex=CharIndex(chunks.values());cache={};rows=[];decisions=[]
    def rank(query,kind):
        if not query.strip(): return []
        key=(query,kind)
        if key not in cache:
            cache[key]=lex.rank(query,20) if kind=='char' else [p.chunk_id for p in rag.retrieve(query,20)]
        return cache[key]
    for aid,x in aud.items():
        q=qas[x['question_id']];o,b=(oo[aid] for oo in outputs)
        raw=o['transcript'] if o['status']=='ok' else '';alt=b['transcript'] if b['status']=='ok' else ''
        start=perf_counter();d=rank(raw,'dense');e=rank(alt,'dense');l=rank(raw,'char')
        disagreement=bool(alt.strip()) and canonical(raw)!=canonical(alt)
        gate=should_try(o,b)
        dual=[(d,1.),(e,.5)]
        repaired=repair_detailed(raw,[]).prepared.query if raw.strip() else ''
        ranks={'clean_dense':rank(q['question_text'],'dense')[:5], 'primary_dense':d[:5], 'alternate_dense':e[:5], 'alias_v2_dense':rank(repaired,'dense')[:5], 'primary_char_fusion':weighted_rrf([(d,1.),(l,1.)]), 'dual_always':weighted_rrf(dual) if disagreement else d[:5], 'dual_gated':weighted_rrf(dual) if gate else d[:5], 'dual_gated_protected':weighted_rrf(dual,protect=2) if gate else d[:5], 'dual_gated_lex_protected':weighted_rrf(dual+[(l,.25)],protect=2) if gate else d[:5]}
        gold=set(q.get('proposed_gold_chunk_ids',q.get('gold_chunk_ids')))
        for arm in ARMS:
            rows.append(dict(arm=arm,question_id=x['question_id'],audio_id=aid,condition=x['condition'],answerable=q['answerable'],ranked_chunk_ids=ranks[arm],**metrics(gold,ranks[arm])))
        decisions.append(dict(audio_id=aid,question_id=x['question_id'],condition=x['condition'],primary_query=raw,alternate_query=alt,primary_logprob=confidence(o),alternate_logprob=confidence(b),disagreement=disagreement,gate=gate,offline_cached_eval_ms=(perf_counter()-start)*1000))
    a.out.mkdir(parents=True)
    def dump(name, data): (a.out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in data),encoding='utf-8')
    dump('predictions.jsonl',rows);dump('decisions.jsonl',decisions)
    base={r['audio_id']:r for r in rows if r['arm']=='primary_dense'}
    summary=[]
    for arm in ARMS:
        for c in ('all','clean-original','noisy-light','noisy-hard'):
            rr=[r for r in rows if r['arm']==arm and (c=='all' or c==r['condition']) and r['answerable']]
            summary.append(dict(arm=arm,condition=c,n=len(rr),**{k:statistics.mean(r[k] for r in rr) for k in ('hit_at_5','recall_at_5','mrr_at_5')},rescued=sum(r['hit_at_5']>base[r['audio_id']]['hit_at_5'] for r in rr),lost=sum(r['hit_at_5']<base[r['audio_id']]['hit_at_5'] for r in rr)))
    with (a.out/'summary.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    (a.out/'run_manifest.json').write_text(json.dumps({'scope':'historical validation only; provisional labels','inputs_sha256':{str(p):sha(p) for p in (a.questions,a.audio,a.primary,a.alternate,a.config,chunks_path,*manifests)},'rag':ready,'methods':list(ARMS),'gate':{'primary_logprob_max':-.25,'alternate_advantage_min':.15},'weights':[1,.5,.25],'protect_top':2,'depth':20,'rrf_constant':60,'disagreements':sum(x['disagreement'] for x in decisions),'gate_count':sum(x['gate'] for x in decisions),'note':'Offline cached evaluation, not live latency; two ASR hypotheses already generated. Gold used only in metric calculation.'},ensure_ascii=False,indent=2)+'\n')
    print('PASS: P2.1 paired validation',len(rows),'predictions')

if __name__=='__main__':main()
