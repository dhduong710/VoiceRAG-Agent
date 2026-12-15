"""Development-only retrieval comparison: clean, raw, historical repair, char fusion.
No inference receives gold labels; no historical receipts are altered.
"""
import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/research_replay'))
from query_repair_v2 import repair_detailed
from voicerag.rag.robust_retrieval import CharIndex, fuse


def read_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]

def unique(rows,key):
    result={}
    for row in rows:
        k=row[key]
        if not k or k in result:raise ValueError(f'Duplicate or empty {key}: {k}')
        result[k]=row
    return result

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def metrics(gold,ranking):
    hits=[i for i,c in enumerate(ranking,1) if c in gold]
    return dict(hit_at_5=int(bool(hits)),recall_at_5=len(hits)/len(gold),mrr_at_5=1/hits[0] if hits else 0) if gold else dict(hit_at_5=None,recall_at_5=None,mrr_at_5=None)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--questions',type=Path,required=True);p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--asr',type=Path,required=True,help='asr_outputs.jsonl from one validation arm')
    p.add_argument('--config',type=Path,default=ROOT/'configs/rag.yaml');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error('Choose a new output directory')
    from voicerag.rag.config import load_settings
    from voicerag.rag.service import RAGService
    s=load_settings(a.config)
    if s.min_score is not None:raise ValueError('Expected uncalibrated original dense index')
    chunks_path=s.corpus_dir/'corpus/chunks.jsonl'
    chunks=unique(read_jsonl(chunks_path),'chunk_id')
    qas=unique([q for q in read_jsonl(a.questions) if q['split']=='validation'],'question_id')
    with a.audio.open(encoding='utf-8-sig',newline='') as f:aud=unique([r for r in csv.DictReader(f) if r['split']=='validation'],'audio_id')
    outputs=unique(read_jsonl(a.asr),'audio_id')
    run_manifest=a.asr.parent/'run_manifest.json'; r=json.loads(run_manifest.read_text())
    if r['split']!='validation' or r['input_manifest_sha256']!=sha(a.audio) or set(aud)!=set(outputs) or len(aud)!=240 or len(qas)!=40:raise ValueError('Validation input provenance or coverage mismatch')
    for q in qas.values():
        gold=q.get('proposed_gold_chunk_ids',q.get('gold_chunk_ids'))
        if not isinstance(gold,list) or bool(gold)!=q['answerable'] or not set(gold)<=chunks.keys():raise ValueError('Invalid evidence')
        if q.get('proposed_source_version',q.get('source_version'))!=s.corpus_id:raise ValueError('Corpus identity mismatch')
    from collections import Counter
    if any(Counter(x['condition'] for x in aud.values() if x['question_id']==qid)!= {'clean-original':2,'noisy-light':2,'noisy-hard':2} for qid in qas):raise ValueError('Incomplete paired validation')
    for aid,x in aud.items():
        o=outputs[aid]
        if any(o[k]!=x[k] for k in ('question_id','split','condition')) or o.get('source_audio_id')!=(x.get('source_audio_id') or None) or x['reference_transcript']!=qas[x['question_id']]['question_text']:raise ValueError('Mismatched ASR/audio/question metadata')
    rag=RAGService(s);ready=rag.readiness();lex=CharIndex(chunks.values());cache={};rows=[]
    def ranks(query,method):
        if not query.strip():return [],0.
        key=(query,method)
        if key not in cache:
            start=perf_counter()
            if method=='char':rank=lex.rank(query,5)
            elif method=='fusion':rank=fuse([p.chunk_id for p in rag.retrieve(query,20)],lex.rank(query,20))
            else:rank=[p.chunk_id for p in rag.retrieve(query,5)]
            cache[key]=(rank,(perf_counter()-start)*1000)
        return cache[key]
    for aid,x in aud.items():
        q=qas[x['question_id']];o=outputs[aid];raw=o['transcript'] if o['status']=='ok' else ''
        repaired=repair_detailed(raw,[]).prepared.query if raw.strip() else ''
        gold=set(q.get('proposed_gold_chunk_ids',q.get('gold_chunk_ids')))
        for arm,query,method in [('clean_dense',q['question_text'],'dense'),('raw_dense',raw,'dense'),('alias_v2_dense',repaired,'dense'),('raw_char',raw,'char'),('raw_fusion',raw,'fusion')]:
            rank,ms=ranks(query,method)
            rows.append(dict(arm=arm,question_id=x['question_id'],audio_id=aid,condition=x['condition'],answerable=q['answerable'],asr_status=o['status'],ranked_chunk_ids=rank,uncached_ms=ms,**metrics(gold,rank)))
    a.out.mkdir(parents=True)
    (a.out/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    summary=[]
    for arm in dict.fromkeys(r['arm'] for r in rows):
        for c in ('all','clean-original','noisy-light','noisy-hard'):
            rr=[r for r in rows if r['arm']==arm and (c=='all' or c==r['condition']) and r['answerable']]
            summary.append(dict(arm=arm,condition=c,n=len(rr),**{k:statistics.mean(r[k] for r in rr) if rr else None for k in ('hit_at_5','recall_at_5','mrr_at_5')}))
    with (a.out/'summary.csv').open('x',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    (a.out/'run_manifest.json').write_text(json.dumps({'scope':'development validation, historical questions; provisional labels if supplied','inputs_sha256':{str(p):sha(p) for p in (a.questions,a.audio,a.asr,a.config,chunks_path,run_manifest)},'rag':ready,'method':{'char_ngrams':[3,4],'fusion_depth':20,'rrf_constant':60},'note':'timings are cached first-query measurements, not latency benchmark'},ensure_ascii=False,indent=2)+'\n')
    print('PASS: retrieval validation; no test claims')
if __name__=='__main__':main()
