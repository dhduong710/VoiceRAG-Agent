"""P3.1: fixed-protocol CPU query adapter; historical validation only."""
import argparse,csv,json,random,statistics
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from retrieval_validation import read_jsonl,unique,sha,metrics
from adapter_core import variants,fit,SEEDS,EPOCHS,BATCH,LR,TEMPERATURE,ANCHOR

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('questions','audio','primary','config','prior','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error('Use a new output directory')
    from voicerag.rag.config import load_settings
    from voicerag.rag.service import RAGService
    s=load_settings(a.config)
    if s.min_score is not None:raise ValueError('Expected original unthresholded dense index')
    prior_manifest=json.loads((a.prior/'run_manifest.json').read_text())
    hashes=prior_manifest['inputs_sha256']
    for path in (a.questions,a.audio,a.primary,a.config):
        if hashes.get(str(path))!=sha(path):raise ValueError(f'Prior input mismatch: {path}')
    chunks_path=s.corpus_dir/'corpus/chunks.jsonl'
    # The original run recorded an absolute corpus path on the training host.
    suffix = '/corpus/chunks.jsonl'
    expected = [v for k, v in hashes.items() if k.replace('\\', '/').endswith(suffix)]
    if expected != [sha(chunks_path)]:
        raise ValueError('Prior corpus mismatch')
    # Discard all non-train/validation records; do not consume test labels.
    qs=unique([q for q in read_jsonl(a.questions) if q['split'] in ('train','validation')],'question_id')
    train=[q for q in qs.values() if q['split']=='train']
    val={q['question_id']:q for q in qs.values() if q['split']=='validation'}
    if len(train)!=100 or len(val)!=40:raise ValueError('Unexpected train/validation split')
    if {q['question_text'].strip().casefold() for q in train}&{q['question_text'].strip().casefold() for q in val.values()}:
        raise ValueError('Exact normalized question overlap')
    with a.audio.open(encoding='utf-8-sig',newline='') as f:aud=unique(list(csv.DictReader(f)),'audio_id')
    asr=unique(read_jsonl(a.primary),'audio_id')
    if len(aud)!=240 or set(aud)!=set(asr) or any(r['split']!='validation' for r in aud.values()):raise ValueError('Validation audio coverage')
    for qid in val:
        if Counter(r['condition'] for r in aud.values() if r['question_id']==qid)!={'clean-original':2,'noisy-light':2,'noisy-hard':2}:raise ValueError('Incomplete paired audio')
    for aid,r in aud.items():
        o=asr[aid]
        if any(r[k]!=o[k] for k in ('question_id','split','condition')) or r['reference_transcript']!=val[r['question_id']]['question_text']:
            raise ValueError('ASR / question mismatch')
    torch.set_num_threads(s.threads)
    rag=RAGService(s);ready=rag.readiness();retriever=rag._load()
    idx,enc=retriever.index,retriever.encoder
    if ready['index_id']!=prior_manifest['rag']['index_id']:raise ValueError('Index changed')
    ids={r['chunk_id']:i for i,r in enumerate(idx.rows)}
    def gold(q):
        g=q.get('proposed_gold_chunk_ids',q.get('gold_chunk_ids'))
        if not isinstance(g,list) or bool(g)!=q['answerable'] or len(set(g))!=len(g) or not set(g)<=ids.keys():raise ValueError('Invalid gold evidence')
        if q.get('proposed_source_version',q.get('source_version'))!=s.corpus_id:raise ValueError('Corpus identity mismatch')
        return g
    for q in qs.values():gold(q)
    train=sorted((q for q in train if q['answerable']),key=lambda q:q['question_id'])
    if len(train)<30:raise ValueError('Too few labeled train queries')
    passages=torch.from_numpy(np.ascontiguousarray(idx.index.reconstruct_n(0,len(ids)),dtype=np.float32))
    records=[];rng=random.Random(2025)
    for q in train:
        for j,t in enumerate([q['question_text'],*variants(q['question_text'],rng)]):
            records.append(dict(question_id=q['question_id'],clean=q['question_text'],query=t,variant=j))
    train_by_id={q['question_id']:q for q in train}
    positive=torch.zeros((len(records),len(ids)),dtype=torch.float32)
    for i,r in enumerate(records):
        positive[i,[ids[g] for g in gold(train_by_id[r['question_id']])]]=1
    texts=list(dict.fromkeys(t for r in records for t in (r['clean'],r['query'])))
    arr=enc.encode_queries(texts)
    vecs={t:v for t,v in zip(texts,arr)}
    xclean=torch.from_numpy(np.stack([vecs[r['clean']] for r in records]))
    xnoisy=torch.from_numpy(np.stack([vecs[r['query']] for r in records]))
    # Train all fixed seeds BEFORE validation inference; no model or epoch selection.
    models={};losses=[]
    for seed in SEEDS:
        for name,x in [('clean_adapter',xclean),('noisy_adapter',xnoisy)]:
            arm=f'{name}_s{seed}'
            model,h=fit(x,passages,positive,seed)
            models[arm]=model
            losses.extend(dict(arm=arm,epoch=i+1,loss=v) for i,v in enumerate(h))
            print(arm,'final loss',h[-1],flush=True)
    prior_rows={(r['arm'],r['audio_id']):r for r in read_jsonl(a.prior/'predictions.jsonl') if r['arm'] in ('primary_dense','clean_dense','alias_v2_dense')}
    if len(prior_rows)!=720:raise ValueError('Missing prior predictions')
    cache={};rows=[]
    def query_ranks(text):
        if not text.strip():return {arm:[] for arm in ('dense',*models)}
        if text not in cache:
            v=enc.encode_queries([text]); rr={'dense':[r['chunk_id'] for _,r in idx.search(v,5)]}
            with torch.inference_mode():
                for arm,model in models.items():
                    vv=model(torch.from_numpy(v)).numpy().astype(np.float32)
                    rr[arm]=[r['chunk_id'] for _,r in idx.search(vv,5)]
            cache[text]=rr
        return cache[text]
    for aid,r in aud.items():
        q=val[r['question_id']];g=set(gold(q));o=asr[aid]
        clean=query_ranks(q['question_text']);raw=query_ranks(o['transcript'] if o['status']=='ok' else '')
        ranks={'clean_dense':clean['dense'],'primary_dense':raw['dense'],
               'alias_v2_dense':prior_rows['alias_v2_dense',aid]['ranked_chunk_ids']}
        for arm in ('clean_dense','primary_dense'):
            if ranks[arm]!=prior_rows[arm,aid]['ranked_chunk_ids']:raise ValueError('Baseline ranking differs from P2.2')
        ranks.update({arm:raw[arm] for arm in models})
        # Check damage to clean input, not just gains on noisy transcripts.
        ranks.update({f'{arm}_clean_input':clean[arm] for arm in models})
        for arm,rank in ranks.items():
            rows.append(dict(arm=arm,question_id=r['question_id'],audio_id=aid,condition=r['condition'],answerable=q['answerable'],ranked_chunk_ids=rank,**metrics(g,rank)))
    arms=list(dict.fromkeys(r['arm'] for r in rows))
    baseline={r['audio_id']:r for r in rows if r['arm']=='primary_dense'}
    cleanbase={r['audio_id']:r for r in rows if r['arm']=='clean_dense'}
    summary=[]
    for arm in arms:
        ref=cleanbase if arm.endswith('_clean_input') else baseline
        for condition in ('all','clean-original','noisy-light','noisy-hard'):
            rr=[r for r in rows if r['arm']==arm and r['answerable'] and (condition=='all' or r['condition']==condition)]
            summary.append(dict(arm=arm,condition=condition,n=len(rr),**{k:statistics.mean(r[k] for r in rr) for k in ('hit_at_5','recall_at_5','mrr_at_5')},rescued=sum(r['hit_at_5']>ref[r['audio_id']]['hit_at_5'] for r in rr),lost=sum(r['hit_at_5']<ref[r['audio_id']]['hit_at_5'] for r in rr)))
    a.out.mkdir(parents=True)
    def dump(name,rs):
        (a.out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),encoding='utf-8')
    def write_csv(name,rs):
        with (a.out/name).open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    dump('predictions.jsonl',rows);dump('train_variants.jsonl',records)
    write_csv('summary.csv',summary);write_csv('training_loss.csv',losses)
    for arm,m in models.items():torch.save(m.state_dict(),a.out/f'{arm}.pt')
    paths=[a.questions,a.audio,a.primary,a.config,chunks_path,a.prior/'run_manifest.json',a.prior/'predictions.jsonl',Path(__file__),Path(__file__).with_name('adapter_core.py')]
    (a.out/'run_manifest.json').write_text(json.dumps(dict(status='complete',scope='historical validation only; candidate gold; no test claims',inputs_sha256={str(p):sha(p) for p in paths},rag=ready,train_answerable=len(train),train_rows=len(records),distinct_train_queries=len(texts),variants_changed=sum(r['query']!=r['clean'] for r in records),validation_audio=len(aud),predictions=len(rows),seeds=SEEDS,epochs=EPOCHS,batch=BATCH,lr=LR,temperature=TEMPERATURE,anchor=ANCHOR,augmentation_seed=2025,trainable_params=sum(p.numel() for p in next(iter(models.values())).parameters()),negatives='all non-gold indexed passages, weak negatives; may include unlabeled evidence',noise='synthetic text proxies only; no train ASR audio',checkpoint_sha256={p.name:sha(p) for p in a.out.glob('*.pt')},torch_version=torch.__version__),ensure_ascii=False,indent=2)+'\n')
    print('PASS: P3.1',len(rows),'predictions')
if __name__=='__main__':main()
