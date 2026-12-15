"""Run fixed P5 ASR arms then dense retrieval; no tuning or QA generation."""
import argparse,csv,json,statistics,subprocess,sys
from pathlib import Path
from collections import Counter
from p5_prepare import ROOT,BASE,DATA,sha,require,locked_audio,load
ARMS={'small':'configs/asr_small_interactive_cuda.yaml','turbo':'configs/quality_upgrade/asr_turbo.yaml','turbo_hotwords':'configs/quality_upgrade/asr_turbo_hotwords.yaml'}
def jsonl(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def csv_out(p,rows):
    with p.open('x',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);a=p.parse_args();qs,audio,receipt=locked_audio();lock,_,_=load();out=a.out;out.mkdir(parents=True,exist_ok=False)
    manifest=BASE/'audio/asr_manifest.csv'
    (out/'run_manifest.json').write_text(json.dumps(dict(protocol='P5 candidate fixed ASR/dense replay',dataset_sha256=sha(DATA/'dataset_lock.json'),audio_lock_sha256=sha(BASE/'audio/audio_lock.json'),manifest_sha256=sha(manifest),index_id=lock['index_id'],config_sha256={v:sha(ROOT/v) for v in [*ARMS.values(),'configs/rag.yaml']},counts=dict(audio=204,asr_arms=3),note='Fresh audio benchmark, not VAD/E2E; gold provisional, no selection on these data.'),indent=2)+'\n')
    for arm,config in ARMS.items():
        subprocess.run([sys.executable,str(ROOT/'scripts/benchmark_asr.py'),'--manifest',str(manifest),'--split','test','--config',str(ROOT/config),'--out-dir',str(out/arm)],check=True,cwd=ROOT)
    locked_audio()
    sys.path.insert(0,str(ROOT/'scripts'))
    from benchmark_asr import read_manifest,score
    from voicerag.rag.config import load_settings
    from voicerag.rag.service import RAGService
    rag=RAGService(load_settings(ROOT/'configs/rag.yaml'));ready=rag.readiness();require(ready['index_id']==lock['index_id'],'Index identity changed')
    samples=read_manifest(manifest,'test');sm={s.audio_id:s for s in samples}; outputs={};asr_summary=[]
    for arm in ARMS:
        rows=jsonl(out/arm/'asr_outputs.jsonl');by={r['audio_id']:r for r in rows};require(len(rows)==len(by)==204 and set(by)==set(sm),f'{arm}: coverage mismatch');require(not any(r['status']=='BAD_AUDIO' for r in rows),'Bad audio: invalid benchmark')
        run=json.loads((out/arm/'run_manifest.json').read_text());require(run['input_manifest_sha256']==sha(manifest),'ASR provenance mismatch');outputs[arm]=by
        for domain in ('document','general'):
            ids=[r['audio_id'] for r in audio if qs[r['question_id']]['expected_route']==domain]; reports,_=score([sm[i] for i in ids],[by[i] for i in ids]);asr_summary.extend(dict(arm=arm,domain=domain,**r) for r in reports)
    csv_out(out/'asr_summary.csv',asr_summary)
    cache={}; rr=[]
    for r in audio:
        q=qs[r['question_id']]
        if q['expected_route']!='document':continue
        gold=set(q['gold_chunk_ids']);aid=r['audio_id']
        for arm,query in [('clean',q['question_text'])]+[(arm,outputs[arm][aid]['transcript'] if outputs[arm][aid]['status']=='ok' else '') for arm in ARMS]:
            if query not in cache:cache[query]=[x.chunk_id for x in rag.retrieve(query,5)] if query.strip() else []
            rank=cache[query];hits=[i for i,x in enumerate(rank,1) if x in gold]
            rr.append(dict(arm=arm,question_id=q['question_id'],audio_id=aid,speaker_code=r['speaker_code'],condition=r['condition'],answerable=q['answerable'],query=query,ranked_chunk_ids=rank,hit_at_5=int(bool(hits)) if gold else None,recall_at_5=len(hits)/len(gold) if gold else None,mrr_at_5=(1/hits[0] if hits else 0) if gold else None))
    (out/'retrieval_predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rr));summary=[]
    for arm in ['clean',*ARMS]:
        for cond in ['all','clean-original','noisy-light','noisy-hard']:
            group=[r for r in rr if r['arm']==arm and r['answerable'] and (cond=='all' or cond==r['condition'])];summary.append(dict(arm=arm,condition=cond,n=len(group),n_questions=len({r['question_id'] for r in group}),**{k:statistics.mean(r[k] for r in group) for k in ('hit_at_5','recall_at_5','mrr_at_5')}))
    csv_out(out/'retrieval_summary.csv',summary);(out/'rag_readiness.json').write_text(json.dumps(ready,indent=2)+'\n');print('PASS: 612 ASR predictions, 720 fixed-route retrieval predictions. No QA claim.')
if __name__=='__main__':main()
