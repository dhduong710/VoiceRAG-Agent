"""Frozen candidate test; not the repository's official evaluation lock."""
import argparse, csv, hashlib, json, shutil, statistics, sys
from collections import Counter
from pathlib import Path
from benchmark_human_retrieval_v2 import evaluate, index, jsonl, csvrows, sha
HERE=Path(__file__).resolve().parent
LOCK=HERE/'candidate_test_lock.json'
def require(ok,msg):
    if not ok: raise ValueError(msg)
def write_json(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def write_csv(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def check(p,h): require(sha(p)==h,f'SHA mismatch: {p}')
def frozen(a,L):
    check(a.questions,L['inputs']['questions']);check(a.config,L['inputs']['config']);check(a.validation/'report.json',L['validation_report_sha256']);check(a.validation/'predictions.jsonl',L['validation_predictions_sha256']);check(HERE/'query_repair_v2.py',L['inputs']['repair_source']);check(HERE/'benchmark_human_retrieval_v2.py',L['inputs']['runner']);check(Path('scripts/prepare_audio.py'),L['noise_code_sha256'])
    import voicerag.llm.query_repair as v1
    check(Path(v1.__file__),L['inputs']['repair_v1_source'])
    return index([q for q in jsonl(a.questions) if q['split']=='test'],'question_id')
def prepare(a,L,qas):
    require(not a.prepared.exists(),'Prepared directory already exists; use a fresh path')
    source=a.source/'asr_manifest.csv';check(source,L['original_test_manifest_sha256']);rows=csvrows(source);clean=[r for r in rows if r['condition']=='clean-original'];require(len(clean)==120 and len(qas)==60,'Unexpected test coverage')
    sys.path.insert(0,str(Path('scripts').resolve()));from prepare_audio import read_wav,write_wav,add_noise
    for r in clean: check(a.source/r['relative_path'],L['raw_sha256'][r['audio_id']]);require(r['reference_transcript']==qas[r['question_id']]['question_text'],'Reference mismatch')
    a.prepared.mkdir(parents=True);out=[]
    for i,r in enumerate(sorted(clean,key=lambda r:r['audio_id'])):
        rel=r['relative_path'];dst=a.prepared/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(a.source/rel,dst);pcm=read_wav(dst);out.append(r)
        for j,snr in enumerate((20,10)):
            seed=100000+i*2+j;noisy,measured,gain=add_noise(pcm,snr,seed);require(abs(measured-snr)<=.2,'Noise SNR mismatch');aid=r['audio_id']+f'_noise{snr}';rel=f'augmented/{aid}.wav';write_wav(a.prepared/rel,noisy);out.append(dict(r,audio_id=aid,relative_path=rel,condition='noisy-light' if snr==20 else 'noisy-hard',source_audio_id=r['audio_id'],snr_db=snr,measured_snr_db=round(measured,4),noise_seed=seed,augmentation_version='white_noise_v1',gain=round(gain,8)))
    manifest=a.prepared/'asr_manifest.csv';write_csv(manifest,out);write_json(a.prepared/'receipt.json',dict(lock_sha256=sha(LOCK),manifest_sha256=sha(manifest),wav_sha256={r['audio_id']:sha(a.prepared/r['relative_path']) for r in out}));verify(a,L,qas);print('PASS: 360 test WAV; seeds 100000–100239; frozen candidate protocol')
def verify(a,L,qas):
    p=a.prepared/'asr_manifest.csv';receipt=json.loads((a.prepared/'receipt.json').read_text());require(receipt['lock_sha256']==sha(LOCK),'Lock mismatch');check(p,receipt['manifest_sha256']);rows=csvrows(p);aud=index(rows,'audio_id');require(len(qas)==60 and len(aud)==360 and set(aud)==set(receipt['wav_sha256']),'Test coverage mismatch');seeds=[]
    for aid,r in aud.items():
        require(r['split']=='test' and r['speaker_code']=='S001' and r['reference_transcript']==qas[r['question_id']]['question_text'],'Test metadata mismatch');check(a.prepared/r['relative_path'],receipt['wav_sha256'][aid]);
        if r['condition']=='clean-original': check(a.prepared/r['relative_path'],L['raw_sha256'][aid])
        else:
            base=aud[r['source_audio_id']];require(base['condition']=='clean-original' and base['question_id']==r['question_id'],'Noise pairing mismatch');seeds.append(int(r['noise_seed']))
    require(sorted(seeds)==list(range(100000,100240)),'Noise seeds mismatch')
    for q in qas: require(Counter(r['condition'] for r in rows if r['question_id']==q)=={'clean-original':2,'noisy-light':2,'noisy-hard':2},'Question coverage mismatch')
    return p,rows,aud

def score(a,L,qas):
    require(a.asr is not None and a.out is not None and not a.out.exists(),'Fresh output and ASR directory required');p,rows,aud=verify(a,L,qas);m=json.loads((a.asr/'run_manifest.json').read_text());require(m['input_manifest_sha256']==sha(p) and m['split']=='test' and m['samples']==360 and m['config']==L['asr_config'] and m['packages']==L['asr_packages'],'ASR manifest/config mismatch');outputs=index(jsonl(a.asr/'asr_outputs.jsonl'),'audio_id');require(set(outputs)==set(aud),'ASR coverage mismatch')
    for aid,r in aud.items():
        o=outputs[aid];require(all(o.get(k)==r[k] for k in ('question_id','split','condition')) and o.get('source_audio_id')==(r['source_audio_id'] or None) and o['model_id']=='small' and o['checkpoint_version']==L['asr_config']['revision'] and isinstance(o['transcript'],str),'ASR metadata mismatch')
    from voicerag.rag.config import load_settings
    from voicerag.rag.service import RAGService
    from query_repair_v2 import repair_detailed
    settings=load_settings(a.config);chunks=index(jsonl(settings.corpus_dir/'corpus/chunks.jsonl'),'chunk_id');require(settings.min_score is None,'Threshold changed')
    for q in qas.values(): require(q['proposed_source_version']==settings.corpus_id and bool(q['proposed_gold_chunk_ids'])==q['answerable'] and set(q['proposed_gold_chunk_ids'])<=set(chunks),'Evidence mismatch')
    rag=RAGService(settings);ready=rag.readiness();require(ready['index_id']==L['index_id'] and ready['embedding']['snapshot_sha256']==L['embedding_hashes'],'Index/model mismatch');print('Evaluating locked B0/B1/B2 on 360 test audio conditions',flush=True);pred=evaluate(qas,rows,outputs,rag.retrieve,repair_detailed);require(len(pred)==1080,'Prediction count mismatch');summary=[]
    for b in ('B0','B1','B2'):
        for c in ('all','clean-original','noisy-light','noisy-hard'):
            g=[r for r in pred if r['baseline']==b and (c=='all' or r['condition']==c)];s=[r for r in g if r['answerable']];summary.append(dict(baseline=b,condition=c,n=len(g),answerable_n=len(s),**{k:statistics.mean(r[k] for r in s) if s else None for k in ('hit_at_5','recall_at_5','mrr_at_5')}))
    a.out.mkdir(parents=True);write_csv(a.out/'summary.csv',summary);(a.out/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in pred),encoding='utf-8');write_json(a.out/'report.json',dict(scope='held_out_question_test_single_speaker_provisional_evidence',method_id=L['method_id'],lock_sha256=sha(LOCK),questions=len(qas),audio=len(rows),rows=len(pred),repair_decisions=dict(Counter(r['repair_decision'] for r in pred if r['baseline']=='B2')),rag=ready,asr_manifest_sha256=sha(a.asr/'run_manifest.json'),asr_outputs_sha256=sha(a.asr/'asr_outputs.jsonl'),prepared_receipt_sha256=sha(a.prepared/'receipt.json'),limitations=L['limitations']));print('PASS: 1080 predictions saved')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','verify','score']);p.add_argument('--questions',type=Path,default=Path('runtime/tv4_step6c/reviewer_private/questions_candidate.jsonl'));p.add_argument('--config',type=Path,default=Path('configs/rag.yaml'));p.add_argument('--validation',type=Path,default=Path('artifacts/runs/tv4_retrieval_human_validation_v2'));p.add_argument('--source',type=Path,default=Path('runtime/tv4_human/test'));p.add_argument('--prepared',type=Path,default=Path('runtime/tv4_human_test_frozen'));p.add_argument('--asr',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();L=json.loads(LOCK.read_text());qas=frozen(a,L);require(len(qas)==60,'Unexpected test QA count')
    if a.mode=='prepare':prepare(a,L,qas)
    elif a.mode=='verify':verify(a,L,qas);print('PASS: frozen test inputs')
    else:score(a,L,qas)
if __name__=='__main__':main()
