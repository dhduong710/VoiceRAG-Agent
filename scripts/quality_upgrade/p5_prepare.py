"""Prepare and lock fresh human recordings. Run from repository root."""
import argparse,csv,hashlib,json,subprocess,shutil,wave,tempfile
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]; BASE=ROOT/'runtime/quality_p5'; DATA=BASE/'dataset'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def load():
    lock=json.loads((DATA/'dataset_lock.json').read_text())
    for name,h in lock['dataset_files'].items():require(sha(DATA/name)==h,f'Dataset changed: {name}')
    for name,h in lock['source_files'].items():require(sha(ROOT/name)==h,f'Historical input changed: {name}')
    require(sha(ROOT/'artifacts/indexes/corpus_v1-m3-v1/index.faiss')==lock['index_sha256'],'FAISS index changed')
    qs={q['question_id']:q for q in map(json.loads,(DATA/'questions.jsonl').read_text().splitlines())}
    with (DATA/'recording_plan.csv').open(encoding='utf-8-sig',newline='') as f:plan=list(csv.DictReader(f))
    require(len(qs)==42 and len(plan)==84 and len({r['audio_id'] for r in plan})==84,'Invalid coverage')
    return lock,qs,plan

def write_wav(p,x):
    import numpy as np
    with wave.open(str(p),'wb') as f:f.setparams((1,2,16000,0,'NONE','not compressed'));f.writeframes(np.rint(np.clip(x,-1,32767/32768)*32768).astype('<i2').tobytes())

def read_wav(p):
    import numpy as np
    with wave.open(str(p),'rb') as f:
        require((f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getcomptype())==(1,2,16000,'NONE'),f'Invalid WAV format {p}')
        x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('float64')/32768
    require(0.8<=len(x)/16000<=90 and np.sqrt(np.mean(x*x))>0.001 and np.max(np.abs(x))>0.01,f'Quiet or invalid duration: {p}')
    require(np.mean(np.abs(x)>=32767/32768)<0.01,f'Clipping >=1%: {p}')
    return x

def add_noise(x,snr,key):
    import numpy as np
    rng=np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16],16)); n=rng.normal(size=len(x)); n-=n.mean();n*=np.sqrt(np.mean(x*x)/np.mean(n*n))*10**(-snr/20)
    y=x+n; gain=min(1,0.98/max(np.max(np.abs(y)),1e-12)); return y*gain, float(10*np.log10(np.sum(x*x)/np.sum(n*n))),float(gain)

def prepare():
    import numpy as np
    lock,qs,plan=load(); dest=BASE/'audio';require(not dest.exists(),'audio already exists: do not overwrite locked recordings')
    incoming=BASE/'incoming'; require(incoming.is_dir(),'Record audio first'); missing=[]; src={}
    for r in plan:
        files=[p for p in incoming.glob(r['audio_id']+'.*') if p.suffix.lower() in ('.wav','.webm','.m4a','.ogg','.mp3','.mp4') and p.is_file()]
        if len(files)!=1:missing.append((r['audio_id'],len(files)))
        else:src[r['audio_id']]=files[0]
    require(not missing,f'Missing or ambiguous recording(s): {missing}');require(len({sha(p) for p in src.values()})==84,'Duplicate raw audio bytes')
    require(shutil.which('ffmpeg') is not None,'Install ffmpeg first')
    with tempfile.TemporaryDirectory(dir=BASE,prefix='.prepare-') as temp:
        stage=Path(temp)/'audio';(stage/'raw').mkdir(parents=True);(stage/'augmented').mkdir(); rows=[]; audit=[]
        for r in plan:
            aid=r['audio_id']; q=qs[r['question_id']]; p=stage/'raw'/f'{aid}.wav'
            subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-i',str(src[aid]),'-ac','1','-ar','16000','-c:a','pcm_s16le',str(p)],check=True)
            x=read_wav(p);common=dict(question_id=r['question_id'],speaker_code=r['speaker_code'],split='test',reference_transcript=q['question_text'],expected_terms=json.dumps(q['expected_terms'],ensure_ascii=False),category=q['category'])
            rows.append(dict(audio_id=aid,relative_path=f'raw/{aid}.wav',source_audio_id='',condition='clean-original',**common));audit.append(dict(audio_id=aid,source_sha256=sha(src[aid]),duration_s=len(x)/16000,rms=float(np.sqrt(np.mean(x*x))),snr_db=None,gain=1.0))
            if q['expected_route']=='document':
                for snr,cond in [(20,'noisy-light'),(10,'noisy-hard')]:
                    nid=f'{aid}_noise{snr}'; y,actual,gain=add_noise(x,snr,nid);write_wav(stage/'augmented'/f'{nid}.wav',y);rows.append(dict(audio_id=nid,relative_path=f'augmented/{nid}.wav',source_audio_id=aid,condition=cond,**common));audit.append(dict(audio_id=nid,source_sha256=sha(p),duration_s=len(x)/16000,rms=float(np.sqrt(np.mean(y*y))),snr_db=actual,gain=gain))
        require(len(rows)==204,'Expected 204 conditions');require(Counter(r['condition'] for r in rows)=={'clean-original':84,'noisy-light':60,'noisy-hard':60},'Invalid condition counts')
        with (stage/'asr_manifest.csv').open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        (stage/'audio_audit.json').write_text(json.dumps(audit,indent=2)+'\n'); receipt=dict(dataset_lock_sha256=sha(DATA/'dataset_lock.json'),manifest_sha256=sha(stage/'asr_manifest.csv'),audio_sha256={r['audio_id']:sha(stage/r['relative_path']) for r in rows},audit_sha256=sha(stage/'audio_audit.json'),speaker_status='self-reported, not independently verified',noise='deterministic white Gaussian noise, measured over full recording; pre-quantization SNR');(stage/'audio_lock.json').write_text(json.dumps(receipt,indent=2)+'\n');stage.rename(dest)
    print('PASS: 84 clean + 120 noise = 204 conditions. Recording identity and spoken fidelity not independently verified.')

def locked_audio():
    lock,qs,plan=load(); a=BASE/'audio'; receipt=json.loads((a/'audio_lock.json').read_text()); require(receipt['dataset_lock_sha256']==sha(DATA/'dataset_lock.json'),'Wrong dataset lock'); require(receipt['manifest_sha256']==sha(a/'asr_manifest.csv') and receipt['audit_sha256']==sha(a/'audio_audit.json'),'Audio metadata changed')
    with (a/'asr_manifest.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    require(len(rows)==len({r['audio_id'] for r in rows})==204 and set(receipt['audio_sha256'])=={r['audio_id'] for r in rows},'Bad audio coverage')
    for r in rows:require(receipt['audio_sha256'][r['audio_id']]==sha(a/r['relative_path']),'Audio changed: '+r['audio_id']);require(qs[r['question_id']]['question_text']==r['reference_transcript'],'Reference changed')
    return qs,rows,receipt

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['check','prepare','verify']);a=p.parse_args()
    if a.mode=='check':load();print('PASS: 42 questions, 84 planned recordings, corpus and index hashes verified')
    elif a.mode=='prepare':prepare()
    else:locked_audio();print('PASS: locked 204 audio conditions')
