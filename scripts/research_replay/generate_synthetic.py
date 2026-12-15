"""Offline synthetic speech; not human recordings. Requires espeak, numpy, scipy.
Run from repo root with --plans pointing at Step6C recording_private.
Uses the repository's original augmentation functions, distinct seeds per split.
"""
import argparse,csv,json,hashlib,subprocess,tempfile,wave,math,sys
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
PROFILES={'S001':('vi+m2',155,45),'S002':('vi-sgn+f2',165,55),'S003':('vi-hue+m3',160,50),'S004':('vi+f3',150,60)}
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plans',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--repo',type=Path,default=Path('.'));a=p.parse_args();sys.path.insert(0,str(a.repo.resolve()/'scripts'));from prepare_audio import add_noise,write_wav,read_wav
 a.out.mkdir(parents=True,exist_ok=False)
 version=subprocess.check_output(['espeak','--version'],text=True).strip()
 for split,n,offset in [('validation',80,0),('test',120,100000)]:
  files=sorted((a.plans/split).glob('S*.csv'));plan=[r for f in files for r in read(f)];assert len(plan)==n and len({r['audio_id'] for r in plan})==n
  root=a.out/split;root.mkdir();rows=[];provenance=[]
  for i,r in enumerate(plan):
   assert r['split']==split and r['reference_transcript'].strip() and Path(r['relative_path']).parts==('raw',r['audio_id']+'.wav')
   voice,speed,pitch=PROFILES[r['speaker_code']];txt=r['reference_transcript'];dest=root/r['relative_path']
   with tempfile.TemporaryDirectory() as tmp:
    raw=Path(tmp)/'s.wav';subprocess.run(['espeak','-b','1','-v',voice,'-s',str(speed),'-p',str(pitch),'-w',str(raw),'--stdin'],input=txt.encode(),check=True,stdout=subprocess.DEVNULL)
    with wave.open(str(raw),'rb') as f:
     assert f.getnchannels()==1 and f.getsampwidth()==2
     sr=f.getframerate();pcm=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float64)
   g=math.gcd(sr,16000);pcm=resample_poly(pcm,16000//g,sr//g);peak=np.max(np.abs(pcm));assert peak>0
   pcm=np.rint(pcm*(min(1.0,28000/peak))).astype('<i2');write_wav(dest,pcm);read_wav(dest)
   common=dict(question_id=r['question_id'],speaker_code=r['speaker_code'],split=split,duration_s=round(len(pcm)/16000,4),sr_hz=16000,reference_transcript=txt,expected_terms='[]',audio_origin='synthetic_tts',tts_engine='espeak',tts_voice=voice,tts_speed_wpm=speed,tts_pitch=pitch)
   for j,snr in enumerate([None,20,10]):
    aid=r['audio_id'];rel=r['relative_path'];parent='';seed='';measured='';gain=1.;condition='clean-original';aug=''
    if snr is not None:
     seed=2026+offset+2*i+j-1;noise,measured,gain=add_noise(pcm,snr,seed);assert abs(measured-snr)<=.2
     parent=aid;aid+=f'_noise{snr}';rel=f'augmented/{aid}.wav';condition='noisy-light' if snr==20 else 'noisy-hard';aug='white_noise_v1';write_wav(root/rel,noise);read_wav(root/rel)
    rows.append(dict(common,audio_id=aid,relative_path=rel,condition=condition,source_audio_id=parent,snr_db='' if snr is None else snr,measured_snr_db='' if snr is None else round(measured,4),noise_seed=seed,augmentation_version=aug,gain=round(gain,8)))
    provenance.append({'audio_id':aid,'relative_path':rel,'sha256':sha(root/rel)})
  write(root/'asr_manifest.csv',rows);write(root/'audio_manifest.csv',rows);write(root/'source_manifest.csv',plan);write(root/'wav_sha256.csv',provenance)
  manifest=dict(scope='synthetic_development_benchmark_not_human',split=split,clean=n,total=len(rows),questions=n//2,voice_profiles={k:PROFILES[k] for k in sorted({r['speaker_code'] for r in plan})},engine_version=version,noise='repo prepare_audio.py add_noise; independent deterministic seeds',plan_sha256={f.name:sha(f) for f in files},manifest_sha256=sha(root/'asr_manifest.csv'),limitations='Script text is intended transcript; actual pronunciation not audited. No real speaker, accent, microphone, spontaneous speech or human generalization claim.')
  (root/'provenance.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(split,n,len(rows),flush=True)
if __name__=='__main__':main()
