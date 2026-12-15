"""Validation-only B0/B1/B2 retrieval for human-recorded single-speaker data.
Does not generate official locks or change the application. Never passes labels
or clean references to B1/B2 repair/retrieval. No official test claims.
"""
import argparse,csv,hashlib,json,math,statistics
from collections import Counter
from pathlib import Path
from time import perf_counter

def jsonl(p):return [json.loads(l) for l in p.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
def csvrows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def index(rows,key):
 d={}
 for r in rows:
  k=r[key]
  if not k or k in d:raise ValueError(f'duplicate/empty {key}: {k}')
  d[k]=r
 return d
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(gold,rank):
 if not gold:return {'hit_at_5':None,'recall_at_5':None,'mrr_at_5':None}
 hit=[i for i,k in enumerate(rank,1) if k in gold]
 return {'hit_at_5':int(bool(hit)),'recall_at_5':len(hit)/len(gold),'mrr_at_5':1/hit[0] if hit else 0.}
def evaluate(qas,audio,outputs,retrieve,repair):
 cache={};rows=[]
 for a in audio:
  q=qas[a['question_id']];o=outputs[a['audio_id']];original=o['transcript'];valid=o['status']=='ok' and bool(original.strip());gold=set(q['proposed_gold_chunk_ids']);answerable=q['answerable']
  # B0 clean reference is used only for the separate oracle. B1/B2 use ASR only.
  if valid:
   rr=repair(original,[]);corrected=rr.prepared.query;decision=rr.decision;rule_ids=rr.rule_ids
  else:corrected='';decision='ineligible_asr';rule_ids=()
  for b,query in [('B0',q['question_text']),('B1',original if valid else ''),('B2',corrected)]:
   key=(b,query)
   if key not in cache:
    start=perf_counter();passages=retrieve(query,5) if query.strip() else [];elapsed=(perf_counter()-start)*1000
    rank=list(dict.fromkeys(p.chunk_id for p in passages));cache[key]=(rank,elapsed)
   rank,elapsed=cache[key]
   rows.append(dict(baseline=b,question_id=q['question_id'],audio_id=a['audio_id'],condition=a['condition'],category=q['category'],answerable=answerable,asr_status=o['status'],query=query,repair_decision=decision if b=='B2' else '',rule_ids=list(rule_ids) if b=='B2' else [],ranked_chunk_ids=rank,**metrics(gold,rank)))
 return rows

def verified_inputs(questions,audio_path):
 receipt_path=Path(__file__).with_name('validation_receipt.json')
 receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
 if sha(questions)!=receipt['questions_sha256']:raise ValueError('QA candidate SHA mismatch; use exact Step 6C file')
 if sha(audio_path)!=receipt['manifest_sha256']:raise ValueError('Human validation manifest SHA mismatch')
 qas=index([q for q in jsonl(questions) if q['split']=='validation'],'question_id')
 audio=csvrows(audio_path);aud=index(audio,'audio_id')
 if len(qas)!=40 or len(aud)!=240 or set(aud)!=set(receipt['wav_files']):raise ValueError('Unexpected validation coverage')
 for aid,r in aud.items():
  item=receipt['wav_files'][aid]
  if r['relative_path']!=item['path'] or sha(audio_path.parent/item['path'])!=item['sha256']:raise ValueError(f'Audio SHA mismatch: {aid}')
  if r['split']!='validation' or r['speaker_code']!='S001' or r['reference_transcript']!=qas[r['question_id']]['question_text']:raise ValueError(f'Metadata mismatch: {aid}')
  if r['source_audio_id']:
   base=aud[r['source_audio_id']]
   if base['condition']!='clean-original' or base['question_id']!=r['question_id']:raise ValueError(f'Invalid noise pairing: {aid}')
 for qid in qas:
  if Counter(r['condition'] for r in audio if r['question_id']==qid)!={'clean-original':2,'noisy-light':2,'noisy-hard':2}:raise ValueError(f'Unpaired question: {qid}')
 print('PASS: 40 validation questions, 240 WAV hashes, one actual speaker; candidate evidence',flush=True)
 return qas,audio,aud,receipt_path

def verify_asr(asr,audio_path,aud):
 manifest_path=asr.parent/'run_manifest.json'; manifest=json.loads(manifest_path.read_text())
 expected={'model':'small','device':'cuda','compute_type':'int8_float16','language':'vi','beam_size':5,'revision':'536b0662742c02347bc0e980a01041f333bce120'}
 if manifest['input_manifest_sha256']!=sha(audio_path) or manifest['split']!='validation' or manifest['samples']!=240 or manifest['config']!=expected:raise ValueError('ASR run manifest does not match locked validation input/config')
 outputs=index(jsonl(asr),'audio_id')
 if set(aud)!=set(outputs):raise ValueError('ASR output IDs do not match input audio')
 for aid,r in aud.items():
  o=outputs[aid]
  if not all(o.get(k)==r[k] for k in ('question_id','split','condition')) or o.get('source_audio_id')!=(r['source_audio_id'] or None) or not isinstance(o['transcript'],str) or o['model_id']!='small' or o['checkpoint_version']!=expected['revision']:raise ValueError(f'ASR metadata mismatch: {aid}')
 return outputs,manifest_path

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--previous',type=Path,required=False);p.add_argument('--questions',type=Path,required=True);p.add_argument('--audio',type=Path,required=True);p.add_argument('--asr',type=Path);p.add_argument('--config',type=Path,default=Path('configs/rag.yaml'));p.add_argument('--out',type=Path);p.add_argument('--verify-only',action='store_true');a=p.parse_args()
 qas,audio,aud,receipt=verified_inputs(a.questions,a.audio)
 if a.verify_only:return
 if a.asr is None or a.out is None or a.previous is None:p.error('--asr, --out, --previous required unless --verify-only')
 if a.out.exists():p.error('Choose a new output directory')
 outputs,asr_manifest=verify_asr(a.asr,a.audio,aud)
 from voicerag.rag.config import load_settings
 from voicerag.rag.service import RAGService
 from query_repair_v2 import repair_detailed,METHOD_ID
 import query_repair_v2 as repair_module
 settings=load_settings(a.config);chunks=index(jsonl(settings.corpus_dir/'corpus/chunks.jsonl'),'chunk_id')
 if settings.min_score is not None:raise ValueError('Use original uncalibrated candidate config')
 for q in qas.values():
  if q['proposed_source_version']!=settings.corpus_id or bool(q['proposed_gold_chunk_ids'])!=q['answerable'] or not set(q['proposed_gold_chunk_ids'])<=set(chunks):raise ValueError('Candidate evidence mismatch')
 rag=RAGService(settings);print('Checking RAG model and index',flush=True);ready=rag.readiness();print('Evaluating B0/B1/B2-v2 on 240 paired audio conditions',flush=True);rows=evaluate(qas,audio,outputs,rag.retrieve,repair_detailed)
 previous_report=a.previous/'report.json';previous_predictions=a.previous/'predictions.jsonl'
 if sha(previous_report)!='cf4c68a9c469568b644b496ebdece4db00bb5b85b0ce31ad8a0582d257d40f0c' or sha(previous_predictions)!='1befd93d05434a1fba94c6f857fc7cf6ea03319755b30e386577cec826eab9a8':raise ValueError('Prior v1 benchmark SHA mismatch; use original submitted validation run')
 old_report=json.loads(previous_report.read_text())
 for k,pth in {'questions':a.questions,'audio':a.audio,'asr':a.asr,'asr_run_manifest':asr_manifest,'config':a.config,'repair_source':Path(__import__('voicerag.llm.query_repair',fromlist=['METHOD_ID']).__file__)}.items():
  if sha(pth)!=old_report['inputs_sha256'][k]:raise ValueError(f'Prior v1 input mismatch: {k}')
 if ready['index_id']!=old_report['rag']['index_id'] or ready['embedding']['snapshot_sha256']!=old_report['rag']['embedding']['snapshot_sha256']:raise ValueError('RAG index/model mismatch')
 old_rows=jsonl(previous_predictions)
 old={(r['baseline'],r['audio_id']):r for r in old_rows}
 new={(r['baseline'],r['audio_id']):r for r in rows}
 if set(old)!=set(new) or len(rows)!=720:raise ValueError('Comparison coverage mismatch')
 if any(old[k]!=new[k] for k in old if k[0] in ('B0','B1')):raise ValueError('B0/B1 changed; do not compare v2 until investigated')
 delta=[]
 for key,r in new.items():
  if key[0]!='B2':continue
  before=old[key]
  delta.append(dict(audio_id=r['audio_id'],question_id=r['question_id'],condition=r['condition'],answerable=r['answerable'],original=new['B1',r['audio_id']]['query'],v1=before['query'],v2=r['query'],v2_rule_ids=r['rule_ids'],v1_mrr=before['mrr_at_5'],v2_mrr=r['mrr_at_5'],v1_hit=before['hit_at_5'],v2_hit=r['hit_at_5']))
 a.out.mkdir(parents=True)
 (a.out/'paired_v1_v2.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\\n' for r in delta),encoding='utf-8')

 (a.out/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
 summary=[]
 for b in ('B0','B1','B2'):
  for c in ('all','clean-original','noisy-light','noisy-hard'):
   group=[r for r in rows if r['baseline']==b and (c=='all' or c==r['condition'])];scorable=[r for r in group if r['answerable']]
   summary.append(dict(baseline=b,condition=c,n=len(group),answerable_n=len(scorable),**{m:statistics.mean(r[m] for r in scorable) if scorable else None for m in ('hit_at_5','recall_at_5','mrr_at_5')}))
 with (a.out/'summary.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 decisions=Counter(r['repair_decision'] for r in rows if r['baseline']=='B2');report=dict(scope='human_recorded_single_speaker_validation_provisional_evidence',method_id=METHOD_ID,questions=len(qas),audio=len(audio),rows=len(rows),actual_speakers=1,recordings_per_question=2,repair_decisions=dict(decisions),rag=ready,inputs_sha256={k:sha(v) for k,v in {'questions':a.questions,'audio':a.audio,'asr':a.asr,'asr_run_manifest':asr_manifest,'config':a.config,'repair_source':Path(repair_module.__file__),'repair_v1_source':Path(__import__('voicerag.llm.query_repair',fromlist=['METHOD_ID']).__file__),'validation_receipt':receipt,'runner':Path(__file__)}.items()},limitations='Retrieval only; provisional evidence; one actual speaker across splits; white noise SNR measured over full utterance including silence; B0 repeated over paired audio conditions; no official test or unseen-speaker claims.')
 (a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
