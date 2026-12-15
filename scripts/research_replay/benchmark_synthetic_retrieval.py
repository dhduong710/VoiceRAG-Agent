"""Validation-only exploratory B0/B1/B2 retrieval with provisional evidence.
Does not generate official locks or change the application. Never passes labels
or clean references to B1/B2 repair/retrieval. Synthetic audio only.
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

def main():
 from voicerag.rag.config import load_settings
 from voicerag.rag.service import RAGService
 from voicerag.llm.query_repair import repair_detailed,METHOD_ID
 import voicerag.llm.query_repair as repair_module
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--questions',type=Path,required=True);p.add_argument('--audio',type=Path,required=True);p.add_argument('--asr',type=Path,required=True);p.add_argument('--config',type=Path,default=Path('configs/rag.yaml'));p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if a.out.exists():p.error('Choose a new output directory')
 prov=json.loads((a.audio.parent/'provenance.json').read_text());assert prov['split']=='validation' and prov['scope']=='synthetic_development_benchmark_not_human' and prov['manifest_sha256']==sha(a.audio)
 qas=index([q for q in jsonl(a.questions) if q['split']=='validation'],'question_id');audio=csvrows(a.audio);aud=index(audio,'audio_id');outputs=index(jsonl(a.asr),'audio_id');assert len(qas)==40 and len(aud)==240 and set(aud)==set(outputs)
 settings=load_settings(a.config);chunks=index(jsonl(settings.corpus_dir/'corpus/chunks.jsonl'),'chunk_id')
 assert settings.min_score is None, 'Use original uncalibrated candidate config'
 for q in qas.values():
  assert q['proposed_source_version']==settings.corpus_id and bool(q['proposed_gold_chunk_ids'])==q['answerable'] and set(q['proposed_gold_chunk_ids'])<=set(chunks)
 for aid,r in aud.items():
  o=outputs[aid];assert r['split']=='validation' and r['audio_origin']=='synthetic_tts' and r['reference_transcript']==qas[r['question_id']]['question_text']
  assert all(o.get(k)==r[k] for k in ('question_id','split','condition')) and isinstance(o['transcript'],str) and o['model_id']=='small'
 assert all(Counter(r['condition'] for r in audio if r['question_id']==qid)=={'clean-original':2,'noisy-light':2,'noisy-hard':2} for qid in qas)
 rag=RAGService(settings);print('Checking RAG model and index',flush=True);ready=rag.readiness();rows=evaluate(qas,audio,outputs,rag.retrieve,repair_detailed);a.out.mkdir(parents=True)
 (a.out/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
 summary=[]
 for b in ('B0','B1','B2'):
  for c in ('all','clean-original','noisy-light','noisy-hard'):
   group=[r for r in rows if r['baseline']==b and (c=='all' or c==r['condition'])];scorable=[r for r in group if r['answerable']]
   summary.append(dict(baseline=b,condition=c,n=len(group),answerable_n=len(scorable),**{m:statistics.mean(r[m] for r in scorable) if scorable else None for m in ('hit_at_5','recall_at_5','mrr_at_5')}))
 with (a.out/'summary.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 decisions=Counter(r['repair_decision'] for r in rows if r['baseline']=='B2');report=dict(scope='synthetic_validation_provisional_evidence_not_official',method_id=METHOD_ID,questions=len(qas),audio=len(audio),rows=len(rows),repair_decisions=dict(decisions),rag=ready,inputs_sha256={k:sha(v) for k,v in {'questions':a.questions,'audio':a.audio,'asr':a.asr,'config':a.config,'repair_source':Path(repair_module.__file__)}.items()},limitations='Retrieval only; provisional page-derived evidence. B0 repeated over paired audio conditions. No human speech or official test claims.')
 (a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
