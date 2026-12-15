"""Candidate QA replay: frozen retrieved evidence, original transcript, no gold in prompts."""
import argparse, collections, csv, hashlib, json, os, time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler

HERE=Path(__file__).resolve().parent
ROOT=Path('artifacts/runs/tv4_qa_test_replay')
EXPECTED=json.loads((HERE/'qa_replay_receipt.json').read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def read(p): return json.loads(Path(p).read_text())
def rows(p): return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def write(p,v): Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def check(p,h): require(sha(p)==h,f'SHA mismatch: {p}')
def index(rr,k):
    d={r[k]:r for r in rr};require(len(d)==len(rr),f'Duplicate {k}');return d

def plan():
    for p,h in EXPECTED['files'].items(): check(p,h)
    rr=rows(EXPECTED['predictions']); ar=index(rows(EXPECTED['asr']),'audio_id')
    chunks=index(rows(EXPECTED['chunks']),'chunk_id'); qa=index(rows(EXPECTED['questions']),'question_id')
    require(len(rr)==1080 and len(ar)==360 and len(chunks)==660,'Coverage mismatch')
    test={q for q,r in qa.items() if r['split']=='test'}
    require(len(test)==60 and {r['question_id'] for r in rr}==test,'Question split mismatch')
    pairs={(r['audio_id'],r['baseline']):r for r in rr}
    require(len(pairs)==1080 and set(pairs)=={(aid,b) for aid in ar for b in ('B0','B1','B2')},'Missing pair')
    jobs={}; observations=[]
    for r in rr:
        aid,b,q=r['audio_id'],r['baseline'],r['question_id']; a=ar[aid]
        require(a['question_id']==q and a['condition']==r['condition'] and a['split']=='test','Pair mismatch')
        # B2 changes retrieval only, as in respond_prepared. Do not use the reference for B1/B2.
        text=r['query'] if b=='B0' else a['transcript']; ids=r['ranked_chunk_ids']
        require(b!='B0' or text==qa[q]['question_text'],'Clean reference mismatch')
        require(b!='B1' or r['query']==text,'Raw ASR mismatch')
        require(len(ids)<=5 and len(set(ids))==len(ids) and set(ids)<=set(chunks),'Invalid chunk IDs')
        # No oracle category/action/reference/evidence labels in job inputs.
        key=hashlib.sha256(json.dumps([text,ids],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
        jobs[key]=(text,ids); observations.append(dict(job_id=key,audio_id=aid,baseline=b,question_id=q,condition=r['condition']))
    return jobs,observations,chunks,qa

def answer_job(job,chunks,backend):
    from voicerag.common.schemas import Passage
    from voicerag.agent.cancel import CancelToken
    from voicerag.llm.service import respond_detailed
    text,ids=job
    # Scores are unused in document prompt; Step 9A saved ranked IDs only.
    passages=[Passage(cid,chunks[cid]['doc_id'],chunks[cid]['page_start'],chunks[cid]['text'],0.0) for cid in ids]
    start=time.perf_counter()
    r=respond_detailed(text,[],passages,CancelToken(),route='document' if text.strip() else 'clarify',backend=backend)
    return dict(answer=r.answer.text,action=r.answer.action,reason=r.reason,citations=[p.chunk_id for p in r.answer.citations],elapsed_ms=round((time.perf_counter()-start)*1000,3))

def export(out,jobs,observations,chunks,qa,done):
    # Reference labels joined ONLY after all generation jobs have completed.
    pred=[dict(o,**done[o['job_id']]) for o in observations]
    (out/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in pred),encoding='utf-8')
    grouped=collections.defaultdict(list)
    for o in observations: grouped[(o['question_id'],o['job_id'])].append(o)
    with (out/'review_pending.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['question_id','job_id','baselines','observations','question','category','expected_action','reference','llm_input','answer','action','citations','cited_text','correctness_0_1_2','grounding_0_1_2','review_note']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for (qid,jid),oo in sorted(grouped.items()):
            q=qa[qid]; r=done[jid]
            w.writerow(dict(question_id=qid,job_id=jid,baselines=','.join(sorted({o['baseline'] for o in oo})),observations=len(oo),question=q['question_text'],category=q['category'],expected_action=q['expected_action'],reference=q['answer_reference'],llm_input=jobs[jid][0],answer=r['answer'],action=r['action'],citations=json.dumps(r['citations']),cited_text='\n\n'.join(chunks[c]['text'] for c in r['citations'])))
    summary={}
    for b in ('B0','B1','B2'):
        sub=[r for r in pred if r['baseline']==b];summary[b]={'n':len(sub),'actions':dict(collections.Counter(r['action'] for r in sub)),'reasons':dict(collections.Counter(r['reason'] for r in sub))}
    write(out/'report.json',dict(scope='held_out_candidate_document_qa_replay',observations=len(pred),unique_generation_jobs=len(jobs),review_rows=len(grouped),summary=summary,limitations='Single speaker; provisional reference/evidence; fixed document route, not routing evaluation; generation reused for identical prompt inputs; no end-to-end latency; semantic review pending.'))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['verify','run']);p.add_argument('--out',type=Path,default=ROOT);a=p.parse_args()
    jobs,obs,chunks,qa=plan();print(f'PASS: {len(obs)} observations; {len(jobs)} distinct prompt jobs',flush=True)
    if a.mode=='verify':return
    from voicerag.llm.backend import LLMConfig,LocalLLMBackend
    config=LLMConfig.from_yaml('configs/llm.yaml');check(EXPECTED['model_path'],EXPECTED['model_sha256'])
    backend=LocalLLMBackend(config)
    with build_opener(ProxyHandler({})).open(config.base_url.rstrip('/')+'/v1/models',timeout=10) as response: models=json.load(response)
    require(config.model_alias in {r['id'] for r in models['data']},'Unexpected server model alias')
    manifest=dict(receipt_sha256=sha(HERE/'qa_replay_receipt.json'),runner_sha256=sha(__file__),llm_config_sha256=sha('configs/llm.yaml'),model_sha256=EXPECTED['model_sha256'],server_alias=config.model_alias,source_hashes={str(p):sha(p) for p in sorted(Path('src/voicerag/llm').rglob('*.py'))},jobs=len(jobs))
    a.out.mkdir(parents=True,exist_ok=True); mp=a.out/'run_manifest.json'; cp=a.out/'generation_jobs.jsonl'
    if mp.exists(): require(read(mp)==manifest,'Resume identity mismatch')
    else:
        require(not cp.exists(),'Orphaned checkpoint');write(mp,manifest)
    done=index(rows(cp),'job_id') if cp.exists() else {};require(set(done)<=set(jobs),'Unknown checkpoint job')
    with cp.open('a',encoding='utf-8') as f:
        for i,(jid,job) in enumerate(jobs.items(),1):
            if jid not in done:
                result=dict(job_id=jid,**answer_job(job,chunks,backend));f.write(json.dumps(result,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno());done[jid]=result
            if i%10==0 or i==len(jobs):print(f'QA jobs {i}/{len(jobs)}',flush=True)
    export(a.out,jobs,obs,chunks,qa,{k:{x:y for x,y in v.items() if x!='job_id'} for k,v in done.items()});print('PASS: replay complete; semantic review pending',flush=True)
if __name__=='__main__':main()
