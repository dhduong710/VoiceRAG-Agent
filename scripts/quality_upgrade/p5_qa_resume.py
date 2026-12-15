"""P5 fixed transcript replay with real application routing/retrieval/LLM. No VAD/TTS."""
import argparse,json,statistics,time,subprocess,traceback,os
from collections import Counter
from dataclasses import replace,asdict
from functools import partial
from pathlib import Path
from urllib.request import urlopen
from p5_prepare import ROOT,BASE,DATA,sha,require,locked_audio,load
from p5_asr_retrieval import ARMS,jsonl,csv_out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=['17b','4b'],required=True);p.add_argument('--asr-run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume-from',type=Path,required=True);p.add_argument('--max-new-jobs',type=int,default=60);a=p.parse_args();require(a.max_new_jobs>0,'max-new-jobs must be positive')
    from voicerag.agent.services import load_services
    from voicerag.agent.cancel import CancelToken
    from voicerag.llm.service import prepare_query,respond_prepared
    from voicerag.llm.application_policy import wrap_application_services
    from voicerag.llm.quality_policy import wrap_quality_services
    from voicerag.llm.backend import LLMConfig,LocalLLMBackend
    from voicerag.rag.config import load_settings
    from voicerag.rag.service import RAGService
    qs,audio,receipt=locked_audio();lock,_,_=load();ar=a.asr_run; prior=json.loads((ar/'run_manifest.json').read_text());require(prior['audio_lock_sha256']==sha(BASE/'audio/audio_lock.json') and prior['dataset_sha256']==sha(DATA/'dataset_lock.json') and prior['index_id']==lock['index_id'],'Prior run mismatch')
    for path,h in prior['config_sha256'].items():require(sha(ROOT/path)==h,'Config changed since ASR run')
    manifest=BASE/'audio/asr_manifest.csv'; outputs={}
    for arm in ARMS:
        path=ar/arm/'asr_outputs.jsonl';rr=jsonl(path); outputs[arm]={x['audio_id']:x for x in rr};require(len(rr)==len(outputs[arm])==204 and set(outputs[arm])=={r['audio_id'] for r in audio},'ASR coverage mismatch');require(json.loads((ar/arm/'run_manifest.json').read_text())['input_manifest_sha256']==sha(manifest),'ASR manifest mismatch')
    cfg_path=ROOT/('configs/llm.yaml' if a.model=='17b' else 'configs/quality_upgrade/llm_4b_quality.yaml');cfg=LLMConfig.from_yaml(cfg_path)
    with urlopen(cfg.base_url+'/v1/models',timeout=10) as f: ids=[x['id'] for x in json.load(f)['data']]
    require(cfg.model_alias in ids,f'Wrong llama-server model alias; expected {cfg.model_alias}, got {ids}')
    with urlopen(cfg.base_url+'/health',timeout=10) as f: require(json.load(f).get('status')=='ok','llama-server not ready')
    rag=RAGService(load_settings(ROOT/'configs/rag.yaml'));ready=rag.readiness();require(ready['index_id']==lock['index_id'],'Index mismatch')
    svc=replace(load_services('mock'),prepare_query=prepare_query,respond_prepared=partial(respond_prepared,backend=LocalLLMBackend(cfg)),retrieve=rag.retrieve)
    svc=wrap_application_services(svc) if a.model=='17b' else wrap_quality_services(svc,cfg)
    jobs=[]
    if a.model=='4b':
        for q in qs.values():jobs.append(('B0_clean',q,None,q['question_text'],'ok'))
    choices={'B1_original':'small','B2_asr_upgrade':'turbo','B3_contextual':'turbo_hotwords'} if a.model=='17b' else {'B4_final':'turbo_hotwords'}
    for arm,key in choices.items():
        for r in audio:
            pred=outputs[key][r['audio_id']];jobs.append((arm,qs[r['question_id']],r,pred['transcript'] if pred['status']=='ok' else '',pred['status']))

    # Keep original run immutable; replay only previously failed unique queries.
    original=a.resume_from.resolve(); out=a.out.resolve()
    require(original!=out,'Use a separate repair directory')
    current=dict(protocol='P5 actual routing replay',model=a.model,config=asdict(cfg),config_sha256=sha(cfg_path),server_aliases=ids,asr_inputs={k:sha(ar/k/'asr_outputs.jsonl') for k in ARMS},asr_run_sha256=sha(ar/'run_manifest.json'),dataset_sha256=sha(DATA/'dataset_lock.json'),audio_lock_sha256=sha(BASE/'audio/audio_lock.json'),index_id=lock['index_id'],git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),jobs=len(jobs),note='No VAD/TTS; same transcript response reused within same model/policy, no latency claim; AI-assisted human-independent grading pending.')
    previous=json.loads((original/'run_manifest.json').read_text())
    for k,v in current.items():
        if k!='note': require(previous.get(k)==v,f'Original run provenance mismatch: {k}')
    old=jsonl(original/'predictions.jsonl')
    def identity(row):
        return (row['arm'],row['question_id'],row['audio_id'])
    def base_row(job):
        arm,q,r,query,asr_status=job
        return dict(arm=arm,question_id=q['question_id'],audio_id=r['audio_id'] if r else None,condition=r['condition'] if r else 'clean-text',speaker_code=r['speaker_code'] if r else None,category=q['category'],query=query,asr_status=asr_status)
    def result_of(row):
        return {k:row[k] for k in ('status','route','prepared_query','answer','action','citations','retrieved_chunk_ids') if k in row}
    def finish_row(job,result):
        row=base_row(job);q=job[1];row.update(result)
        row.update(route_match=row['route']==q['expected_route'],action_match=row['action']==q['expected_action'],citation_membership=all(x in row['retrieved_chunk_ids'] for x in row['citations']))
        return row
    job_map={identity(base_row(j)):j for j in jobs}
    old_map={identity(r):r for r in old}
    require(len(jobs)==len(job_map)==len(old)==len(old_map) and set(job_map)==set(old_map),'Original observation coverage mismatch')
    cache={};failed=set()
    for key,j in job_map.items():
        row=old_map[key];base=base_row(j)
        require(all(row.get(k)==v for k,v in base.items()),f'Original input mismatch: {key}')
        if row['status']=='ok':
            result=result_of(row)
            require(finish_row(j,result)==row,f'Original success row mismatch: {key}')
            require(base['query'] not in cache or cache[base['query']]==result,'Inconsistent original query cache')
            cache[base['query']]=result
        elif row['status']=='error': failed.add(base['query'])
        else: require(False,f'Unexpected original status: {row["status"]}')
    require(not (set(cache)&failed),'Mixed original success and failure for same query')
    out.mkdir(parents=True,exist_ok=True)
    receipt=dict(original_manifest_sha256=sha(original/'run_manifest.json'),original_predictions_sha256=sha(original/'predictions.jsonl'),original_success_rows=sum(r['status']=='ok' for r in old),original_error_rows=sum(r['status']=='error' for r in old),original_failed_unique=len(failed),protocol=current)
    def atomic_json(path,data):
        temp=path.with_suffix(path.suffix+'.tmp')
        temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        os.replace(temp,path)
    rp=out/'repair_receipt.json'
    if rp.exists():require(json.loads(rp.read_text())==receipt,'Repair receipt mismatch')
    else:
        require(not any(out.iterdir()),'Repair output must be empty or resumable')
        atomic_json(rp,receipt)
    cp=out/'recovered_cache.json'
    recovered=json.loads(cp.read_text()) if cp.exists() else {}
    require(set(recovered)<=failed and all(v['status']=='ok' for v in recovered.values()),'Invalid recovered cache')
    cache.update(recovered)
    def progress():
        remaining=failed-set(recovered)
        data=dict(original_success_rows=receipt['original_success_rows'],recovered_unique=len(recovered),remaining_unique=len(remaining),completed_observations=sum(j[3] in cache for j in jobs),expected_observations=len(jobs),complete=not remaining)
        atomic_json(out/'progress.json',data); print(json.dumps(data),flush=True)
    def log_error(query,exc):
        chain=[];e=exc
        while e is not None:
            item=dict(type=type(e).__name__,message=str(e))
            if hasattr(e,'code'):item['code']=str(e.code)
            chain.append(item);e=e.__cause__ or (None if e.__suppress_context__ else e.__context__)
        try:
            with urlopen(cfg.base_url+'/health',timeout=5) as f: health={'status':f.status,'body':f.read(4096).decode(errors='replace')}
        except Exception as e: health={'error':repr(e)}
        diagnostic=dict(query=query,chain=chain,traceback=traceback.format_exc(),health=health,open_fds=len(os.listdir('/proc/self/fd')) if Path('/proc/self/fd').is_dir() else None,time=time.time())
        with (out/'errors.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(diagnostic,ensure_ascii=False)+'\n')
    count=0
    for job in jobs:
        query=job[3]
        if query in cache:continue
        require(query in failed,'Unexpected query')
        if count>=a.max_new_jobs:break
        try:
            prepared=svc.prepare_query(query,[])
            passages=rag.retrieve(prepared.query,5) if prepared.route=='document' else []
            ans=svc.respond_prepared(prepared,[],passages,CancelToken())
            result=dict(status='ok',route=prepared.route,prepared_query=prepared.query,answer=ans.text,action=ans.action,citations=[x.chunk_id for x in ans.citations],retrieved_chunk_ids=[x.chunk_id for x in passages])
        except Exception as exc:
            log_error(query,exc);progress()
            raise SystemExit('Technical error: stop; inspect errors.jsonl and server log before resuming') from exc
        cache[query]=result;recovered[query]=result
        atomic_json(cp,recovered);count+=1
        print('Recovered',job[0],job[1]['question_id'],len(recovered),'/',len(failed),flush=True)
    progress()
    if failed-set(recovered):
        print('Batch complete, resume same command for remaining jobs.',flush=True);return
    rows=[finish_row(j,cache[j[3]]) for j in jobs]
    require(all(r['status']=='ok' for r in rows),'Incomplete repair')
    require(all(old_map[identity(r)]==r for r in rows if old_map[identity(r)]['status']=='ok'),'Original successful rows changed')
    # Atomic output replacement allows safe re-entry if interrupted during export.
    tmp=out/'predictions.jsonl.tmp'
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    os.replace(tmp,out/'predictions.jsonl')
    summary=[]
    for arm in dict.fromkeys(r['arm'] for r in rows):
        for cat in ('document_answerable','document_unanswerable','general'):
            g=[r for r in rows if r['arm']==arm and r['category']==cat]
            summary.append(dict(arm=arm,category=cat,n=len(g),ok=sum(r['status']=='ok' for r in g),route_match=sum(r['route_match'] for r in g),action_match=sum(r['action_match'] for r in g),citation_membership=sum(r['citation_membership'] for r in g)))
    tmp=out/'summary.csv.tmp'
    if tmp.exists():tmp.unlink()
    csv_out(tmp,summary);os.replace(tmp,out/'summary.csv')
    atomic_json(out/'run_manifest.json',dict(current,repair=True,original_manifest_sha256=receipt['original_manifest_sha256'],original_predictions_sha256=receipt['original_predictions_sha256'],recovered_unique=len(recovered),predictions_sha256=sha(out/'predictions.jsonl')))
    print('COMPLETE: all observations technically successful; semantic scoring pending.',flush=True)
if __name__=='__main__':main()
