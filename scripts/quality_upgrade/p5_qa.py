"""P5 fixed transcript replay with real application routing/retrieval/LLM. No VAD/TTS."""
import argparse,json,statistics,time,subprocess
from collections import Counter
from dataclasses import replace,asdict
from functools import partial
from pathlib import Path
from urllib.request import urlopen
from p5_prepare import ROOT,BASE,DATA,sha,require,locked_audio,load
from p5_asr_retrieval import ARMS,jsonl,csv_out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=['17b','4b'],required=True);p.add_argument('--asr-run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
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
    out=a.out;out.mkdir(parents=True,exist_ok=False);(out/'run_manifest.json').write_text(json.dumps(dict(protocol='P5 actual routing replay',model=a.model,config=asdict(cfg),config_sha256=sha(cfg_path),server_aliases=ids,asr_inputs={k:sha(ar/k/'asr_outputs.jsonl') for k in ARMS},asr_run_sha256=sha(ar/'run_manifest.json'),dataset_sha256=sha(DATA/'dataset_lock.json'),audio_lock_sha256=sha(BASE/'audio/audio_lock.json'),index_id=lock['index_id'],git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),jobs=len(jobs),note='No VAD/TTS; same transcript response reused within same model/policy, no latency claim; AI-assisted human-independent grading pending.'),indent=2)+'\n')
    cache={};rows=[]
    with (out/'predictions.jsonl').open('x',encoding='utf-8') as f:
        for arm,q,r,query,asr_status in jobs:
            row=dict(arm=arm,question_id=q['question_id'],audio_id=r['audio_id'] if r else None,condition=r['condition'] if r else 'clean-text',speaker_code=r['speaker_code'] if r else None,category=q['category'],query=query,asr_status=asr_status)
            if not query.strip():result=dict(status='no_transcript',route=None,answer='',action=None,citations=[],retrieved_chunk_ids=[])
            else:
                if query not in cache:
                    try:
                        prepared=svc.prepare_query(query,[]);passages=rag.retrieve(prepared.query,5) if prepared.route=='document' else [];ans=svc.respond_prepared(prepared,[],passages,CancelToken());cache[query]=dict(status='ok',route=prepared.route,prepared_query=prepared.query,answer=ans.text,action=ans.action,citations=[x.chunk_id for x in ans.citations],retrieved_chunk_ids=[x.chunk_id for x in passages]);
                    except Exception as exc:cache[query]=dict(status='error',route=None,answer='',action=None,citations=[],retrieved_chunk_ids=[],error=f'{type(exc).__name__}: {exc}')
                result=cache[query]
            row.update(result);row.update(route_match=row['route']==q['expected_route'],action_match=row['action']==q['expected_action'],citation_membership=all(x in row['retrieved_chunk_ids'] for x in row['citations']));rows.append(row);f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();print(arm,q['question_id'],row['status'],row['route'],flush=True)
    summary=[]
    for arm in dict.fromkeys(r['arm'] for r in rows):
        for cat in ('document_answerable','document_unanswerable','general'):
            g=[r for r in rows if r['arm']==arm and r['category']==cat];summary.append(dict(arm=arm,category=cat,n=len(g),ok=sum(r['status']=='ok' for r in g),route_match=sum(r['route_match'] for r in g),action_match=sum(r['action_match'] for r in g),citation_membership=sum(r['citation_membership'] for r in g)))
    csv_out(out/'summary.csv',summary);print('Finished',len(rows),'observations;',len(cache),'distinct transcript requests. Semantic scoring pending.');
    if any(r['status']=='error' for r in rows):raise SystemExit('Technical failures present; retain logs')
if __name__=='__main__':main()
