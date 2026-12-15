"""Functional smoke: real model wiring, text/voice shared history and interruption.
Mock is a harness check only. Run from repo root. External shell timeout recommended.
"""
import argparse, base64, json, time, wave, os, hashlib
from pathlib import Path
from fastapi.testclient import TestClient
from voicerag.api.main import Settings, create_app


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def read_wav(path):
    with wave.open(str(path), 'rb') as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
            raise ValueError('Expected mono PCM16 16kHz')
        pcm = w.readframes(w.getnframes())
    if not pcm or len(pcm) > 960000:
        raise ValueError('Expected nonempty recording <=30 seconds')
    return pcm


def voice(client, cid, pcm, cancel=False):
    events=[]; chunks=0; interrupted=False; first_audio_ms=None
    with client.websocket_connect('/ws/voice/step10') as ws:
        start=time.perf_counter()
        ws.send_json({'type':'start','conversation_id':cid,'sample_rate':16000})
        for off in range(0,len(pcm),32000):
            ws.send_bytes(pcm[off:off+32000])
        ws.send_json({'type':'end_input'})
        for _ in range(300):
            e=ws.receive_json(); k=e['type']
            if k=='audio_chunk':
                audio=base64.b64decode(e['audio'],validate=True)
                if not audio: raise AssertionError('Empty TTS output')
                chunks+=1
                if first_audio_ms is None: first_audio_ms=round((time.perf_counter()-start)*1000,2)
                e=dict(e); e['audio_bytes']=len(audio); del e['audio']
                if cancel and not interrupted:
                    ws.send_json({'type':'interrupt'});interrupted=True
                elif not interrupted:
                    ws.send_json({'type':'playback_ack',**{f:e[f] for f in ('response_id','segment_id','sequence')}})
            events.append(e)
            if k=='state' and e['state']=='IDLE' and any(x['type']=='audio_end' for x in events): break
        else: raise RuntimeError('WebSocket did not return to IDLE')
    end=next(x for x in events if x['type']=='audio_end')
    return {'status':end['status'],'audio_chunks':chunks,'first_audio_ms':first_audio_ms,'events':events}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['real'],default='real')
    ap.add_argument('--asr-config',type=Path,default=Path('configs/quality_upgrade/asr_turbo_hotwords.yaml'))
    ap.add_argument('--llm-url',default='http://127.0.0.1:8080')
    ap.add_argument('--wav',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    os.environ['VOICERAG_TTS_QUALITY']='1'
    llm_config=Path('configs/quality_upgrade/llm_4b_quality.yaml')
    result={'mode':a.mode,'asr_config':str(a.asr_config),'wav':str(a.wav),'checks':{},'note':'Immediate playback ACK; no real browser playback, no automatic barge-in or semantic accuracy claim.'}
    try:
        pcm=read_wav(a.wav)
        from urllib.request import urlopen
        import yaml
        with urlopen(a.llm_url.rstrip('/')+'/v1/models', timeout=10) as f:
            ids=[m['id'] for m in json.load(f)['data']]
        assert yaml.safe_load(llm_config.read_text())['model_alias'] in ids, ids
        result.update(server_models=ids, quality_policy=True, tts_quality=True, config_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (a.asr_config,llm_config,Path('configs/rag.yaml'),Path('configs/app.yaml'))})
        settings=Settings(mode=a.mode,db=a.out/'chat.sqlite3',log=a.out/'turns.jsonl',timeout=60, llm_url=a.llm_url,asr='real' if a.mode=='real' else 'mock',asr_config=a.asr_config,llm_config=llm_config,quality_policy=True,application_policy=True)
        with TestClient(create_app(settings)) as client:
            deadline=time.monotonic()+600
            while True:
                health=client.get('/api/health').json(); write(a.out/'health.json',health)
                states=[health[k]['state'] for k in ('asr','rag')]
                if 'failed' in states:raise RuntimeError(f'Model warmup failed: {health}')
                if all(s=='ready' for s in states):break
                if time.monotonic()>deadline:raise TimeoutError('Model warmup timed out')
                print('Warmup:',states,flush=True);time.sleep(2)
            assert health['mode']==a.mode
            cid=client.post('/api/conversations').json()['id']
            text=client.post('/api/chat',json={'conversation_id':cid,'text':'Theo tài liệu, overfitting là gì?'})
            write(a.out/'text.json',text.json()); text.raise_for_status()
            assert text.json()['answer']['text'].strip()
            assert text.json()['route']=='document',text.json()
            result['checks']['text_document_request']=True
            print('Text: PASS',flush=True)
            v=voice(client,cid,pcm);write(a.out/'voice.json',v)
            assert v['status']=='completed' and v['audio_chunks']>0,v['status']
            hist=client.get(f'/api/conversations/{cid}/messages').json();write(a.out/'history.json',hist)
            assert [x['role'] for x in hist]==['user','assistant','user','assistant'],hist
            assert all(x['status']=='completed' and x['content'].strip() for x in hist)
            result['checks']['voice_and_shared_history']=True
            print('Voice + history: PASS',flush=True)
            v=voice(client,cid,pcm,cancel=True);write(a.out/'interrupt.json',v)
            assert v['status']=='interrupted' and v['audio_chunks']>0,v['status']
            hist=client.get(f'/api/conversations/{cid}/messages').json();write(a.out/'history_interrupted.json',hist)
            assert hist[-1]['role']=='assistant' and hist[-1]['status']=='interrupted' and hist[-1]['content']=='',hist[-1]
            result['checks']['interrupt_before_ack']=True
            print('Interrupt: PASS',flush=True)
            t=client.post('/api/chat',json={'conversation_id':cid,'text':'Cảm ơn bạn.'});write(a.out/'recovery.json',t.json());t.raise_for_status()
            assert t.json()['answer']['text'].strip()
            result['checks']['recovery']=True
        result['status']='pass'
    except Exception as e:
        result.update(status='fail',error=f'{type(e).__name__}: {e}')
        raise
    finally:write(a.out/'summary.json',result)
    print('SMOKE PASS:',a.out,flush=True)
if __name__=='__main__':main()
