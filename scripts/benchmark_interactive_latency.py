"""Paired application latency pilot. Run CPU and CUDA in separate fresh processes.

Uses validation recordings, no test labels, immediate simulated playback ACK.
The external llama-server must remain running with identical settings.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import statistics
import subprocess
import threading
import time
import wave
from pathlib import Path
from urllib.request import urlopen

import yaml

# Fixed before measuring deployment latency, covering length and noise variation.
SAMPLES = (
    'Q001_S001_clean', 'Q006_S001_clean_noise20', 'Q027_S001_clean',
    'Q061_S001_clean_noise10', 'Q149_S001_clean', 'Q149_S001_clean_noise20',
)
WARMUP = 'Q019_S001_clean'
CPU = Path('configs/asr_small.yaml')
CUDA = Path('configs/asr_small_interactive_cuda.yaml')
LLM = Path('configs/llm.yaml')
RAG = Path('configs/rag.yaml')
APP = Path('configs/app.yaml')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def config_pair():
    cpu, gpu = [yaml.safe_load(p.read_text()) for p in (CPU, CUDA)]
    assert (cpu['device'], cpu['compute_type']) == ('cpu', 'int8')
    assert (gpu['device'], gpu['compute_type']) == ('cuda', 'int8_float16')
    assert {k:v for k,v in cpu.items() if k not in {'device','compute_type'}} == {k:v for k,v in gpu.items() if k not in {'device','compute_type'}}
    return cpu, gpu


def sample_plan(manifest):
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    by_id = {r['audio_id']:r for r in rows}
    if len(by_id) != len(rows) or any(r['split'] != 'validation' for r in rows):
        raise ValueError('Expected unique validation-only audio IDs')
    result = []
    for aid in (WARMUP, *SAMPLES):
        row = by_id[aid]
        path = (manifest.parent / row['relative_path']).resolve()
        if not path.is_relative_to(manifest.parent.resolve()):
            raise ValueError('Audio escapes manifest root')
        with wave.open(str(path), 'rb') as f:
            if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1,2,16000):
                raise ValueError(f'Invalid WAV: {aid}')
            pcm = f.readframes(f.getnframes())
        if not pcm or len(pcm) > 960000:
            raise ValueError(f'Invalid duration: {aid}')
        result.append((dict(audio_id=aid, sha256=sha(path), reference=row['reference_transcript'], condition=row['condition'], audio_ms=len(pcm)/32), pcm))
    return result


def gpu_memory():
    try:
        p = subprocess.run(['nvidia-smi','--id=0','--query-gpu=memory.total,memory.used,memory.free','--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3, check=True)
        total, used, free = map(int, p.stdout.strip().split(','))
        if not (0 <= used <= total and 0 <= free <= total):
            return None
        return dict(total_mib=total, used_mib=used, free_mib=free)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class Monitor:
    def __init__(self):
        self.stop = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self.loop, daemon=True)
    def loop(self):
        while not self.stop.is_set():
            m = gpu_memory()
            if m is not None:
                self.samples.append(dict(t=time.time(), **m))
            self.stop.wait(.5)
    def __enter__(self):
        self.thread.start()
        return self
    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=4)


def voice(client, pcm, cancel=False):
    cid = client.post('/api/conversations').json()['id']
    out = dict(status='failed', transcript='', route='', answer_text='', errors=[], chunks=0, first_audio_ms=None, answer_ms=None, stage_timings_ms={})
    with client.websocket_connect('/ws/voice/step11b') as ws:
        ws.send_json({'type':'start','conversation_id':cid,'sample_rate':16000})
        for offset in range(0,len(pcm),32000):
            ws.send_bytes(pcm[offset:offset+32000])
        start = time.perf_counter()
        ws.send_json({'type':'end_input'})
        for _ in range(300):
            event = ws.receive_json()
            kind = event['type']
            elapsed = (time.perf_counter()-start)*1000
            if kind == 'transcript':
                out['transcript'] = event['text']
            elif kind == 'answer_delta':
                out.update(route=event['route'], answer_text=event['answer']['text'], answer_ms=round(elapsed,3))
            elif kind == 'audio_chunk':
                if not base64.b64decode(event['audio'], validate=True):
                    raise ValueError('Empty audio chunk')
                out['chunks'] += 1
                if out['first_audio_ms'] is None:
                    out['first_audio_ms'] = round(elapsed,3)
                if cancel:
                    if out['chunks'] == 1:
                        ws.send_json({'type':'interrupt'})
                else:
                    ws.send_json({'type':'playback_ack', **{k:event[k] for k in ('response_id','segment_id','sequence')}})
            elif kind == 'error':
                out['errors'].append(event['error'])
            elif kind == 'audio_end':
                out.update(status=event['status'], stage_timings_ms=event['stage_timings_ms'], completed_ms=round(elapsed,3))
            elif kind == 'state' and event['state']=='IDLE' and 'completed_ms' in out:
                break
        else:
            raise RuntimeError('No final IDLE state')
    hist = client.get(f'/api/conversations/{cid}/messages').json()
    expected = 'interrupted' if cancel else 'completed'
    out['pass'] = (out['status'] == expected and not out['errors'] and out['chunks'] > 0 and len(hist)==2 and hist[0]['role']=='user' and hist[0]['status']=='completed' and hist[1]['role']=='assistant' and hist[1]['status']==expected and (not hist[1]['content'] if cancel else bool(hist[1]['content'])))
    return out


def quantile(values, p):
    if not values:
        return None
    return round(sorted(values)[math.ceil(p*len(values))-1],3)


def summarize(rows):
    good = [r for r in rows if r['pass']]
    result = {'expected':len(rows),'passed':len(good),'failed':len(rows)-len(good)}
    for key in ('first_audio_ms','answer_ms','completed_ms','asr_ms'):
        vals = [r[key] for r in good if r.get(key) is not None]
        result[key] = {'p50':round(statistics.median(vals),3) if vals else None,'p95':quantile(vals,.95)}
    return result


def server_identity(url):
    with urlopen(url.rstrip('/')+'/v1/models', timeout=10) as f:
        models = json.load(f)
    ids = sorted(x['id'] for x in models['data'])
    alias = yaml.safe_load(LLM.read_text())['model_alias']
    if alias not in ids:
        raise ValueError(f'Expected alias {alias}, got {ids}')
    return ids


def run(args):
    from fastapi.testclient import TestClient
    from voicerag.api.main import Settings, create_app
    cpu, gpu = config_pair()
    plan = sample_plan(args.manifest)
    profile = args.profile
    is_mock = profile == 'mock'
    config = CUDA if profile=='cuda' else CPU
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    result = dict(profile=profile, status='failed', protocol='interactive_latency_v1', repeats=args.repeats,
                  manifest_sha256=sha(args.manifest), samples=[p[0] for p in plan], config_hashes={str(p):sha(p) for p in (CPU,CUDA,LLM,RAG,APP)},
                  llm_url=args.llm_url, asr_config=gpu if profile=='cuda' else cpu,
                  note='Whole-WAV push-to-talk, time starts at end_input, immediate playback ACK; not browser/mic latency. Single-speaker validation pilot; no semantic accuracy claim.')
    rows = []
    monitor = Monitor()
    result['gpu_baseline'] = gpu_memory()
    try:
        result['server_models'] = [] if is_mock else server_identity(args.llm_url)
        settings = Settings(mode='mock' if is_mock else 'real', db=out/'chat.sqlite3', log=out/'turns.jsonl', timeout=60, llm_url=args.llm_url, asr_config=config, asr='mock' if is_mock else 'real', application_policy=not is_mock, top_k=int(yaml.safe_load(APP.read_text())['top_k']))
        with monitor, TestClient(create_app(settings)) as client:
            deadline = time.monotonic()+600
            while True:
                health = client.get('/api/health').json()
                write(out/'health.json',health)
                if is_mock:
                    break
                states = [health[k]['state'] for k in ('asr','rag')]
                if 'failed' in states:
                    raise RuntimeError(f'Model warmup failed: {health}')
                if all(s=='ready' for s in states):
                    break
                if time.monotonic()>deadline:
                    raise TimeoutError('Model warmup timed out')
                print('Warmup:', states, flush=True)
                time.sleep(2)
            result['warmup'] = voice(client, plan[0][1])
            if not result['warmup']['pass']:
                raise RuntimeError('Warmup voice failed')
            for repeat in range(args.repeats):
                for sample, pcm in plan[1:]:
                    row = dict(sample, repeat=repeat+1, **voice(client,pcm))
                    row['asr_ms'] = row['stage_timings_ms'].get('asr')
                    rows.append(row)
                    with (out/'observations.jsonl').open('a',encoding='utf-8') as f:
                        f.write(json.dumps(row,ensure_ascii=False)+'\n')
                    print(f'{len(rows)}/{len(SAMPLES)*args.repeats} {sample["audio_id"]}: {row["status"]}, first audio={row["first_audio_ms"]} ms',flush=True)
            result['interrupt'] = voice(client,plan[0][1],cancel=True)
            result['recovery'] = voice(client,plan[0][1])
        result['status'] = 'pass' if all(r['pass'] for r in rows) and result['interrupt']['pass'] and result['recovery']['pass'] else 'failed'
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        result['summary'] = summarize(rows)
        result['gpu_sample_count'] = len(monitor.samples)
        result['gpu_peak_sampled_mib'] = max((s['used_mib'] for s in monitor.samples),default=None)
        result['gpu_min_free_sampled_mib'] = min((s['free_mib'] for s in monitor.samples),default=None)
        write(out/'gpu_samples.json',monitor.samples)
        write(out/'report.json',result)
    if result['status'] != 'pass':
        raise SystemExit('Some acceptance checks failed; see report.json')


def corpus_wer(rows):
    from voicerag.asr.normalize import normalize_for_scoring
    errors = total = 0
    for row in rows:
        ref = normalize_for_scoring(row['reference']).split()
        hyp = normalize_for_scoring(row['transcript']).split()
        prev = list(range(len(hyp)+1))
        for i, word in enumerate(ref, 1):
            cur = [i]
            for j, other in enumerate(hyp, 1):
                cur.append(min(cur[-1]+1, prev[j]+1, prev[j-1]+(word!=other)))
            prev = cur
        errors += prev[-1]
        total += len(ref)
    if not total:
        raise ValueError('No reference words')
    return errors / total


def compare(cpu_dir, gpu_dir):
    a,b = [read(p/'report.json') for p in (cpu_dir,gpu_dir)]
    if [a['profile'],b['profile']] != ['cpu','cuda']:
        raise ValueError('Expected CPU and CUDA reports')
    for key in ('protocol','repeats','manifest_sha256','samples','config_hashes','server_models','llm_url'):
        if a[key]!=b[key]:
            raise ValueError(f'Unpaired runs: {key}')
    if a['status']!='pass' or b['status']!='pass':
        return {'recommendation':'cpu_or_investigate','reason':'At least one profile failed; inspect report, do not promote CUDA.'}
    ar,br = [[json.loads(line) for line in (p/'observations.jsonl').read_text().splitlines()] for p in (cpu_dir,gpu_dir)]
    keys = [(s['audio_id'],r+1) for r in range(a['repeats']) for s in a['samples'][1:]]
    for rows in (ar,br):
        if [(r['audio_id'],r['repeat']) for r in rows]!=keys or not all(r['pass'] for r in rows):
            raise ValueError('Incomplete or unpaired observations')
    aw,bw = corpus_wer(ar),corpus_wer(br)
    a['summary'], b['summary'] = summarize(ar), summarize(br)
    ap,bp = [r['summary']['first_audio_ms']['p50'] for r in (a,b)]
    at,bt = [r['summary']['first_audio_ms']['p95'] for r in (a,b)]
    free = b['gpu_min_free_sampled_mib']
    # Conservative pilot gate; not proof of OOM safety or quality equivalence.
    checks = dict(p50_at_least_10pct_faster=bp<=.9*ap,p95_not_slower=bt<=at,wer_increase_at_most_5pp=bw-aw<=.05,observed_vram_headroom=free is not None and free>=512 and b['gpu_sample_count']>=3 and b['gpu_baseline'] is not None and b['gpu_baseline']['used_mib']>=512)
    return dict(recommendation='cuda_candidate' if all(checks.values()) else 'cpu_default',checks=checks,cpu=a['summary'],cuda=b['summary'],cpu_wer=aw,cuda_wer=bw,transcripts_identical=sum(x['transcript']==y['transcript'] for x,y in zip(ar,br)),observations=len(keys),cuda_min_free_sampled_mib=free,warning='Small development pilot; sampled VRAM can miss peaks; WER is not semantic QA quality. Keep same GPU-offloaded llama-server and close unrelated workloads.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    p = sub.add_parser('run')
    p.add_argument('--profile',choices=('cpu','cuda','mock'),required=True)
    p.add_argument('--manifest',type=Path,default=Path('runtime/tv4_human/validation/asr_manifest.csv'))
    p.add_argument('--repeats',type=int,default=2,choices=range(1,5))
    p.add_argument('--llm-url',default='http://127.0.0.1:8080')
    p.add_argument('--out',type=Path,required=True)
    p = sub.add_parser('compare')
    p.add_argument('--cpu',type=Path,required=True)
    p.add_argument('--cuda',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if args.command=='run':
        run(args)
    else:
        result = compare(args.cpu,args.cuda)
        write(args.out,result)
        print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
