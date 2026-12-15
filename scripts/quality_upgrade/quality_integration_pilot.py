"""Paired local real-mode deployment pilot; no gold labels or test inputs."""
import argparse
import json
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from benchmark_interactive_latency import (Monitor, corpus_wer, gpu_memory,
    read, sample_plan, sha, summarize, voice, write)

PROFILES = {
    'baseline': ('configs/asr_small_interactive_cuda.yaml', 'configs/llm.yaml'),
    'upgrade': ('configs/quality_upgrade/asr_turbo_hotwords.yaml', 'configs/quality_upgrade/llm_4b.yaml'),
    'quality': ('configs/quality_upgrade/asr_turbo_hotwords.yaml', 'configs/quality_upgrade/llm_4b_quality.yaml'),
}


def run(a):
    from fastapi.testclient import TestClient
    from voicerag.api.main import Settings, create_app
    from voicerag.asr.whisper_backend import ASRConfig
    asr, llm = map(Path, PROFILES[a.profile])
    cfg = ASRConfig.from_yaml(asr)
    lc = yaml.safe_load(llm.read_text())
    plan = sample_plan(a.manifest)
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    monitor = Monitor()
    report = dict(profile=a.profile, status='failed', protocol='quality_p4_1_v1',
                  samples=[x[0] for x in plan], repeats=a.repeats,
                  manifest_sha256=sha(a.manifest), asr_config=yaml.safe_load(asr.read_text()),
                  llm_config=lc, requested_gpu_layers=a.gpu_layers,
                  config_hashes={str(p):sha(p) for p in (asr,llm,Path('configs/rag.yaml'),Path('configs/app.yaml'))},
                  gpu_baseline=gpu_memory(), note='Whole WAV / end_input to first audio event; simulated ACK, not microphone-to-speaker. No accuracy claim.')
    try:
        with urlopen(lc['base_url'].rstrip('/')+'/v1/models', timeout=10) as f:
            report['server_models'] = sorted(x['id'] for x in json.load(f)['data'])
        if lc['model_alias'] not in report['server_models']:
            raise ValueError('Wrong llama-server model alias')
        if a.profile in ('upgrade','quality') and not cfg.hotwords:
            raise ValueError('Expected benchmarked hotwords')
        settings = Settings(mode='real', db=out/'chat.sqlite3', log=out/'turns.jsonl', timeout=60,
                            asr='real', asr_config=asr, llm_config=llm, application_policy=True, quality_policy=a.profile == "quality",
                            top_k=int(yaml.safe_load(Path('configs/app.yaml').read_text())['top_k']))
        with monitor, TestClient(create_app(settings)) as client:
            deadline = time.monotonic()+600
            while True:
                health = client.get('/api/health').json()
                write(out/'health.json', health)
                states = [health[k]['state'] for k in ('asr','rag')]
                if 'failed' in states: raise RuntimeError(f'Model warmup failed: {health}')
                if all(s=='ready' for s in states): break
                if time.monotonic()>deadline: raise TimeoutError('Model warmup timed out')
                print('Warmup:', states, flush=True); time.sleep(2)
            report['warmup'] = voice(client, plan[0][1])
            if not report['warmup']['pass']: raise RuntimeError('Warmup voice failed')
            for repeat in range(a.repeats):
                for sample, pcm in plan[1:]:
                    row = dict(sample, repeat=repeat+1, **voice(client, pcm))
                    row['asr_ms'] = row['stage_timings_ms'].get('asr')
                    rows.append(row)
                    with (out/'observations.jsonl').open('a', encoding='utf-8') as f:
                        f.write(json.dumps(row, ensure_ascii=False)+'\n')
                    print(f'{len(rows)} {sample["audio_id"]}: {row["status"]}, first audio {row["first_audio_ms"]} ms', flush=True)
            report['interrupt'] = voice(client,plan[0][1],cancel=True)
            report['recovery'] = voice(client,plan[0][1])
        report['status'] = 'pass' if all(r['pass'] for r in rows) and report['interrupt']['pass'] and report['recovery']['pass'] else 'failed'
    except Exception as e:
        report['error'] = f'{type(e).__name__}: {e}'
        raise
    finally:
        report['summary'] = summarize(rows)
        report['wer'] = corpus_wer(rows) if rows else None
        report['gpu_sample_count'] = len(monitor.samples)
        report['gpu_peak_sampled_mib'] = max((s['used_mib'] for s in monitor.samples),default=None)
        report['gpu_min_free_sampled_mib'] = min((s['free_mib'] for s in monitor.samples),default=None)
        write(out/'gpu_samples.json',monitor.samples)
        write(out/'report.json',report)
    if report['status'] != 'pass': raise SystemExit('FAIL: see report.json')
    print('PASS: integration pilot', report['summary'])


def compare(a):
    baseline, upgrade = [read(p/'report.json') for p in (a.baseline,a.upgrade)]
    if [baseline['profile'],upgrade['profile']] != ['upgrade','quality']:
        raise ValueError('Wrong profiles')
    for key in ('protocol','samples','repeats','manifest_sha256'):
        if baseline[key]!=upgrade[key]: raise ValueError(f'Unpaired runs: {key}')
    result = {'baseline':baseline,'upgrade':upgrade,'checks':{}}
    checks=result['checks']
    checks['both_pass'] = baseline['status']==upgrade['status']=='pass'
    checks['observed_vram_headroom'] = upgrade['gpu_sample_count']>=3 and (upgrade['gpu_min_free_sampled_mib'] or 0)>=512
    checks['upgrade_all_turns'] = upgrade['summary']['passed']==upgrade['repeats']*(len(upgrade['samples'])-1)
    result['recommendation'] = 'candidate_for_quality_pilot' if all(checks.values()) else 'investigate_or_reduce_gpu_offload'
    result['note'] = 'Same ASR and LLM; policy and decoding bundle change. Sampled VRAM is not proof of OOM safety. Semantic QA quality not scored.'
    write(a.out,result); print(json.dumps({k:result[k] for k in ('checks','recommendation','note')},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run');r.add_argument('--profile',choices=PROFILES,required=True);r.add_argument('--manifest',type=Path,default=Path('runtime/tv4_human/validation/asr_manifest.csv'));r.add_argument('--repeats',type=int,choices=(1,2,3),default=2);r.add_argument('--gpu-layers',type=int,required=True,help='Requested offload; verify against server log');r.add_argument('--out',type=Path,required=True)
    c=sub.add_parser('compare');c.add_argument('--baseline',type=Path,required=True);c.add_argument('--upgrade',type=Path,required=True);c.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a) if a.command=='run' else compare(a)

if __name__=='__main__': main()
