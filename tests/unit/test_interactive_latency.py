import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('latency', ROOT/'scripts/benchmark_interactive_latency.py')
latency = importlib.util.module_from_spec(spec)
spec.loader.exec_module(latency)


def test_config_pair(monkeypatch):
    monkeypatch.chdir(ROOT)
    cpu, gpu = latency.config_pair()
    assert cpu['revision'] == gpu['revision']
    assert gpu['device'] == 'cuda'


def test_corpus_wer():
    assert latency.corpus_wer([{'reference':'Xin chào!', 'transcript':'xin chào'}]) == 0
    assert latency.corpus_wer([{'reference':'a b', 'transcript':'a x b'}, {'reference':'c d', 'transcript':'c'}]) == .5
    assert latency.corpus_wer([{'reference':'a', 'transcript':'a b c'}]) == 2


def make_pair(tmp_path, *, slower=False, free=700, failed=False):
    paths = [tmp_path/'cpu',tmp_path/'cuda']
    for p in paths:
        p.mkdir()
    for i,p in enumerate(paths):
        profile = p.name
        row = dict(audio_id='test-sample', repeat=1, reference='xin chào', transcript='xin chào', first_audio_ms=100 if i==0 else (120 if slower else 50), **{'pass':True})
        report = dict(profile=profile,status='failed' if i and failed else 'pass',protocol='fixture',repeats=1,manifest_sha256='x',samples=[{'audio_id':'warmup'},{'audio_id':'test-sample'}],config_hashes={},server_models=['qwen'],llm_url='localhost',gpu_min_free_sampled_mib=free,gpu_sample_count=4,gpu_baseline={'used_mib':1000})
        latency.write(p/'report.json',report)
        (p/'observations.jsonl').write_text(json.dumps(row)+'\n')
    return paths


@pytest.mark.parametrize('kwargs,expected', [({},'cuda_candidate'),({'slower':True},'cpu_default'),({'free':200},'cpu_default'),({'failed':True},'cpu_or_investigate')])
def test_compare_gate(tmp_path,kwargs,expected):
    assert latency.compare(*make_pair(tmp_path,**kwargs))['recommendation']==expected


def test_compare_unpaired(tmp_path):
    a,b=make_pair(tmp_path)
    report=latency.read(b/'report.json');report['manifest_sha256']='other';latency.write(b/'report.json',report)
    with pytest.raises(ValueError,match='Unpaired'):
        latency.compare(a,b)


def test_product_copy():
    html=(ROOT/'src/voicerag/ui/templates/index.html').read_text()
    assert all(x not in html for x in ('IT3320E','Đồ án Deep Learning','HUST · Deep Learning','hero-kicker','hero-orb'))
    from voicerag.llm.application_policy import identity_answer
    answer=identity_answer('Bạn là ai?')
    assert 'trợ lý AI tiếng Việt' in answer and 'đồ án' not in answer
