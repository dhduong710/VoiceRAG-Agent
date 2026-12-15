"""Validation-only paired model/decoding sweep; no changes to the release backend."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from voicerag.asr.whisper_backend import ASRConfig

# Course vocabulary, not QA answers or validation/test error aliases.
HOTWORDS = ('Deep Learning, neural network, backpropagation, gradient descent, CNN, '
            'convolution, kernel, stride, padding, pooling, ResNet, ReLU, sigmoid, '
            'batch normalization, dropout, Adam, overfitting, RNN, LSTM, GRU, '
            'attention, encoder, decoder, YOLO, Faster R-CNN, U-Net, segmentation, '
            'Word2Vec, CBOW, Skip-gram, autoencoder, VAE, GAN')
CANDIDATES = {'turbo': 'pyannoteAI/faster-whisper-large-v3-turbo',
              'pho': 'qbsmlabs/PhoWhisper-medium'}

@dataclass(frozen=True)
class ContextASRConfig(ASRConfig):
    hotwords: str = HOTWORDS

    def decoding_parameters(self, language):
        return {**super().decoding_parameters(language), 'hotwords': self.hotwords}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_samples(manifest):
    from benchmark_asr import read_manifest
    samples = read_manifest(manifest, 'validation')
    expected = {'clean-original': 2, 'noisy-light': 2, 'noisy-hard': 2}
    grouped = {}
    for s in samples:
        if not s.question_id or not s.reference.strip() or not s.path.is_file():
            raise ValueError(f'Missing validation metadata/audio: {s.audio_id}')
        grouped.setdefault(s.question_id, Counter())[s.condition] += 1
    if len(grouped) != 40 or any(c != expected for c in grouped.values()):
        raise ValueError('Require original 40 validation questions x 6 audio conditions')
    return samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--arms', nargs='+', choices=['small','small_hotwords','turbo','turbo_hotwords','pho'], default=['small','small_hotwords','turbo','turbo_hotwords','pho'])
    a = p.parse_args()
    from benchmark_asr import run_benchmark
    from huggingface_hub import HfApi
    samples = checked_samples(a.manifest)
    if a.out.exists(): p.error('Choose a new output directory')
    if len(set(a.arms)) != len(a.arms): p.error('Duplicate arms')
    base = ASRConfig.from_yaml(ROOT/'configs/asr_small_interactive_cuda.yaml')
    api = HfApi()
    configs = {}
    revisions = {}
    for arm in a.arms:
        kind = arm.split('_')[0]
        if kind == 'small': cfg = base
        else:
            repo = CANDIDATES[kind]
            if repo not in revisions:
                revisions[repo] = api.model_info(repo).sha
            revision = revisions[repo]
            if not revision: raise ValueError(f'Cannot pin {repo}')
            cfg = replace(base, model=repo, revision=revision)
        if arm.endswith('_hotwords'):
            from dataclasses import asdict
            cfg = ContextASRConfig(**asdict(cfg))
        configs[arm] = cfg
    from dataclasses import asdict
    a.out.mkdir(parents=True)
    receipt = {'scope':'historical validation only', 'manifest_sha256':sha(a.manifest),
               'audio_sha256':{s.audio_id:sha(s.path) for s in samples},
               'configs':{k:asdict(v) for k,v in configs.items()}}
    (a.out/'sweep_manifest.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
    # Individual runs use the existing benchmark and warmup; same samples for every arm.
    # Subprocess per arm releases native CUDA allocations even on failure.
    import subprocess
    for arm in a.arms:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--_worker', str(a.manifest.resolve()), str((a.out/arm).resolve()), json.dumps(asdict(configs[arm]))], check=True)
    if sha(a.manifest)!=receipt['manifest_sha256'] or any(sha(s.path)!=receipt['audio_sha256'][s.audio_id] for s in samples):
        raise ValueError('Input changed during sweep')
    rows=[]
    for arm in a.arms:
        with (a.out/arm/'asr_report.csv').open() as f:
            rows.extend(dict(arm=arm, **row) for row in csv.DictReader(f))
    with (a.out/'comparison.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('PASS: completed validation sweep; no model selected automatically')

if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--_worker':
        from benchmark_asr import run_benchmark
        manifest,out,raw=sys.argv[2:]
        options=json.loads(raw)
        cfg=(ContextASRConfig if 'hotwords' in options else ASRConfig)(**options)
        run_benchmark(Path(manifest),'validation',Path(out),cfg)
    else: main()
