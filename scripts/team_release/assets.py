"""Prepare pinned models and validate the bundled lecture index."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile
import shutil

ROOT = Path(__file__).resolve().parents[2]
INDEX = Path('artifacts/indexes/corpus_v1-m3-v1')
INDEX_ID = '295285d7092957c2a6c47fd20e78d11728938141cce5a6b2ccf12a865da2ece2'
CORPUS_HASH = 'c6f1a207af795948bd95db57acfe7817191f8b7b7d0d9cf72cf5a0f644f5c475'
FILES = {'index.faiss': 'c2abb7da33d84549b7876971f82f73611748e069e70613960c5726cfde46a944',
         'mapping.jsonl': '378972b55e30494ee7a5243dc95700ad96ac46fadca13eff1bb688afb6407abd'}
NAMES = ('index.faiss', 'mapping.jsonl', 'manifest.json')
QWEN4 = dict(repo='lmstudio-community/Qwen3-4B-Instruct-2507-GGUF', revision='4edb920b6f14e3b9284d4502a6485103d72cde05', filename='Qwen3-4B-Instruct-2507-Q4_K_M.gguf', sha256='8cdb57cbb880d313736a9bc4e3d3d2485f145b5e19cf33783746e753e82641fc')
QWEN17 = dict(repo='ggml-org/Qwen3-1.7B-GGUF', revision='daeb8e2d528a760970442092f6bf1e55c3b659eb', filename='Qwen3-1.7B-Q4_K_M.gguf', sha256='d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5')
PROFILES = ('quality-gpu', 'lightweight', 'mock')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_index(path):
    path = Path(path)
    m = json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    # Same canonical fingerprint used by the RAG index loader.
    from voicerag.rag.index import _fingerprint
    if m.get('index_id') != INDEX_ID or _fingerprint(m) != INDEX_ID or m.get('corpus_hash') != CORPUS_HASH or m.get('count') != 660 or m.get('files') != FILES:
        raise ValueError('Not the locked 660-row team index')
    for name, expected in FILES.items():
        if sha(path/name) != expected:
            raise ValueError(f'Index checksum mismatch: {name}')
    return m


def export_index(out, *, authorized=False):
    if not authorized:
        raise ValueError('Only export an authorized index')
    verify_index(INDEX)
    with zipfile.ZipFile(out, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name in NAMES:
            z.write(INDEX/name, name)


def import_index(bundle, *, authorized=False):
    if not authorized:
        raise ValueError('Only import an authorized index bundle')
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=INDEX.parent) as tmp:
        stage = Path(tmp)/'index'; stage.mkdir()
        with zipfile.ZipFile(bundle) as z:
            if sorted(z.namelist()) != sorted(NAMES):
                raise ValueError('Unexpected ZIP members; expected only three index files')
            for name in NAMES:
                if z.getinfo(name).file_size > 20*1024*1024:
                    raise ValueError('Unexpected large index member')
                with z.open(name) as inp, (stage/name).open('wb') as out:
                    shutil.copyfileobj(inp, out)
        verify_index(stage)
        if INDEX.exists():
            verify_index(INDEX)  # do not overwrite a different or incomplete index
            print('Existing index is identical to locked index; kept')
        else:
            stage.rename(INDEX)


def ensure_index():
    """Install only into an absent directory. Never silently repair a changed index."""
    if not INDEX.exists():
        import_index(ROOT/'experiments/lecture-index.zip', authorized=True)
    return verify_index(INDEX)


def model_location(profile):
    info = QWEN4 if profile == 'quality-gpu' else QWEN17
    dest = Path('models/llm/quality_upgrade') if profile == 'quality-gpu' else Path('models/llm')
    return info, dest


def prepare_models(profile):
    if profile == 'mock':
        print('Mock does not download model weights'); return
    ensure_index()
    from huggingface_hub import hf_hub_download, snapshot_download
    from faster_whisper import download_model
    from voicerag.tts.voices import download_voice
    from voicerag.rag.config import load_settings
    from voicerag.rag.embeddings import SNAPSHOT_HASHES, verify_snapshot
    import yaml
    info, dest = model_location(profile)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest/info['filename']
    if not target.exists():
        hf_hub_download(info['repo'], info['filename'], revision=info['revision'], local_dir=dest, token=False)
    if sha(target) != info['sha256']:
        raise ValueError(f'Wrong GGUF checksum: {target}; move it aside manually')
    if profile == 'quality-gpu':
        receipt = dest/'receipt.json'
        if receipt.exists() and json.loads(receipt.read_text()) != info:
            raise ValueError('Existing 4B receipt differs from measured model')
        receipt.write_text(json.dumps(info, indent=2)+'\n')
    cfg = 'configs/quality_upgrade/asr_turbo_hotwords.yaml' if profile == 'quality-gpu' else 'configs/asr_small.yaml'
    a = yaml.safe_load(Path(cfg).read_text())
    download_model(a['model'], revision=a['revision'])
    s = load_settings(ROOT/'configs/rag.yaml')
    snapshot = snapshot_download(s.model_id, revision=s.revision, cache_dir=s.model_cache, allow_patterns=list(SNAPSHOT_HASHES), token=False)
    verify_snapshot(snapshot)
    download_voice(Path('models/tts'))
    print('Pinned LLM, ASR, E5 and Piper prepared')


def doctor(profile):
    import fastapi, uvicorn, websockets, yaml
    from voicerag.api.main import create_app
    assert create_app() is not None
    if profile == 'mock':
        print('Mock imports: PASS (no real-model claim)'); return
    import ctranslate2
    import torch, torchaudio, silero_vad, piper
    if torch.version.cuda is not None or torch.__version__ != '2.11.0+cpu' or torchaudio.__version__ != '2.11.0+cpu':
        raise ValueError('Use the pinned CPU torch/torchaudio pair')
    if profile == 'quality-gpu' and (not ctranslate2.get_cuda_device_count() or 'int8_float16' not in ctranslate2.get_supported_compute_types('cuda')):
        raise ValueError('CTranslate2 CUDA int8_float16 unavailable')
    info, dest = model_location(profile)
    if sha(dest/info['filename']) != info['sha256']:
        raise ValueError('GGUF mismatch')
    ensure_index()
    from voicerag.rag.service import RAGService
    from voicerag.rag.config import load_settings
    report = RAGService(load_settings(ROOT/'configs/rag.yaml')).readiness(warm_model=True)
    if report['state'] != 'ready' or report['rows'] != 660:
        raise ValueError('RAG not ready')
    from voicerag.tts.voices import VOICE_ID, VOICE_MODEL_SHA256, VOICE_CONFIG_SHA256
    for name, digest in [(VOICE_ID+'.onnx', VOICE_MODEL_SHA256), (VOICE_ID+'.onnx.json', VOICE_CONFIG_SHA256)]:
        if sha(Path('models/tts')/name) != digest:
            raise ValueError('Piper checksum mismatch')
    print('Model/index preflight: PASS; real speech turn still required')


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('index')
    for cmd in ('models', 'doctor'):
        sub.add_parser(cmd).add_argument('profile', choices=PROFILES)
    for cmd in ('export-index','import-index'):
        a = sub.add_parser(cmd); a.add_argument('bundle', type=Path); a.add_argument('--authorized-team-share', action='store_true')
    args = p.parse_args()
    if args.cmd == 'index': print('Verified index:', ensure_index()['index_id'])
    elif args.cmd == 'models': prepare_models(args.profile)
    elif args.cmd == 'doctor': doctor(args.profile)
    elif args.cmd == 'export-index': export_index(args.bundle, authorized=args.authorized_team_share)
    else: import_index(args.bundle, authorized=args.authorized_team_share)

if __name__ == '__main__': main()
