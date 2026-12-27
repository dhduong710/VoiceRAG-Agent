"""Restore the inputs needed by the original P1–P5 commands without replacing local work."""
import os
from pathlib import Path
import shutil
import sys
import tempfile

from assets import ROOT, ensure_index, sha

sys.path.insert(0, str(ROOT / 'scripts' / 'quality_upgrade'))
from p5_prepare import add_noise, locked_audio, read_wav, write_wav

DATA = ROOT / 'experiments'


def install(src, dst):
    if dst.is_symlink():
        raise ValueError(f'Refusing to write through a symlink: {dst}')
    if src.is_dir():
        for child in sorted(src.iterdir()):
            install(child, dst / child.name)
        return
    if dst.exists():
        if not dst.is_file() or sha(dst) != sha(src):
            raise ValueError(f'Local file differs, left untouched: {dst}. Use a fresh checkout.')
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open('rb') as source, dst.open('xb') as out:
        shutil.copyfileobj(source, out)


def restore():
    os.chdir(ROOT)
    ensure_index()
    install(DATA / 'corpus', ROOT / 'data/corpus/builds/corpus_v1-m2-candidate')
    install(DATA / 'development.jsonl', ROOT / 'runtime/tv4_step6c/reviewer_private/questions_candidate.jsonl')
    install(DATA / 'validation', ROOT / 'runtime/tv4_human/validation')
    install(ROOT / 'results/quality_p1_asr', ROOT / 'artifacts/runs/quality_p1_asr')
    target = ROOT / 'runtime/quality_p5'
    install(DATA / 'p5', target)
    # Recreate only the 120 noisy document variants, then verify all 204 hashes.
    with tempfile.TemporaryDirectory() as stage:
        for src in sorted((DATA / 'p5/audio/raw').glob('P5D*.wav')):
            samples = read_wav(src)
            for snr in (20, 10):
                name = f'{src.stem}_noise{snr}'
                dest = target / 'audio/augmented' / (name + '.wav')
                if dest.exists():
                    continue
                noisy, _, _ = add_noise(samples, snr, name)
                temp = Path(stage) / dest.name
                write_wav(temp, noisy)
                install(temp, dest)
    questions, rows, _ = locked_audio()
    print(f'Verified {len(questions)} P5 questions and {len(rows)} audio conditions.')


if __name__ == '__main__':
    restore()
