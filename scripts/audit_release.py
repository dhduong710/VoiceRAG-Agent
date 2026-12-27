"""Audit the Git index before release. Read-only; no deletion, staging or upload.
Path/size checks are not a secret scanner and cannot certify Git history.
"""
import argparse
import json
import subprocess
from pathlib import PurePosixPath

PRIVATE_ROOTS = {'data', 'models', 'artifacts', 'runtime'}
MARKERS = {'data/README.md', 'data/dataset_card.md', 'models/README.md', 'models/manifest.json'}
PRIVATE_NAMES = {'review_pending.csv', 'annotation_review_pending.csv', 'questions_candidate.jsonl',
                 'questions.jsonl', 'asr_outputs.jsonl', 'asr_manifest.csv', 'audio_manifest.csv',
                 'candidate_test_lock.json', 'validation_receipt.json', 'qa_replay_receipt.json',
                 'predictions.jsonl', 'generation_jobs.jsonl', 'split_map.csv'}
BLOCKED_EXT = {'.zip', '.patch', '.pdf', '.wav', '.mp3', '.flac', '.ogg', '.sqlite', '.sqlite3', '.db',
               '.gguf', '.onnx', '.pt', '.pth', '.ckpt', '.safetensors', '.faiss', '.bin', '.log', '.pem', '.key'}
MOCK_AUDIO = {f'src/voicerag/agent/mock_{name}.ogg' for name in ('abstain','clarify','general','no_evidence','overfitting')}


# Exceptions are pinned to the exact reviewed Git objects, not whole directories.
APPROVED = 'docs/release/published-files.txt'
RELEASE_ROOTS = {'experiments', 'results', 'materials', 'report', 'presentation'}


def reason(path, mode, size, *, published=False):
    p = PurePosixPath(path)
    if mode not in ('100644', '100755'):
        return 'unexpected Git file mode (symlink/submodule/conflict)'
    if p.parts[0] in PRIVATE_ROOTS and path not in MARKERS and not (p.name == '.gitkeep' and size == 0):
        return 'private data/model/runtime root'
    if (p.name.lower() in PRIVATE_NAMES and not published) or ':Zone.Identifier' in path:
        return 'private experiment output or download metadata'
    if any(part in {'.venv','venv','__pycache__','.pytest_cache'} for part in p.parts):
        return 'local environment/cache'
    if (p.name == '.env' or p.name.startswith('.env.')) and p.name != '.env.example':
        return 'local environment secrets'
    if published and p.parts[0] in RELEASE_ROOTS and p.suffix.lower() in {
        '.zip', '.pdf', '.pptx', '.wav', '.jsonl',
    } and size <= 10 * 1024 * 1024:
        return None
    if p.suffix.lower() in BLOCKED_EXT and path not in MOCK_AUDIO:
        return 'blocked artifact extension'
    if size > 5 * 1024 * 1024:
        return 'blob exceeds 5 MiB review limit'
    return None


def git(*args):
    return subprocess.check_output(['git', *args])


def audit():
    items = git('ls-files','--stage','-z').split(b'\0')
    parsed = []
    for raw in filter(None, items):
        meta, name = raw.split(b'\t', 1)
        mode, oid, stage = meta.decode().split()
        parsed.append((mode, oid, stage, name.decode('utf-8', 'surrogateescape')))
    # Query sizes in a single Git invocation; only index objects are inspected.
    ids = sorted({row[1] for row in parsed})
    sizes = {}
    if ids:
        out = subprocess.check_output(['git','cat-file','--batch-check=%(objectname) %(objecttype) %(objectsize)'], input=('\n'.join(ids)+'\n').encode())
        for line in out.decode().splitlines():
            oid, kind, size = line.split()
            sizes[oid] = int(size)
    approved = {}
    if any(name == APPROVED for _, _, _, name in parsed):
        for line in git('show', ':' + APPROVED).decode().splitlines():
            oid, name = line.split('  ', 1)
            approved[name] = oid
    violations = []
    for mode, oid, stage, name in parsed:
        why = 'unmerged index entry' if stage != '0' else reason(name, mode, sizes[oid], published=approved.get(name) == oid)
        if why:
            violations.append({'path': name, 'reason': why})
    diff_ok = subprocess.run(['git','diff','--cached','--check'], capture_output=True).returncode == 0
    return {'status':'pass' if not violations and diff_ok else 'fail', 'index_entries':len(parsed),
            'violations':violations,'staged_diff_check':diff_ok,
            'scope':'Git index only; not a content/secret/license scan or history audit.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    report = audit()
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return int(report['status'] != 'pass')


if __name__ == '__main__':
    raise SystemExit(main())
