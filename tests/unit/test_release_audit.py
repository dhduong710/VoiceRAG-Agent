import importlib.util
from pathlib import Path
import subprocess

spec = importlib.util.spec_from_file_location('audit_release', Path(__file__).resolve().parents[2] / 'scripts/audit_release.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_private_paths():
    for path in ('data/qa/questions.jsonl', 'models/x.bin', 'runtime/lock.json',
                 'artifacts/runs/report.json', 'private.zip', 'foo.wav', 'foo:Zone.Identifier',
                 'configs/.env.local', 'review_pending.csv', 'scripts/candidate_test_lock.json'):
        assert audit.reason(path, '100644', 12), path


def test_public_markers_and_mock_assets():
    for path in ('models/manifest.json','README.md','scripts/start_llm.sh',
                 'src/voicerag/agent/mock_general.ogg', 'tests/fixtures/rag_m3/probes.jsonl'):
        assert audit.reason(path, '100644', 12) is None, path
    assert audit.reason('data/qa/.gitkeep', '100644', 0) is None
    assert audit.reason('data/qa/.gitkeep', '100644', 12)
    assert audit.reason('src/large.py','100644',6*1024*1024)
    assert audit.reason('src/link','120000',12)


def test_staged_private_content_is_blocked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(['git','init','-q'], check=True)
    Path('README.md').write_text('public\n')
    subprocess.run(['git','add','README.md'], check=True)
    assert audit.audit()['status'] == 'pass'
    Path('runtime').mkdir()
    Path('runtime/secret.json').write_text('{}\n')
    subprocess.run(['git','add','runtime/secret.json'], check=True)
    report = audit.audit()
    assert report['status'] == 'fail'
    assert report['violations'][0]['path'] == 'runtime/secret.json'


def test_published_file_requires_exact_staged_blob(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(['git', 'init', '-q'], check=True)
    path = Path('experiments/p5/audio/raw/fixture.wav')
    path.parent.mkdir(parents=True)
    path.write_bytes(b'approved test bytes')
    approved = Path(audit.APPROVED)
    approved.parent.mkdir(parents=True)
    oid = audit.git('hash-object', str(path)).decode().strip()
    approved.write_text(f'{oid}  {path}\n')
    audit.git('add', str(path), str(approved))
    assert audit.audit()['status'] == 'pass'
    path.write_bytes(b'changed bytes')
    audit.git('add', str(path))
    assert audit.audit()['status'] == 'fail'
    assert audit.reason('runtime/recording.wav', '100644', 10, published=True)
