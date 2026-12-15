"""Synthetic checks for the review bundle identity gate."""
import json
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from prepare_tv4_step6_review import REQUIRED, sha, verify_bundle


@pytest.fixture
def bundle(tmp_path):
    files = {}
    for name in REQUIRED:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'synthetic')
        files[name] = sha(p.read_bytes())
    data = dict(files=files, processing={'test': True}, corpus_id='corpus_v1')
    fingerprint = sha(json.dumps(data, sort_keys=True).encode('utf-8'))
    manifest = dict(data, schema_version=1, scope='official', status='candidate_not_frozen', corpus_hash=fingerprint)
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    return tmp_path, dict(corpus_id='corpus_v1', corpus_hash=fingerprint)


def test_bundle_match(bundle):
    root, cfg = bundle
    assert verify_bundle(root, cfg)['corpus_hash'] == cfg['corpus_hash']


def test_tampered_bundle(bundle):
    root, cfg = bundle
    (root / 'corpus/chunks.jsonl').write_text('tampered')
    with pytest.raises(ValueError, match='checksum'):
        verify_bundle(root, cfg)


def test_config_hash_mismatch(bundle):
    root, cfg = bundle
    with pytest.raises(ValueError, match='fingerprint'):
        verify_bundle(root, dict(cfg, corpus_hash='0'*64))


def test_fixture_rejected(bundle):
    root, cfg = bundle
    p = root / 'manifest.json'
    m = json.loads(p.read_text()); m['scope'] = 'pilot'; p.write_text(json.dumps(m))
    with pytest.raises(ValueError, match='official'):
        verify_bundle(root, cfg)
