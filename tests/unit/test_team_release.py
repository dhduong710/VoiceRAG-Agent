import importlib.util
import json
from pathlib import Path
import zipfile

import pytest
from voicerag.rag.index import _fingerprint

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('team_assets', ROOT/'scripts/team_release/assets.py')
a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)


@pytest.fixture
def fixture(monkeypatch, tmp_path):
    root = tmp_path/'original'; root.mkdir()
    for name in ('index.faiss','mapping.jsonl'):
        (root/name).write_text('fixture '+name)
    hashes = {name:a.sha(root/name) for name in ('index.faiss','mapping.jsonl')}
    m = {'corpus_hash':a.CORPUS_HASH,'count':660,'files':hashes}
    m['index_id'] = _fingerprint(m)
    (root/'manifest.json').write_text(json.dumps(m))
    monkeypatch.setattr(a,'INDEX',root); monkeypatch.setattr(a,'FILES',hashes)
    monkeypatch.setattr(a,'INDEX_ID',m['index_id'])
    return root


def test_bundle_round_trip_and_no_overwrite(fixture, monkeypatch, tmp_path):
    bundle = tmp_path/'bundle.zip'
    a.export_index(bundle, authorized=True)
    target = tmp_path/'receiver/index'
    monkeypatch.setattr(a,'INDEX',target)
    a.import_index(bundle, authorized=True)
    assert a.verify_index(target)['count']==660
    a.import_index(bundle, authorized=True)
    (target/'index.faiss').write_text('existing different data')
    with pytest.raises(ValueError): a.import_index(bundle, authorized=True)
    assert (target/'index.faiss').read_text()=='existing different data'


def test_export_requires_authorization_and_rejects_tamper(fixture, tmp_path):
    bundle = tmp_path/'bundle.zip'
    with pytest.raises(ValueError): a.export_index(bundle)
    assert not bundle.exists()
    (fixture/'mapping.jsonl').write_text('tampered')
    with pytest.raises(ValueError): a.export_index(bundle, authorized=True)
    assert not bundle.exists()


def test_import_rejects_unexpected_zip_member(fixture, monkeypatch, tmp_path):
    bundle = tmp_path/'bundle.zip'
    a.export_index(bundle, authorized=True)
    with zipfile.ZipFile(bundle,'a') as z: z.writestr('../escaped','bad')
    target = tmp_path/'receiver/index'; monkeypatch.setattr(a,'INDEX',target)
    with pytest.raises(ValueError): a.import_index(bundle, authorized=True)
    assert not target.exists() and not (tmp_path/'escaped').exists()


def test_mock_models_do_not_download():
    a.prepare_models('mock')
    a.doctor('mock')


def test_model_paths():
    q4, p4 = a.model_location('quality-gpu'); q17,p17=a.model_location('lightweight')
    assert q4['revision']=='4edb920b6f14e3b9284d4502a6485103d72cde05'
    assert q17['revision']=='daeb8e2d528a760970442092f6bf1e55c3b659eb'
    assert p4!=p17


def test_bundled_index_bootstraps_empty_checkout(tmp_path, monkeypatch):
    target = tmp_path / 'index'
    monkeypatch.setattr(a, 'INDEX', target)
    assert a.ensure_index()['count'] == 660
    assert a.ensure_index()['index_id'] == a.INDEX_ID
    (target / 'mapping.jsonl').write_text('different content')
    with pytest.raises(ValueError, match='checksum mismatch'):
        a.ensure_index()
    assert (target / 'mapping.jsonl').read_text() == 'different content'
