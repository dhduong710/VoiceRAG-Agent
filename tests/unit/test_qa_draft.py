"""CI tests use synthetic metadata only; never require private lecture or QA data."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from validate_qa_draft import align
H='a'*64
M=[dict(source_sha256=H,draft_doc_id='DL_L01',pdf_pages=5)]
Q=[dict(question_id='Q001',evidence_pages=[dict(source_sha256=H,draft_doc_id='DL_L01',pdf_page=3)])]

def chunk(cid='C1',**kw):
    return dict(chunk_id=cid,doc_id='real-doc',page_start=2,page_end=3,text='Synthetic supporting text',**kw)

def test_verified_hash_and_overlap():
    r,s=align(Q,[],M,[chunk(source_hash=H)])
    assert r[0]['anchors'][0]['candidates'][0]['chunk_id']=='C1'
    assert r[0]['gold_chunk_ids']==[] and s['gold_approved']==0

def test_manifest_hash():
    r,s=align(Q,[],M,[chunk()],[dict(doc_id='real-doc',sha256=H)])
    assert s['complete_candidate_coverage']==1

def test_id_without_hash_not_enough():
    r,s=align(Q,[],M,[chunk()]);assert s['unknown_source']==1 and r[0]['status']=='missing_page_candidates'

def test_hash_mismatch_rejected():
    with pytest.raises(ValueError,match='conflict'):align(Q,[],M,[chunk(source_hash='b'*64)],[dict(doc_id='real-doc',sha256=H)])

def test_duplicate_chunk_id_rejected():
    with pytest.raises(ValueError,match='duplicate'):align(Q,[],M,[chunk(),chunk()])

def test_outside_page_rejected():
    c=chunk(source_hash=H);c['page_start']=0
    r,s=align(Q,[],M,[c]);assert s['invalid_page']==1 and r[0]['anchors'][0]['candidates']==[]
