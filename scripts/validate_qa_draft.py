"""Validate the private Step 6 draft and optionally collect page-overlap candidates.

Candidates are NOT gold. No corpus or model inference is performed here.
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / 'data/qa/draft_v0'
SPLITS = ('train', 'validation', 'test')
QUOTAS = {'factual': (60, 24, 36), 'reasoning': (20, 8, 12),
          'ambiguous': (10, 4, 6), 'unanswerable': (10, 4, 6)}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(draft, pdf_dir=None):
    draft = Path(draft)
    questions = read_jsonl(draft/'questions_draft.jsonl')
    dialogs = read_jsonl(draft/'dialogs_dev.jsonl')
    manifest = json.loads((draft/'source_manifest.json').read_text(encoding='utf-8'))
    require(len(manifest) == 11, 'Expected 11 lecture files')
    sources = {d['source_sha256']: d for d in manifest}
    require(len(sources) == 11, 'Duplicate source hash')
    if pdf_dir is not None:
        for source in manifest:
            path = Path(pdf_dir)/source['filename']
            require(path.is_file(), f'Missing original filename: {path}')
            require(hashlib.sha256(path.read_bytes()).hexdigest() == source['source_sha256'], f'Source hash mismatch: {path}')
    require(len(questions) == 200, 'Expected 200 questions')
    require({r['question_id'] for r in questions} == {f'Q{i:03}' for i in range(1,201)}, 'Invalid or duplicate question IDs')
    require(len({r['question_text'].casefold().strip() for r in questions}) == 200, 'Duplicate question text')
    expected = {(c,s):ns[i] for c,ns in QUOTAS.items() for i,s in enumerate(SPLITS)}
    require(Counter((r['category'],r['split']) for r in questions) == expected, 'Unexpected split/category distribution')
    group_splits = defaultdict(set)
    family_splits = defaultdict(set)
    page_splits = defaultdict(set)
    def check_page(e):
        source = sources.get(e['source_sha256'])
        require(source is not None, 'Unknown evidence source')
        require(e['draft_doc_id'] == source['draft_doc_id'], 'Evidence ID/hash mismatch')
        require(type(e['pdf_page']) is int and 1 <= e['pdf_page'] <= source['pdf_pages'], 'PDF page outside source bounds')
        return e['source_sha256'],e['pdf_page']
    for r in questions:
        answerable = r['category'] in ('factual','reasoning')
        require(r['answerable'] is answerable, 'Inconsistent answerable flag')
        require(r['expected_action'] == ('answer' if answerable else 'clarify' if r['category']=='ambiguous' else 'abstain'), 'Wrong expected action')
        require(bool(r['evidence_pages']) == answerable, 'Unexpected/missing page anchors')
        require(not r['gold_chunk_ids'], 'Draft must not contain unreviewed gold chunks')
        require(r['review_status']=='ai_draft_pending_independent_review' and r['split_status']=='proposed_not_locked', 'Draft must not be marked released')
        require(not (r['prior_pilot_topic'] and r['split']=='test'), 'Known pilot topic in proposed test')
        require(bool(r['answer_reference'].strip()), 'Empty reference')
        group_splits[r['split_group']].add(r['split']);family_splits[r['topic_family']].add(r['split'])
        for e in r['evidence_pages']:page_splits[check_page(e)].add(r['split'])
    require(all(len(v)==1 for d in (group_splits,family_splits,page_splits) for v in d.values()), 'Cross-split group/family/page overlap')
    require(len(dialogs)==20 and len({r['dialog_id'] for r in dialogs})==20, 'Expected 20 unique dialog fixtures')
    for d in dialogs:
        require(d['split']=='development_only' and not d['gold_chunk_ids'], 'Dialog is not a locked evaluation sample')
        require([t['role'] for t in d['turns']]==['user','assistant','user','assistant'], 'Expected two complete scripted turns')
        for e in d['evidence_pages']:
            require('test' not in page_splits[check_page(e)], 'Development dialog anchor overlaps proposed test')
    return questions, dialogs, manifest


def get_hash(row):
    values = {str(row[k]).lower() for k in ('source_sha256','source_hash','sha256') if row.get(k)}
    require(len(values)<=1, 'Conflicting hash fields')
    value = next(iter(values), None)
    if value is not None:
        require(len(value)==64 and all(c in '0123456789abcdef' for c in value), 'Invalid SHA256')
    return value


def align(questions, dialogs, manifest, chunks, documents=()):
    """Match only by verified source hash + explicit 1-based PDF page interval.

    A document manifest can supply source hash for a chunk's doc_id. IDs alone,
    names, similarity, and page overlap are never promoted to gold evidence.
    """
    hashes = {d['source_sha256']:d for d in manifest}
    doc_hash = {}
    for d in documents:
        did=d.get('doc_id');h=get_hash(d)
        require(isinstance(did,str) and bool(did),'Invalid document ID')
        require(did not in doc_hash,'Duplicate doc_id in manifest')
        doc_hash[did]=h
    ids=set(); index=defaultdict(list); counts=Counter()
    for c in chunks:
        cid=c.get('chunk_id');did=c.get('doc_id');h=get_hash(c);mh=doc_hash.get(did)
        require(isinstance(cid,str) and bool(cid) and cid not in ids,'Missing or duplicate chunk ID')
        require(isinstance(did,str) and bool(did),'Invalid chunk document ID')
        ids.add(cid)
        require(not(h and mh and h!=mh),f'Chunk/manifest source hash conflict: {cid}')
        h=h or mh
        if h not in hashes:counts['unknown_source']+=1;continue
        lo=c.get('page_start',c.get('page'));hi=c.get('page_end',c.get('page',lo))
        if not(type(lo) is int and type(hi) is int and 1<=lo<=hi<=hashes[h]['pdf_pages']):counts['invalid_page']+=1;continue
        if not isinstance(c.get('text'),str) or not c['text'].strip():counts['empty_text']+=1;continue
        counts['eligible_chunks']+=1
        item=dict(chunk_id=cid,doc_id=did,source_sha256=h,page_start=lo,page_end=hi,text=c['text'])
        for page in range(lo,hi+1):index[h,page].append(item)
    results=[]
    for kind,rows in [('question',questions),('dialog',dialogs)]:
        for r in rows:
            if not r['evidence_pages']:continue
            anchors=[]
            for e in r['evidence_pages']:
                candidates=index[e['source_sha256'],e['pdf_page']]
                anchors.append(dict(**e,candidates=candidates))
            results.append(dict(kind=kind,id=r.get('question_id',r.get('dialog_id')),anchors=anchors,
                                status='candidate_only' if all(a['candidates'] for a in anchors) else 'missing_page_candidates',gold_chunk_ids=[]))
    stats=dict(input_chunks=len(chunks),**counts,items=len(results),complete_candidate_coverage=sum(r['status']=='candidate_only' for r in results),gold_approved=0)
    return results,stats


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--draft',type=Path,default=DRAFT)
    p.add_argument('--pdf-dir',type=Path);p.add_argument('--chunks',type=Path);p.add_argument('--documents',type=Path)
    p.add_argument('--out',type=Path);a=p.parse_args()
    qs,ds,ms=validate(a.draft,a.pdf_dir)
    print('PASS: 200 draft QA / 20 development dialogs / 11 sources / 100-40-60 proposed split')
    print('NOT RELEASED: 0 approved gold chunk IDs; independent review pending')
    if a.chunks:
        if not a.out:p.error('--out required with --chunks')
        results,stats=align(qs,ds,ms,read_jsonl(a.chunks),read_jsonl(a.documents) if a.documents else [])
        a.out.mkdir(parents=True,exist_ok=False)
        (a.out/'alignment_candidates.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results),encoding='utf-8')
        (a.out/'alignment_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(stats,indent=2))
        print('Candidate lists only; send to TV4 for semantic adjudication. No gold IDs created.')
    elif a.documents or a.out:p.error('--documents/--out require --chunks')
    return 0

if __name__=='__main__':raise SystemExit(main())
