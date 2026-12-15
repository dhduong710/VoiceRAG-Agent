"""Prepare private QA evidence review candidates; never publish QA or approve gold."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import yaml
from validate_qa_draft import validate, align, read_jsonl, get_hash

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {'sources/source_registry.csv', 'corpus/documents.jsonl',
            'corpus/pages.jsonl', 'corpus/chunks.jsonl', 'audits/page_audit.csv',
            'audits/chunk_review.csv'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_bundle(root, cfg):
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if (manifest.get('schema_version') != 1 or manifest.get('scope') != 'official'
            or manifest.get('status') != 'candidate_not_frozen'
            or manifest.get('corpus_id') != cfg['corpus_id']
            or set(manifest.get('files', {})) != REQUIRED):
        raise ValueError('Expected the official M2 candidate bundle, not a fixture')
    for name, expected in manifest['files'].items():
        if sha((root / name).read_bytes()) != expected:
            raise ValueError(f'Corpus checksum mismatch: {name}')
    fingerprint = sha(json.dumps({k: manifest[k] for k in ('files', 'processing', 'corpus_id')},
                                 sort_keys=True).encode('utf-8'))
    if fingerprint != manifest['corpus_hash'] or fingerprint != cfg['corpus_hash']:
        raise ValueError('Corpus fingerprint differs from configured TV3 corpus; do not relabel automatically')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='New private ZIP path')
    a = p.parse_args()
    if a.out.exists():
        p.error('Refusing to overwrite existing review ZIP')
    cfg = yaml.safe_load((ROOT / 'configs/rag.yaml').read_text(encoding='utf-8'))
    corpus = ROOT / cfg['corpus_dir']
    draft = ROOT / 'data/qa/draft_v0'
    questions, dialogs, sources = validate(draft)
    manifest = verify_bundle(corpus, cfg)
    docs = read_jsonl(corpus / 'corpus/documents.jsonl')
    chunks = read_jsonl(corpus / 'corpus/chunks.jsonl')
    draft_hashes = {s['source_sha256'] for s in sources}
    corpus_hashes = {get_hash(d) for d in docs}
    if len(docs) != len(sources) or draft_hashes != corpus_hashes:
        raise ValueError(f'Draft/corpus source hash mismatch: missing={len(draft_hashes - corpus_hashes)}, extra={len(corpus_hashes - draft_hashes)}; preserve originals and resolve with TV3')
    candidates, stats = align(questions, dialogs, sources, chunks, docs)
    if len(chunks) != manifest['stats']['chunks'] or stats.get('eligible_chunks') != len(chunks):
        raise ValueError('Chunk count or source/page/text checks failed')
    summary = dict(stats, status='candidate_only_not_approved', corpus_hash=manifest['corpus_hash'],
                   draft_questions=len(questions), dev_dialogs=len(dialogs), source_hash_matches=len(draft_hashes),
                   original_pdf_bytes_rechecked=False, tokenizer_rechecked=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(a.out, 'x', compression=ZIP_DEFLATED) as z:
        z.writestr('alignment_summary.json', json.dumps(summary, ensure_ascii=False, indent=2))
        z.writestr('alignment_candidates.jsonl', ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in candidates))
        for name in ('questions_draft.jsonl', 'dialogs_dev.jsonl', 'source_manifest.json'):
            z.write(draft / name, 'draft/' + name)
        z.write(corpus / 'manifest.json', 'corpus_manifest.json')
        # Needed for absence-control review (unanswerable questions) and evidence provenance.
        z.write(corpus / 'corpus/chunks.jsonl', 'corpus/chunks.jsonl')
        z.write(corpus / 'corpus/documents.jsonl', 'corpus/documents.jsonl')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('PRIVATE REVIEW ONLY:', a.out)


if __name__ == '__main__':
    main()
