"""Recompute aggregate diagnostics from the published VoiceRAG evaluation files.
Run with Python and NumPy from a repository checkout.
Writes no transcripts, labels, identifiers or recordings.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / 'results'
def records(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f]

questions = {q['question_id']: q for q in records(ROOT/'experiments/p5/dataset/questions.jsonl')}
assert len(questions) == 42
def gold(r):
    return set(questions[r['question_id']]['gold_chunk_ids'])

arms = defaultdict(dict)
for r in records(RUN/'quality_p5_asr_retrieval/retrieval_predictions.jsonl'):
    if not r["answerable"]: continue
    assert r['audio_id'] not in arms[r['arm']]
    assert len(gold(r)) == 1
    assert bool(gold(r).intersection(r['ranked_chunk_ids'])) == bool(r['hit_at_5'])
    arms[r['arm']][r['audio_id']] = r
ids = sorted(arms['small'])
assert len(ids) == 144 and all(sorted(v) == ids for v in arms.values())
keys = sorted({r['question_id'] for r in arms['small'].values()})
groups = [[a for a in ids if arms['small'][a]['question_id']==q] for q in keys]
assert len(keys) == 24 and all(len(g)==6 for g in groups)
def hits(name):
    return np.array([[arms[name][a]['hit_at_5'] for a in g] for g in groups])
for name in arms:
    print(name, 'hits', hits(name).sum(), 'by question',sorted(hits(name).sum(1).tolist()))
draws = np.random.default_rng(2026).integers(0,24,size=(10000,24))
for a,b in [('small','turbo'),('turbo','turbo_hotwords'),('small','turbo_hotwords'),('turbo_hotwords','clean')]:
    d = hits(b)-hits(a)
    samples = d.mean(1)[draws].mean(1)
    print(a,b,'win/loss',sum(d.flatten()>0),sum(d.flatten()<0),'pp',100*d.mean(),
          '95% interval',100*np.quantile(samples,[.025,.975]),'question net',Counter(np.sign(d.sum(1)).tolist()))
for v in ['17b','4b']:
    data = records(RUN/f'quality_p5_qa_{v}_recovered/predictions.jsonl')
    for arm in sorted(set(r['arm'] for r in data)):
        allrows = [r for r in data if r['arm']==arm]
        assert all(r['status']=='ok' for r in allrows)
        rows = [r for r in allrows if r['category']=='document_answerable']
        print(arm,len(allrows),'route', sum(r['route_match'] for r in allrows),'action',sum(r['action_match'] for r in allrows))
        for cat in ['document_answerable','document_unanswerable','general']:
            print(cat,Counter((r['route'],r['action']) for r in allrows if r['category']==cat))
        print('answerable: total, routed, gold retrieved, cited any, cited gold, answered with gold retrieved',
              len(rows),sum(r['route']=='document' for r in rows),sum(bool(gold(r).intersection(r['retrieved_chunk_ids'])) for r in rows),
              sum(bool(r['citations']) for r in rows),sum(bool(gold(r).intersection(r['citations'])) for r in rows),
              sum(bool(gold(r).intersection(r['retrieved_chunk_ids'])) and r['action']=='answer' for r in rows))
        if arm=='B4_final':
            direct = arms['turbo_hotwords']
            assert len(rows) == len({r['audio_id'] for r in rows}) == len(direct)
            assert all(r['query'] == direct[r['audio_id']]['query'] for r in rows)
            assert all(r['retrieved_chunk_ids'] == direct[r['audio_id']]['ranked_chunk_ids']
                       for r in rows if r['route']=='document')
            assert all(set(r['citations']) <= set(r['retrieved_chunk_ids']) for r in rows)
            print('fixed hit, routed hit, routed', Counter((arms['turbo_hotwords'][r['audio_id']]['hit_at_5'],
                int(bool(gold(r).intersection(r['retrieved_chunk_ids']))),int(r['route']=='document')) for r in rows))
            print('answerable questions by number of document routes',sorted(sum(r['question_id']==q and r['route']=='document' for r in rows) for q in keys))
with (RUN/'quality_p3_1_adapter/summary.csv').open() as f:
    val = [r for r in csv.DictReader(f) if r['condition']=='all']
for variant in ['clean','noisy']:
    metrics = np.array([[float(r[k]) for k in ('hit_at_5','mrr_at_5')] for r in val if
                        r['arm'].startswith(variant+'_adapter_s') and not r['arm'].endswith('input')])
    print(variant,'means',metrics.mean(0),'sample sd',metrics.std(0,ddof=1))
