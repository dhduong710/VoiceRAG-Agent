"""Step 4 paired fixed-evidence development pilot; no live retrieval or ASR."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
from time import perf_counter
from collections import Counter
import yaml
from benchmark_general_qa import latency_summary, dump
from voicerag.common.schemas import ChatMessage, Passage
from voicerag.common.errors import VoiceRAGError
from voicerag.llm.backend import LLMConfig, LocalLLMBackend
from voicerag.llm.conversation import answer_conversation
from voicerag.llm.document import answer_document
from voicerag.llm.memory import MemoryPolicy
from voicerag.llm.prompts import DEFAULT_PROFILE, PROMPTS
from voicerag.llm.prompt_templates.document import DOCUMENT_V1, DOCUMENT_PROFILE
ROOT = Path(__file__).resolve().parents[1]
ARMS = ['general_control', 'document']


def run(backend, cases, out, repeats, policy):
    out.mkdir(parents=True, exist_ok=False)
    dump(out/'cases.json', cases)
    dump(out/'effective_config.json', asdict(backend.config))
    dump(out/'run_manifest.json', {'arms': ARMS, 'repeats': repeats, 'order_seed': 2025,
        'general_profile': DEFAULT_PROFILE, 'document_profile': DOCUMENT_PROFILE,
        'policy': asdict(policy), 'synthetic_fixed_evidence': True, 'warmups': 2,
        'note': 'Entire document path vs general control; no retrieval/ASR or isolated prompt claim.'})
    (out/'general_prompt.txt').write_text(PROMPTS[DEFAULT_PROFILE], encoding='utf-8')
    (out/'document_prompt.txt').write_text(DOCUMENT_V1, encoding='utf-8')
    warm = next(c for c in cases if c['passages'])
    answer_conversation(warm['query'], [], backend, policy)
    answer_document(warm['query'], [], [Passage(**p) for p in warm['passages']], backend, policy)
    rng = random.Random(2025)
    rows = []
    with (out/'predictions.jsonl').open('w', encoding='utf-8') as f:
        for repeat in range(1, repeats+1):
            for c in cases:
                arms = ARMS.copy(); rng.shuffle(arms)
                for arm in arms:
                    history = [ChatMessage(**m) for m in c['history']]
                    row = dict(case_id=c['id'], group=c['group'], repeat=repeat, arm=arm,
                               question=c['query'], answerable=c['answerable'], status='error',
                               answer='', action=None, reason=None, citations=[], raw_output=None,
                               finish_reason=None, prompt_tokens=None, completion_tokens=None,
                               generation_ms=None, model_called=False, error=None,
                               included_turns=None, estimated_prompt_tokens=None)
                    t = perf_counter()
                    try:
                        if arm == 'document':
                            r = answer_document(c['query'], history, [Passage(**p) for p in c['passages']], backend, policy)
                            row.update(answer=r.answer.text, action=r.answer.action, reason=r.reason,
                                       citations=[p.chunk_id for p in r.answer.citations])
                            g, s = r.generation, r.context
                        else:
                            r = answer_conversation(c['query'], history, backend, policy)
                            g, s = r.generation, r.context
                            row.update(answer=g.text, action=None, reason='general_control')
                        if g is not None:
                            row.update(model_called=True, raw_output=g.text, finish_reason=g.finish_reason,
                                       prompt_tokens=g.prompt_tokens, completion_tokens=g.completion_tokens,
                                       generation_ms=g.elapsed_ms, included_turns=s.included_turns,
                                       estimated_prompt_tokens=s.prompt_tokens)
                        row['status'] = 'ok'
                    except (VoiceRAGError, ValueError) as exc:
                        row['error'] = str(exc)
                    row['elapsed_ms'] = (perf_counter()-t)*1000
                    rows.append(row); f.write(json.dumps(row, ensure_ascii=False)+'\n'); f.flush()
                    print(c['id'], arm, repeat, row['status'], row['reason'], round(row['elapsed_ms'],2), flush=True)
    summary = {}
    for arm in ARMS:
        rr = [r for r in rows if r['arm']==arm]
        summary[arm] = {'all_requests': latency_summary(rr),
                        'successful_model_calls': latency_summary([r for r in rr if r['model_called']]),
                        'reason_counts': dict(Counter(r['reason'] or 'technical_error' for r in rr))}
        if arm == 'document':
            summary[arm]['answer_actions'] = dict(Counter(r['action'] or 'technical_error' for r in rr))
    dump(out/'summary.json', summary)
    shuffled = rows.copy(); rng.shuffle(shuffled); key = {}; byid = {c['id']:c for c in cases}
    fields = ['review_id','case_id','question','history','evidence','criteria','answer','action','citations','status','accuracy_0_2','voice_0_1','semantic_grounded_0_1','notes']
    with (out/'review.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for i,r in enumerate(shuffled,1):
            rid = f'D{i:04d}'; c = byid[r['case_id']]; key[rid] = {k:r[k] for k in ('case_id','group','repeat','arm','status')}
            w.writerow(dict(review_id=rid, case_id=c['id'], question=c['query'], history=json.dumps(c['history'],ensure_ascii=False), evidence=json.dumps(c['passages'],ensure_ascii=False), criteria=c['criteria'], answer=r['answer'], action=r['action'], citations=json.dumps(r['citations']), status=r['status'], accuracy_0_2=0 if r['status']!='ok' else '', voice_0_1=0 if r['status']!='ok' else '', semantic_grounded_0_1='', notes=''))
    dump(out/'review_key.json', key)
    return int(any(r['status']!='ok' for r in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--config', type=Path, default=ROOT/'configs/llm.yaml'); a=p.parse_args()
    if a.repeats < 1: p.error('positive repeats required')
    cases=json.loads((ROOT/'evaluation/qa/document_pilot_v1.json').read_text(encoding='utf-8'))
    policy=MemoryPolicy(context_size=int(yaml.safe_load(a.config.read_text())['context_size']))
    return run(LocalLLMBackend(LLMConfig.from_yaml(a.config)), cases, a.out, a.repeats, policy)
if __name__=='__main__': raise SystemExit(main())
