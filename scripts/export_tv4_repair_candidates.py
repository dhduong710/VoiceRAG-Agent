"""Export TV4 v1 repair decisions for a checksum-bound M5 validation run only.

Output is a private, unreviewed candidate handoff, never an approved repair lock.
No clean questions, gold evidence, ranking or labels are passed to the method.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from voicerag.llm import query_repair as repair
from voicerag.rag.repair_eval import eligible, digest_text


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def export(base_run, out):
    base_run, out = Path(base_run), Path(out)
    report_path = base_run / 'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if (report.get('split') not in ('val', 'validation') or report.get('scope') not in ('official', 'fixture')
            or report.get('status') not in ('completed', 'completed_with_errors', 'fixture_completed')
            or report.get('coverage_complete') is not True):
        raise ValueError('Only accounted M5 validation runs are allowed; never test')
    source = base_run / 'predictions.jsonl'
    if file_hash(source) != report.get('output_sha256', {}).get('predictions.jsonl'):
        raise ValueError('B1 source checksum mismatch')
    rows = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
    b1 = [r for r in rows if r.get('baseline') == 'B1']
    if not b1 or len(b1) != report.get('actual_b1'):
        raise ValueError('B1 observation count mismatch')
    seen, records, counts = set(), [], Counter()
    for row in b1:
        key = (row.get('question_id'), row.get('audio_id'))
        if key in seen or not isinstance(key[0], str) or not key[0]:
            raise ValueError('Duplicate or invalid B1 observation')
        seen.add(key)
        if not eligible(row):
            counts['ineligible_asr'] += 1
            continue
        if not isinstance(key[1], str) or not key[1]:
            raise ValueError('Missing audio ID')
        transcript = row['transcript']
        start = perf_counter()
        result = repair.repair_detailed(transcript, [])
        elapsed = (perf_counter() - start) * 1000
        p = result.prepared
        records.append(dict(question_id=key[0], audio_id=key[1], method_id=repair.METHOD_ID,
            original_transcript=transcript, original_transcript_sha256=digest_text(transcript),
            status='ok', reason=result.reason, decision=result.decision, repaired_query=p.query,
            action=p.action, route=p.route, elapsed_ms=elapsed, rule_ids=result.rule_ids))
        counts[result.decision] += 1
    out.mkdir(parents=True, exist_ok=False)
    output = out / 'repair_candidates.jsonl'
    output.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records), encoding='utf-8')
    result = dict(status='pending_owner_review', method_id=repair.METHOD_ID, scope=report['scope'],
        split=report['split'], base_report_sha256=file_hash(report_path), base_predictions_sha256=file_hash(source),
        method_source_sha256=file_hash(repair.__file__), repair_outputs_sha256=file_hash(output),
        base_identity=report.get('dataset_identity'), counts=dict(counts), b1_n=len(b1), eligible_n=len(records),
        approved_for_test=False, semantic_audit_completed=False)
    (out/'candidate_manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try: print(json.dumps(export(args.base_run, args.out), ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc: p.error(str(exc))


if __name__ == '__main__':
    main()
