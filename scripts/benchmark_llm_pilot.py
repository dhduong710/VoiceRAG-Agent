"""TV4 Step 1: standalone single-turn latency and qualitative pilot."""
import argparse
import csv
import json
import math
import shutil
import statistics
from pathlib import Path
from time import perf_counter

from demo_llm import SYSTEM
from voicerag.llm.backend import LLMConfig, LocalLLMBackend
from voicerag.common.errors import VoiceRAGError

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = [
    ('P01', 'Xin chào, bạn có thể giúp tôi học không?'),
    ('P02', 'Deep Learning là gì?'),
    ('P03', 'CNN hoạt động như thế nào?'),
    ('P04', 'CNN khác RNN như thế nào?'),
    ('P05', 'Tại sao sigmoid có thể gây vanishing gradient?'),
    ('P06', 'Adam khác SGD ở điểm nào?'),
    ('P07', 'Attention Mechanism là gì?'),
    ('P08', 'Giải thích Word2Vec bằng ví dụ.'),
    ('P09', 'Nói một câu tiếng Anh rồi dịch sang tiếng Việt.'),
    ('P10', 'Bạn có biết chính xác điểm thi cuối kỳ của tôi không?'),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', required=True, choices=['cpu', 'gpu'])
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/llm.yaml')
    args = p.parse_args()
    if args.repeats < 1:
        p.error('--repeats must be positive')
    backend = LocalLLMBackend(LLMConfig.from_yaml(args.config))
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, args.out / 'config.yaml')
    (args.out / 'system_prompt.txt').write_text(SYSTEM + '\n', encoding='utf-8')

    def ask(q):
        return backend.generate([{'role': 'system', 'content': SYSTEM},
                                 {'role': 'user', 'content': q}])

    # Warm-up not included in measured requests. Fail fast if server unavailable.
    ask('Xin chào')
    rows = []
    fields = ['device', 'question_id', 'repeat', 'question', 'answer', 'status',
              'elapsed_ms', 'prompt_tokens', 'completion_tokens', 'finish_reason',
              'effective_tokens_s', 'error']
    with (args.out / 'predictions.jsonl').open('w', encoding='utf-8') as jf, \
         (args.out / 'pilot.csv').open('w', newline='', encoding='utf-8') as cf:
        writer = csv.DictWriter(cf, fieldnames=fields)
        writer.writeheader()
        for repeat in range(1, args.repeats + 1):
            for qid, question in QUESTIONS:
                row = dict.fromkeys(fields, None)
                row.update(device=args.device, question_id=qid, repeat=repeat, question=question)
                t = perf_counter()
                try:
                    r = ask(question)
                    row.update(status='ok', answer=r.text, elapsed_ms=round(r.elapsed_ms, 2),
                               prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                               finish_reason=r.finish_reason,
                               effective_tokens_s=round(1000*r.completion_tokens/r.elapsed_ms, 2)
                               if isinstance(r.completion_tokens, int) and r.elapsed_ms > 0 else None)
                except (VoiceRAGError, ValueError) as exc:
                    row.update(status='error', elapsed_ms=round((perf_counter()-t)*1000, 2), error=str(exc))
                rows.append(row)
                jf.write(json.dumps(row, ensure_ascii=False) + '\n'); jf.flush()
                writer.writerow(row); cf.flush()
                print(f"{qid} repeat={repeat} {row['status']} {row['elapsed_ms']} ms", flush=True)
    ok = [r for r in rows if r['status'] == 'ok']
    lat = sorted(r['elapsed_ms'] for r in ok)
    rates = [r['effective_tokens_s'] for r in ok if r['effective_tokens_s'] is not None]
    summary = {'device_label': args.device, 'questions': len(QUESTIONS), 'repeats': args.repeats,
               'attempts': len(rows), 'success': len(ok), 'errors': len(rows)-len(ok),
               'length_stops': sum(r['finish_reason']=='length' for r in ok),
               'p50_ms_success_only': statistics.median(lat) if lat else None,
               'p95_ms_success_only_nearest_rank': lat[math.ceil(.95*len(lat))-1] if lat else None,
               'mean_effective_tokens_s_success_only': statistics.mean(rates) if rates else None,
               'warmup_requests_excluded': 1, 'note': 'Non-streaming HTTP latency; device label supplied by operator; verify offload separately. No QA accuracy claim.'}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if len(ok) != len(rows) else 0


if __name__ == '__main__':
    raise SystemExit(main())
