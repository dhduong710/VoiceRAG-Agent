"""Research-only: alternate ASR hypothesis and conservative rank fusion."""
import math
import re
import unicodedata
from collections import defaultdict


def canonical(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFC', text).casefold()))


def confidence(row):
    """Duration-weighted segment logprob; heuristic, not calibrated probability."""
    total = weight = 0.0
    for s in row.get('segments', []):
        p = s.get('avg_logprob')
        if not isinstance(p, (int, float)) or not math.isfinite(p):
            continue
        w = max(1, s['end_ms'] - s['start_ms'])
        total += w * p
        weight += w
    return total / weight if weight else None


def should_try(primary, alternate):
    a, b = canonical(primary.get('transcript', '')), canonical(alternate.get('transcript', ''))
    if alternate.get('status') != 'ok' or not b or a == b:
        return False
    if primary.get('status') != 'ok' or not a:
        return True
    x, y = confidence(primary), confidence(alternate)
    return x is not None and (x <= -0.25 or (y is not None and y - x >= 0.15))


def weighted_rrf(sources, k=5, constant=60, protect=0):
    """sources: (ranked IDs, weight); protect prefix of first ranking."""
    if not sources or k <= 0 or constant <= 0 or not 0 <= protect <= k:
        raise ValueError('Invalid fusion settings')
    score = defaultdict(float)
    for ids, w in sources:
        if w <= 0 or not math.isfinite(w):
            raise ValueError('Weights must be positive and finite')
        for i, cid in enumerate(dict.fromkeys(ids), 1):
            score[cid] += w / (constant + i)
    prefix = list(dict.fromkeys(sources[0][0]))[:protect]
    return (prefix + [c for c in sorted(score, key=lambda c: (-score[c], c)) if c not in prefix])[:k]
