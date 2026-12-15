#!/usr/bin/env bash
# Interactive deployment profile; does not change the frozen experiment configs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
profile="${1:-cuda}"
case "$profile" in
    cuda) asr=configs/asr_small_interactive_cuda.yaml ;;
    cpu) asr=configs/asr_small.yaml ;;
    *) echo 'Usage: bash scripts/start_voicerag.sh [cuda|cpu]' >&2; exit 2 ;;
esac
if [[ ! -x .venv/bin/python ]]; then
    echo 'Missing .venv; see README.md.' >&2; exit 1
fi
py=.venv/bin/python
# Fail before launch if the local LLM is not available. This verifies the alias,
# not the actual loaded weights (use start_llm.sh to verify the GGUF).
"$py" - <<'PY'
import json
from urllib.request import build_opener, ProxyHandler
opener=build_opener(ProxyHandler({}))
try:
    with opener.open('http://127.0.0.1:8080/health', timeout=5) as f:
        assert json.load(f)['status']=='ok'
    with opener.open('http://127.0.0.1:8080/v1/models', timeout=5) as f:
        assert 'qwen3-1.7b' in {row['id'] for row in json.load(f)['data']}
except Exception as exc:
    raise SystemExit(f'LLM not ready; start scripts/start_llm.sh first: {exc}')
PY
if [[ "$profile" == cuda ]]; then
    "$py" - <<'PY'
import ctranslate2
if not ctranslate2.get_cuda_device_count() or 'int8_float16' not in ctranslate2.get_supported_compute_types('cuda'):
    raise SystemExit('CUDA ASR unavailable; use the cpu profile or repair CUDA dependencies.')
PY
fi
# Reuse the existing demo database; override explicitly for a clean demo.
exec "$py" -u scripts/run_local.py --mode real --asr-config "$asr" \
    --llm-url http://127.0.0.1:8080 --port "${VOICERAG_PORT:-8000}" \
    --db "${VOICERAG_DB:-runtime/hust_demo.sqlite3}" \
    --log "${VOICERAG_LOG:-runtime/release_turns.jsonl}"
