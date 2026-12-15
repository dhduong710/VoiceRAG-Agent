#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
py=.venv/bin/python
"$py" - <<'CHECK'
import json, ctranslate2
from urllib.request import build_opener, ProxyHandler
opener=build_opener(ProxyHandler({}))
with opener.open('http://127.0.0.1:8080/health', timeout=5) as f:
    assert json.load(f)['status']=='ok', 'LLM not ready'
with opener.open('http://127.0.0.1:8080/v1/models', timeout=5) as f:
    assert 'qwen3-4b-instruct-2507' in {m['id'] for m in json.load(f)['data']}, 'Wrong LLM alias'
assert ctranslate2.get_cuda_device_count()>0, 'CUDA ASR unavailable'
assert 'int8_float16' in ctranslate2.get_supported_compute_types('cuda'), 'Unsupported compute type'
CHECK
export VOICERAG_TTS_QUALITY=1
exec "$py" -u scripts/run_local.py --mode real --quality-policy \
  --asr-config configs/quality_upgrade/asr_turbo_hotwords.yaml \
  --llm-config configs/quality_upgrade/llm_4b_quality.yaml \
  --db "${VOICERAG_DB:-runtime/quality_release.sqlite3}" \
  --log "${VOICERAG_LOG:-runtime/quality_release_turns.jsonl}" \
  --port "${VOICERAG_PORT:-8000}"
