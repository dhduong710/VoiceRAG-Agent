#!/usr/bin/env bash
# Start the pinned local Qwen server. Run in its own terminal.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
server="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
model="models/llm/Qwen3-1.7B-Q4_K_M.gguf"
layers="${LLAMA_GPU_LAYERS:-99}"
if [[ ! -x .venv/bin/python ]]; then
    echo 'Missing .venv; see README.md.' >&2; exit 1
fi
if [[ ! -x "$server" ]]; then
    echo 'Set LLAMA_SERVER to the executable llama-server path.' >&2; exit 1
fi
if [[ ! -f "$model" ]]; then
    echo 'Missing GGUF: run python scripts/setup_models.py --only llm.' >&2; exit 1
fi
if [[ ! "$layers" =~ ^[0-9]+$ ]]; then
    echo 'LLAMA_GPU_LAYERS must be a nonnegative integer.' >&2; exit 1
fi
# Verify the weights, not just the server alias.
.venv/bin/python - "$model" <<'PY'
import hashlib, json, sys
from pathlib import Path
expected = next(x['sha256'] for x in json.loads(Path('models/manifest.json').read_text())['models'] if x['module'] == 'llm')
h = hashlib.sha256()
with open(sys.argv[1], 'rb') as f:
    for block in iter(lambda: f.read(1024*1024), b''):
        h.update(block)
if h.hexdigest() != expected:
    raise SystemExit('GGUF checksum mismatch; do not start an unverified model.')
print('GGUF checksum: PASS', flush=True)
PY
exec "$server" -m "$model" --alias qwen3-1.7b --host 127.0.0.1 --port 8080 -c 4096 -np 1 -ngl "$layers" --jinja
