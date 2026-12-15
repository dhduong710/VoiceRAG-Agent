#!/usr/bin/env bash
# Start the TV4 llama-server on the address configs/llm.yaml expects, then the app.
set -euo pipefail
THREADS="${LLAMA_THREADS:-$(nproc)}"
llama-server -m models/llm/Qwen3-1.7B-Q4_K_M.gguf --alias qwen3-1.7b \
  --host 127.0.0.1 --port 8080 -c 4096 -np 1 -ngl 0 -t "$THREADS" --jinja &
LLAMA_PID=$!
trap 'kill "$LLAMA_PID" 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  curl -sf http://127.0.0.1:8080/health >/dev/null && break
  kill -0 "$LLAMA_PID" || { echo "llama-server exited" >&2; exit 1; }
  sleep 1
done
python scripts/run_local.py --config configs/space.yaml
