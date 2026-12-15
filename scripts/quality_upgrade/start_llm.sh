#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
server="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
[[ -x "$server" ]] || { echo 'Set LLAMA_SERVER to executable' >&2; exit 1; }
.venv/bin/python -c 'import sys;sys.path.insert(0,"scripts/quality_upgrade");from setup_llm import verify;print(verify())'
exec "$server" -m models/llm/quality_upgrade/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --alias qwen3-4b-instruct-2507 --host 127.0.0.1 --port 8080 -c 4096 -np 1 -ngl "${LLAMA_GPU_LAYERS:-99}" --jinja
