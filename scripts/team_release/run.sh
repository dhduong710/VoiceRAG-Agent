#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
profile=${1:-}
case "$profile" in quality-gpu|lightweight|mock) ;; *) echo 'Usage: run.sh quality-gpu|lightweight|mock' >&2; exit 2;; esac
[[ $# == 1 ]] || exit 2
py=.venv/bin/python
[[ -x "$py" ]] || { echo 'Run setup.sh first' >&2; exit 1; }
export VOICERAG_RAG_CONFIG="$PWD/configs/rag.yaml"
export TTS_MODEL_DIR="$PWD/models/tts"
export VOICERAG_PORT=8000
folder="$PWD/runtime/team/$profile"
mkdir -p "$folder"
export TTS_OUTPUT_DIR="$folder/tts"
export VOICERAG_DB="$folder/chat.sqlite3"
export VOICERAG_LOG="$folder/turns.jsonl"
# All profiles bind the checked-in loopback config. Refuse a modified host.
"$py" - "$profile" <<'PY'
import socket, sys, yaml
assert yaml.safe_load(open('configs/app.yaml'))['host']=='127.0.0.1', 'Local-only host required'
for p in ([8000] if sys.argv[1]=='mock' else [8000,8080]):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try: s.bind(('127.0.0.1', p))
        except OSError: raise SystemExit(f'Port {p} already occupied; stop old application/server first')
PY
if [[ "$profile" == mock ]]; then
  exec "$py" -u scripts/run_local.py --mode mock --port 8000 --db "$VOICERAG_DB" --log "$VOICERAG_LOG"
fi
kind=cpu
if [[ "$profile" == quality-gpu ]]; then kind=cuda; fi
if [[ -z "${LLAMA_SERVER:-}" ]]; then
  if [[ "$kind" == cuda && -x "$HOME/tools/llama.cpp/build-cuda126/bin/llama-server" ]]; then
    export LLAMA_SERVER="$HOME/tools/llama.cpp/build-cuda126/bin/llama-server"
  else
    export LLAMA_SERVER="$HOME/tools/voicerag-team-llama.cpp/build-team-$kind/bin/llama-server"
  fi
fi
[[ -x "$LLAMA_SERVER" ]] || { echo 'Set LLAMA_SERVER to executable or run build_llama.sh' >&2; exit 1; }
"$py" scripts/team_release/assets.py doctor "$profile"
llm_pid= app_pid=
cleanup(){
  trap - EXIT INT TERM
  if [[ -n "$app_pid" ]]; then kill -TERM "$app_pid" 2>/dev/null || true; fi
  if [[ -n "$llm_pid" ]]; then kill -TERM "$llm_pid" 2>/dev/null || true; fi
  if [[ -n "$app_pid" ]]; then wait "$app_pid" 2>/dev/null || true; fi
  if [[ -n "$llm_pid" ]]; then wait "$llm_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ "$profile" == quality-gpu ]]; then
  export LLAMA_GPU_LAYERS=99 VOICERAG_TTS_QUALITY=1
  bash scripts/quality_upgrade/start_llm.sh > "$folder/llama-server.log" 2>&1 & llm_pid=$!
  alias=qwen3-4b-instruct-2507
else
  export LLAMA_GPU_LAYERS=0 VOICERAG_TTS_QUALITY=0
  bash scripts/start_llm.sh > "$folder/llama-server.log" 2>&1 & llm_pid=$!
  alias=qwen3-1.7b
fi
"$py" - "$llm_pid" "$alias" <<'PY'
import json, os, sys, time
from urllib.request import build_opener, ProxyHandler
pid, alias = int(sys.argv[1]), sys.argv[2]
op = build_opener(ProxyHandler({}))
for _ in range(180):
    os.kill(pid, 0)
    try:
        with op.open('http://127.0.0.1:8080/health', timeout=2) as f: ready = json.load(f)['status']=='ok'
        with op.open('http://127.0.0.1:8080/v1/models', timeout=2) as f: models = json.load(f)['data']
        if ready and alias in {m['id'] for m in models}: break
    except Exception: pass
    time.sleep(1)
else: raise SystemExit('LLM startup timeout; check runtime/team/<profile>/llama-server.log')
PY
if [[ "$profile" == quality-gpu ]]; then
  bash scripts/quality_upgrade/start_quality.sh & app_pid=$!
else
  bash scripts/start_voicerag.sh cpu & app_pid=$!
fi
echo 'Open http://127.0.0.1:8000 after app is ready. Ctrl+C stops both processes.'
# An unexpected exit of either child stops the entire local profile.
wait -n "$app_pid" "$llm_pid" || exit $?
echo "A local service exited; stopping the other process." >&2
exit 1
