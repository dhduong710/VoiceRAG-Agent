#!/usr/bin/env bash
# Explicit install; do not replace the owner's working environment by default.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
profile=${1:-}; option=${2:-}
case "$profile" in quality-gpu|lightweight|mock) ;; *) echo 'Usage: setup.sh quality-gpu|lightweight|mock [--install-deps]' >&2; exit 2;; esac
[[ -z "$option" || "$option" == --install-deps ]] || exit 2
[[ $# -le 2 ]] || exit 2
if [[ ! -e .venv ]]; then
  python3 -m venv .venv
  option=--install-deps
fi
py=.venv/bin/python
[[ -x "$py" ]] || { echo 'Existing .venv is invalid; repair it manually' >&2; exit 1; }
if [[ "$option" == --install-deps ]]; then
  "$py" -c 'import sys; assert sys.version_info[:2] == (3,10), "Use Ubuntu 22.04 Python 3.10 for the tested pins"'
  "$py" -m pip install --upgrade pip
  if [[ "$profile" == mock ]]; then
    "$py" -m pip install -e .
  else
    "$py" -m pip install torch==2.11.0+cpu torchaudio==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
    "$py" -m pip install -r requirements-release-wsl.txt
  fi
fi
"$py" -m pip check
"$py" scripts/team_release/assets.py models "$profile"
echo 'Setup completed. For real profiles import the authorized RAG index, then run doctor.'
