#!/usr/bin/env bash
# Separate clone, exact owner-reported commit; no system driver changes.
set -euo pipefail
kind=${1:-}; ref=${2:-}
[[ "$kind" == cpu || "$kind" == cuda ]] && [[ "$ref" =~ ^[0-9a-f]{40}$ ]] && [[ $# == 2 ]] || { echo 'Usage: build_llama.sh cpu|cuda <40-character owner llama.cpp commit>' >&2; exit 2; }
repo="$HOME/tools/voicerag-team-llama.cpp"
mkdir -p "$HOME/tools"
if [[ ! -e "$repo" ]]; then git clone https://github.com/ggml-org/llama.cpp.git "$repo"; fi
[[ "$(git -C "$repo" remote get-url origin)" == https://github.com/ggml-org/llama.cpp.git ]] || { echo 'Unexpected llama.cpp remote' >&2; exit 1; }
[[ -z "$(git -C "$repo" status --porcelain --untracked-files=no)" ]] || { echo 'Existing build repo has modifications; stop' >&2; exit 1; }
git -C "$repo" fetch origin "$ref"
git -C "$repo" checkout --detach "$ref"
[[ "$(git -C "$repo" rev-parse HEAD)" == "$ref" ]]
args=(-DGGML_CUDA=OFF)
if [[ "$kind" == cuda ]]; then
  command -v nvcc >/dev/null || { echo 'Install compatible CUDA toolkit first; do not install Linux display drivers in WSL' >&2; exit 1; }
  args=(-DGGML_CUDA=ON)
fi
build="$repo/build-team-$kind"
cmake -S "$repo" -B "$build" -DCMAKE_BUILD_TYPE=Release "${args[@]}"
cmake --build "$build" --config Release --target llama-server -j "${BUILD_JOBS:-4}"
"$build/bin/llama-server" --version
printf 'export LLAMA_SERVER=%q\n' "$build/bin/llama-server"
