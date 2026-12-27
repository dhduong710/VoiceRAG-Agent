# Phase 6 — Local Release & Team Handover

Scope: Ubuntu 22.04 / WSL2, Python 3.10, loopback only. No Cloudflare, Hugging Face hosting, authentication server or shared database. Each member runs their own local app. Model downloads require Internet; the application does not use a hosted inference API. No new research parameters are selected using P5.

## P6.1–2: installation and profiles

| Profile | ASR | LLM | RAG / TTS | Scope |
|---|---|---|---|---|
| `quality-gpu` | Turbo + fixed hotwords, CUDA int8_float16 | Qwen3-4B Q4_K_M, GPU 99 layers | E5/FAISS, Piper + quality pronunciation, quality policy | P4.4B candidate; tested on owner's RTX 3060 6 GB |
| `lightweight` | Whisper Small CPU int8 | Qwen3-1.7B Q4_K_M CPU | E5/FAISS, Piper, original interactive policy | CPU-only fallback; speed and accuracy not measured for this combination |
| `mock` | fixtures | fixtures | fixtures | UI/API tests only, no real inference or index |

Suggested real-profile resources: 16 GB RAM, 15 GB free disk (more if caching both profiles/builds), x86-64 Ubuntu/WSL2. Quality GPU requires compatible NVIDIA driver, CUDA and cuDNN runtime for CTranslate2, CUDA toolkit for building llama.cpp, and sufficient free VRAM (6 GB worked for the owner's pilot; not a guarantee). CPU-only may be slow. CPU Torch/TorchAudio are intentional. Do not install Linux NVIDIA display drivers inside WSL. See https://docs.nvidia.com/cuda/wsl-user-guide/ and https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md. On fresh Ubuntu install prerequisites:

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip build-essential cmake libcurl4-openssl-dev ffmpeg
```

To try the interface from a fresh checkout, run the following commands.

```bash
git clone https://github.com/dhduong710/VoiceRAG-Agent.git VoiceRAG-Agent
cd VoiceRAG-Agent
bash scripts/team_release/setup.sh mock
bash scripts/team_release/run.sh mock
```

Use http://127.0.0.1:8000, allow microphone, Ctrl+C to stop. Mock is not an AI quality demo. For real inference, choose one profile and setup (use `--install-deps` if an existing venv lacks dependencies, e.g. switching from mock; never reinstall a working owner venv unnecessarily):

```bash
bash scripts/team_release/setup.sh quality-gpu --install-deps
# OR
bash scripts/team_release/setup.sh lightweight --install-deps
```

Fresh-install pins are the release's observed Python package versions, not a proven universal dependency lock. Stop on a dependency failure; do not arbitrarily change E5, FAISS, Torch or model revisions. Setup downloads the exact Qwen GGUF used in the corresponding experiment, checks SHA256, downloads pinned Whisper, checks all E5 snapshot hashes and Piper weights/config. No private data is downloaded. No driver installation or GPU toolkit provisioning is automatic.

### Lecture index

Setup installs the bundled FAISS index and verifies its fingerprint, corpus hash and file checksums. To check it separately, run `.venv/bin/python scripts/team_release/assets.py index`. A different local index is left untouched. Use a clean checkout if you want to keep a custom corpus.

### llama.cpp

Set `LLAMA_SERVER` to a compatible executable or build the tested revision.

```bash
bash scripts/team_release/build_llama.sh cuda ee4671584cbb7da8a281e7ee846c61083fb63f58
# OR
bash scripts/team_release/build_llama.sh cpu ee4671584cbb7da8a281e7ee846c61083fb63f58
```

CUDA toolkit and compatible CUDA/cuDNN libraries must be available first for GPU. CMake/build compiler requirements depend on the source revision. On CPU no CUDA toolkit is required. The script prints the binary path. It does not touch the owner's existing llama.cpp. If you choose a different revision, record it and treat results as a new environment, not a reproduction.

### Start real app

```bash
bash scripts/team_release/run.sh quality-gpu
# OR
bash scripts/team_release/run.sh lightweight
```

Owner path `~/tools/llama.cpp/build-cuda126/bin/llama-server` is discovered automatically for quality-gpu. A custom executable can be provided via `export LLAMA_SERVER=/absolute/path/to/llama-server`. Launcher checks ports 8000/8080, locked model/index, CPU Torch pair, CUDA for GPU profile, starts LLM, checks health/model alias and launches app. It exits if a child exits; Ctrl+C stops both. Wait for ASR/RAG ready on http://127.0.0.1:8000/api/health before voice QA. No automatic CPU fallback. DB, logs and TTS outputs under `runtime/team/<profile>/`; profiles do not share local histories. A long CPU inference may hit existing stage timeout; it is not a validated performance profile. Do not expose ports or run tunnels.

## P6.3: test cases and known limitations

Try general greeting, `Overfitting là gì theo bài giảng?`, a follow-up, a voice turn, manual interrupt, recovery, finish to shared text history, long transcript scrolling. Check cited passages. Do not test with private information; recordings not retained by default, transcripts/history stored locally. Do not claim automatic barge-in, full duplex, or production readiness. Router and QA accuracy are limited; negative query-repair and adapter results were not integrated. Quality profile is frozen for held-out reporting; new performance changes need separate development and evaluation.

P4.4B recorded 524 unit/integration passes + 10 browser passes, 5 optional skips, 18/18 measured voice turns; peak sampled VRAM 4330 MiB (6 distinct audio, 3 repeats). P5 Document WER 39.14% → 18.64%, Hit@5 32.64% → 67.36%, strict QA 1.79% → 38.10% (AI-assisted, 168 answerable observations per voice baseline), routing 20.59% → 44.61%. See P5 archived local results; these are measured on the owner setup, not all team machines. P5 scoring and labels not independently human reviewed; retrieval labels single gold chunk per answerable question, noise synthetic; no claim of exhaustive relevance. B4 changes both model and policy. Recovered QA benchmark had initial backend errors; sustained reliability is not established.

## Release checks

Run `python scripts/audit_release.py` to check the staged paths and sizes. The reviewed artifacts are pinned by Git blob ID in `docs/release/published-files.txt`. Check [the run guide](../RUN_VI.md) for installation and [the results index](../../results/README.md) for the archived outputs.
