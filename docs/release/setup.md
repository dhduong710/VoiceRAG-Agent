# WSL release setup

## 1. Environment

Tested deployment: Ubuntu WSL, Python 3.10.12, RTX 3060 6 GB. Node 22.24.0 and Playwright 1.66.0 were used for verification. The release requirements are based on top-level packages observed in the successful local environment; they are not a verified fresh-install lock. Keep the working environment if already installed.

For a new checkout of the release branch:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0+cpu torchaudio==2.11.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-release-wsl.txt
python -m pip check
```

CPU PyTorch/TorchAudio are intentional: VAD and E5 run on CPU, while CTranslate2 and llama.cpp use their own CUDA runtimes. Do not mix CPU Torch with a CUDA TorchAudio wheel. The release constraints guard the CPU pair; no GPU driver or CUDA runtime installation is performed automatically.

For CUDA ASR, install compatible NVIDIA/WSL runtime libraries for the CTranslate2 version on your machine. The exact native CUDA runtime installation and llama.cpp build revision were not captured in the Python freeze; preserve the known-working local installation. `nvidia-smi` and a CUDA device count alone are insufficient proof of inference. Confirm a real speech turn before demo. CPU fallback is explicit, not silent.

```bash
python - <<'PY'
import torch, torchaudio, silero_vad, ctranslate2, faiss, piper
print(torch.__version__, torchaudio.__version__, torch.version.cuda)
print('CTranslate2 CUDA devices:', ctranslate2.get_cuda_device_count())
PY
```

## 2. Models and private data

Skip downloads for the already working machine. For a new installation:

```bash
python scripts/setup_models.py
python scripts/smoke_rag_m1.py --download-model
```

The model manifest lists model identities and available hashes. The release LLM launcher verifies the GGUF hash before launch. Prepare a compatible CUDA llama-server executable separately; set `LLAMA_SERVER` to its path. `LLAMA_GPU_LAYERS=0` is an optional CPU LLM launch, not the measured GPU deployment profile.

Obtain the authorized original TV3 bundle from the team. Keep the paths and checksums unchanged:

```text
data/corpus/builds/corpus_v1-m2-candidate/
artifacts/indexes/corpus_v1-m3-v1/
```

The reference corpus has 11 documents, 658 pages and 660 chunks. The index contains 660 384-dimensional normalized E5 vectors. `configs/rag.yaml` binds the original corpus hash. Check readiness:

```bash
python scripts/check_rag_ready.py
```

If you need to build a different authorized corpus, use `prepare_corpus.py`, `validate_corpus.py`, `build_index.py` and the TV3 handover. Use a separate local RAG config (absolute `VOICERAG_RAG_CONFIG`) with the new corpus/index hash and paths; do not overwrite the locked research configuration or claim reproduction of the original results. No relevance cutoff is calibrated (`min_score: null`).

## 3. Launch and use

Terminal A:

```bash
source .venv/bin/activate
bash scripts/start_llm.sh
```

Terminal B:

```bash
bash scripts/start_voicerag.sh cuda
# CPU ASR fallback: bash scripts/start_voicerag.sh cpu
```

Wait for readiness at `http://127.0.0.1:8000/api/health`. On localhost, allow microphone access in the browser. Try a greeting, a question about CNN, a follow-up, and a voice question. Click the microphone once to enter voice mode, speak, and pause naturally; the system replies aloud and returns to listening. Use the explicit interrupt and pause controls, or finish to return to text history. Do not treat automatic barge-in as implemented.

## 4. Development verification

Install Node.js 22 and use the existing working environment, or install the dev profile on a new environment:

```bash
python -m pip install -r requirements-release-test.txt
python -m playwright install chromium
# If native Chromium dependencies are missing:
# python -m playwright install-deps chromium
python -m pip check
python scripts/check_scaffold.py
python -m pytest -q -rs tests/unit tests/integration
python -m pytest -q -rs tests/browser
```

Browser tests run against mock services using native Chromium fake capture. The real-model smoke test requires the existing human validation WAV and the local LLM server. See the acceptance checklist for the exact command. The test/deployment commands in this guide should be verified on a fresh checkout before claiming a fully reproducible installation.
