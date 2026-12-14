# VoiceRAG-Agent

An Intelligent Speech-to-Speech Conversational AI System with Retrieval-Augmented Generation (IT3320E).

**Status:** TV6 integration. The app has text chat and hands-free voice (one tap, the VAD ends each utterance). TV2 Whisper, TV4 Qwen and TV5 Piper run for real in pilot mode; TV1 Silero VAD is wired in with `vad: silero` and is always used in real mode. TV3 retrieval (E5 + FAISS) is merged and used in `--mode real`; it needs a locally built index of the private lecture corpus, so pilot mode still retrieves a fixture and the public demo config answers document questions with a notice. See [TV6 handover](docs/handover/tv6.md) for running, measuring and deploying (Hugging Face Space or a VM with https).

## Local setup (Ubuntu / WSL, Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[asr]" -r requirements.txt -r requirements-tv4.txt -r requirements-audio.txt
python -m pytest -q
python scripts/check_scaffold.py
```

`requirements-audio.txt` (SciPy and Silero VAD, which needs PyTorch) is required by the audio tests and by real mode. For the RAG tests and retrieval, also install `requirements-rag.txt`; install CPU PyTorch first and keep the pinned `torch==2.11.0` / `torchaudio==2.11.0` pair so the audio and RAG stacks agree. The ASR extra installs the dependencies for speech recognition and its benchmark. See [ASR progress and setup](docs/handover/tv2-progress.md) for the service contract and benchmark commands. Module owners propose model-specific dependencies via reviewed PRs. Never commit downloaded weights, environments, raw data, or runtime logs.

## Run the integration demo

From the repository root, with the editable package installed:

```bash
python scripts/run_local.py
```

On Windows PowerShell, an equivalent clean setup is:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[asr]" -r requirements.txt -r requirements-tv4.txt -r requirements-audio.txt
.\.venv\Scripts\python.exe scripts/run_local.py
```

Open http://127.0.0.1:8000 in a browser.

- Ask `Overfitting là gì?` and follow up with `Cái đó là gì?` in the same conversation. Expand a source to read its excerpt.
- Click the microphone once and speak. The app sends the question when you pause, shows what it heard, answers aloud and listens again. **Tạm dừng** mutes the microphone, **Ngắt** stops the current answer.
- Use the buttons below a reply to copy it or read it aloud. Use the three-dot menu on a history row to rename or delete the conversation.

Mock mode uses a fixed transcript, example passages and prerecorded replies. Pilot mode uses the same sample transcript and passages, with live Qwen and Piper inference. Complete voice evaluation requires the remaining modules and the reviewed dataset.

Real mode (`--mode real`) uses TV3 retrieval over `artifacts/indexes/corpus_v1-m3-v1/`. Build it from the private corpus first (see the [TV3 handover](docs/handover/tv3.md)). The index and E5 model load in the background at start-up and `/api/health` reports `rag.state` (`loading`, `ready`, `failed`).

Add `--asr real` to use the TV2 Whisper ASR for voice in mock or pilot mode (install the `asr` extra first). See the TV6 handover for latency measurement and the end-to-end tests.

`configs/app.yaml` sets the port, per-stage timeout, retrieval depth and local database/log paths. Mock, pilot and real runs use separate histories and logs. See [TV6 handover](docs/handover/tv6.md) for the local Qwen/Piper setup and how to try the pilot.

## Ownership

| Owner | Source | Configuration | Evaluation |
|---|---|---|---|
| TV1 Audio/VAD | audio/ | audio.yaml | vad/ |
| TV2 ASR | asr/ | asr.yaml | asr/ |
| TV3 RAG | rag/ | rag.yaml | retrieval/ |
| TV4 LLM/QA | llm/ | llm.yaml | qa/ |
| TV5 TTS | tts/ | tts.yaml | tts/ |
| TV6 Integration | common/, agent/, storage/, api/, ui/ | app.yaml, experiment.yaml | e2e/ |

All packages live under `src/voicerag/`. Read `docs/interfaces.md` before implementing service.py. See `docs/architecture.md` and `docs/handover/tvN.md` for handover requirements.

## Collaboration

Branch from main: `feature/tv1-audio`, `feature/asr`, `feature/tv3-rag`, `feature/tv4-llm`, `feature/tv5-tts`, `feature/tv6-integration`.
Open a PR with code, config, tests, sample I/O, benchmark instructions/results and handover notes. TV6 coordinates shared schemas, dependencies and CI. Do not push directly to main after initial setup.

## Data & experiments

Use the 11 course lectures internally. Do not redistribute them or personal recordings without authorization. See `data/README.md`. Actual datasets, index files, checkpoints and runs are ignored by default. Keep model identifiers/revisions in `models/manifest.json`; no weights in Git.

B0 clean text, B1 actual ASR transcript, B2 query repair are required; B3 fine-tuned retriever and B4 combined are optional. Keep test labels outside inference. Results belong under `artifacts/runs/<run_id>/`.

Run the B0–B2 smoke test with `python scripts/run_experiment.py --mode mock`. Run details, grouped scores and the input manifest are written under `artifacts/runs/`. The mock results are synthetic. See [TV6 handover](docs/handover/tv6.md) for real-data validation, baseline interpretation and latency export. `build_index.py` and model setup still depend on module handover.

TV3 has implemented `build_index.py` and `benchmark_retrieval.py`. Install the
base test requirements plus `requirements-rag.txt` for standalone retrieval;
`requirements-rag-integration.txt` supplies the private TV6 harness dependencies.
CPU Torch setup, the pinned model download and private corpus instructions are
in [TV3 handover](docs/handover/tv3.md). The initial `requirements.txt` alone
installs the scaffold tests, not the RAG model runtime.

See [the final requirements audit](docs/handover/tv3-final-audit.md) for verified
scope, dependency profiles and pending real-data/reviewer gates.
