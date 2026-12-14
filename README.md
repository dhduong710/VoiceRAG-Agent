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

Real mode (`--mode real`) answers from the lecture slides. It needs a local index of the private lecture PDFs, so follow [Run the real system from scratch](#run-the-real-system-from-scratch). The index and E5 model load in the background at start-up and `/api/health` reports `rag.state` (`loading`, `ready`, `failed`).

Add `--asr real` to use the TV2 Whisper ASR for voice in mock or pilot mode (install the `asr` extra first). See the TV6 handover for latency measurement and the end-to-end tests.

`configs/app.yaml` sets the port, per-stage timeout, retrieval depth and local database/log paths. Mock, pilot and real runs use separate histories and logs. See [TV6 handover](docs/handover/tv6.md) for the local Qwen/Piper setup and how to try the pilot.

## Run the real system from scratch

This runs the whole pipeline with real models: Whisper (speech to text), multilingual-e5-small + FAISS (search in the lectures), Qwen3-1.7B (answer) and Piper (voice). The commands below are for Windows PowerShell and were checked on Windows 11 with Python 3.13 (CI uses Python 3.10). On Linux or WSL use `source .venv/bin/activate` and `python` instead of `.\.venv\Scripts\python.exe` (this path was not tested here). Everything runs on CPU, and the models need a few GB of free disk.

Start with `main` or any branch that contains `feature/tv6-integration`:

```powershell
git clone https://github.com/dhduong710/VoiceRAG-Agent.git
cd VoiceRAG-Agent
git checkout feature/tv6-integration
```

**1. Python environment.** Install CPU PyTorch first, with exactly this version, then the project:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[asr,tts,tts-api]" huggingface_hub -r requirements.txt -r requirements-tv4.txt -r requirements-audio.txt -r requirements-rag.txt
```

**2. Models.** Never committed; each download checks its pinned revision or hash.

```powershell
# Qwen3-1.7B Q4_K_M (about 1.1 GB), Whisper small, Piper vi_VN-vais1000-medium
.\.venv\Scripts\python.exe scripts/setup_models.py
# multilingual-e5-small for retrieval (about 470 MB, cached under models/rag/hub)
.\.venv\Scripts\python.exe scripts/smoke_rag_m1.py --download-model
```

**3. llama.cpp server.** Download `llama-b12864-bin-win-cpu-x64.zip` from the [llama.cpp b12864 release](https://github.com/ggml-org/llama.cpp/releases/tag/b12864) and unzip it outside the repository. Leave this terminal open:

```powershell
<unzipped folder>\llama-server.exe -m models\llm\Qwen3-1.7B-Q4_K_M.gguf --alias qwen3-1.7b --host 127.0.0.1 --port 18080 -c 4096 -np 1 -ngl 0 --jinja
```

Check it with `curl http://127.0.0.1:18080/health`, which should return `{"status":"ok"}`.

**4. Lecture PDFs.** The 11 lecture PDFs are private course material and are not in Git. Ask a team member for them. They add up to 658 pages. Put them in `data/corpus/raw_docs/local_pdfs/` (ignored by Git) and create `data/sources/source_registry.csv` (also ignored), one row per PDF. For example, for `L1_Intro_to_Deep Learning_en.pdf`:

```csv
source_id,relative_path,title,document_version,permission,status
lec01,L1_Intro_to_Deep Learning_en.pdf,Lecture 1,v1,internal course use,approved
```

Use `lec02`, `lec04` and so on for the other files, keeping the lecture numbers from the file names. `status` must be `approved`, otherwise the file is skipped.

**5. Build the corpus and the index.**

```powershell
.\.venv\Scripts\python.exe scripts/prepare_corpus.py --registry data/sources/source_registry.csv --source-dir data/corpus/raw_docs/local_pdfs --out data/corpus/builds/corpus_v1-local --scope official --corpus-id corpus_v1
.\.venv\Scripts\python.exe scripts/validate_corpus.py --corpus-dir data/corpus/builds/corpus_v1-local --source-dir data/corpus/raw_docs/local_pdfs
```

Expect `11 documents, 658 pages, 660 chunks`. Open `data/corpus/builds/corpus_v1-local/manifest.json` and copy its `corpus_hash`. Then copy `configs/rag.yaml` to `runtime/rag.local.yaml` (the `runtime/` folder is ignored by Git) and change three lines. Do not edit `configs/rag.yaml`, its hash belongs to the original TV3 corpus:

```yaml
corpus_dir: data/corpus/builds/corpus_v1-local
corpus_hash: <the corpus_hash from manifest.json>
index_dir: artifacts/indexes/corpus_v1-local
```

```powershell
.\.venv\Scripts\python.exe scripts/build_index.py --config runtime/rag.local.yaml
.\.venv\Scripts\python.exe scripts/check_rag_ready.py --config runtime/rag.local.yaml
```

The first command should end with `BUILT | 660 vectors`, the second with `"status": "ready"`.

**6. Start the app** in a second terminal, in the repository root. `VOICERAG_RAG_CONFIG` must be an absolute path:

```powershell
$env:VOICERAG_RAG_CONFIG = (Resolve-Path runtime/rag.local.yaml).Path
.\.venv\Scripts\python.exe scripts/run_local.py --mode real --llm-url http://127.0.0.1:18080 --port 8000
```

Open http://127.0.0.1:8000 (the microphone only works on `localhost`/`127.0.0.1` or https; it was not tested for this guide). The first start takes about 10 seconds to load Whisper and the index. `http://127.0.0.1:8000/api/health` should show `"rag": {"state": "ready", "rows": 660}`. Then ask `Theo tài liệu, overfitting là gì?`. The answer should cite Lecture 1, page 9. The badge at the bottom left shows the answering model, and hovering it lists every model in use.

If something fails:

| Symptom | Cause and fix |
|---|---|
| `rag.state` is `failed` or `/api/health` shows a `MODEL_UNAVAILABLE` error | The index is missing, or `VOICERAG_RAG_CONFIG` is not set or is not an absolute path. Repeat step 5 and step 6. |
| Answers say the model is unavailable | `llama-server` is not running on port 18080. Repeat step 3. |
| `corpus hash` mismatch when building the index | `corpus_hash` in `runtime/rag.local.yaml` was not copied from your own `manifest.json`. |
| Wrong page count in step 5 | The PDFs are another version of the slides. Real mode still works, answers cite your own pages. |
| First answer takes more than 10 seconds | Normal on CPU while the models warm up. A stage times out at 60 seconds. |

Known limits: there is no relevance cutoff yet (`min_score: null`), so a question outside the lectures can still get the nearest slide as a source. Real mode has no public demo, because the lecture index cannot be shipped in a public image.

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
