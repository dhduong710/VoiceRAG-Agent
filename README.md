# VoiceRAG-Agent

An Intelligent Speech-to-Speech Conversational AI System with Retrieval-Augmented Generation (IT3320E).

**Status:** The ASR service can transcribe completed speech segments and run standalone benchmarks. The voice application and the other model services are in the development scaffold.

## Local setup (Ubuntu / WSL, Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e ".[asr]"
python -m pytest -q
python scripts/check_scaffold.py
```

The ASR extra installs the dependencies for speech recognition and its benchmark. See [ASR progress and setup](docs/handover/tv2-progress.md) for the service contract and benchmark commands. Module owners propose model-specific dependencies via reviewed PRs. Never commit downloaded weights, environments, raw data, or runtime logs.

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

Branch from main: `feature/tv1-audio`, `feature/tv2-asr`, `feature/tv3-rag`, `feature/tv4-llm`, `feature/tv5-tts`, `feature/tv6-integration`.
Open a PR with code, config, tests, sample I/O, benchmark instructions/results and handover notes. TV6 coordinates shared schemas, dependencies and CI. Do not push directly to main after initial setup.

## Data & experiments

Use the 11 course lectures internally. Do not redistribute them or personal recordings without authorization. See `data/README.md`. Actual datasets, index files, checkpoints and runs are ignored by default. Keep model identifiers/revisions in `models/manifest.json`; no weights in Git.

B0 clean text, B1 actual ASR transcript, B2 query repair are required; B3 fine-tuned retriever and B4 combined are optional. Keep test labels outside inference. Results belong under `artifacts/runs/<run_id>/`.

The planned `run_local.py`, `validate_data.py`, `build_index.py` and `run_experiment.py` are intentionally unimplemented until their owners deliver them.
