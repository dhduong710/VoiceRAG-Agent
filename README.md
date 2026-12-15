# VoiceRAG

A local Vietnamese AI assistant for text and voice conversations, with retrieval-augmented answers and source citations. Built for the IT3320E Introduction to Deep Learning project at HUST; the product UI uses neutral VoiceRAG branding.

## Quality Upgrade — local team release

Recommended: **`quality-gpu`** (Whisper Turbo + contextual hotwords, Qwen3-4B, Quality Policy, improved Piper pronunciation and scrollable voice transcript). CPU-only `lightweight` and model-free `mock` profiles are also available. No cloud deployment or paid inference server is required.

**New members:** follow [Local Release & Team Handover](docs/quality_upgrade/P6_team_release.md) for environment, pinned model downloads, authorized index transfer, llama.cpp and verification. On the already prepared owner machine:

```bash
bash scripts/team_release/run.sh quality-gpu
```

For UI/API fixtures only, `bash scripts/team_release/setup.sh mock` and `bash scripts/team_release/run.sh mock`. Open http://127.0.0.1:8000. All profiles are local-only. Do not expose ports to the Internet.

The architecture, quick start and evaluation below describe the **historical original release**, retained for reproduction; use the team guide for the upgraded configuration and P5 results.

## Features

- Text chat and turn-based hands-free voice: speech detection, transcription, response, speech playback, then listening again.
- General conversation and document QA over a local lecture index, with expandable citations.
- Shared SQLite conversation history, rename/delete, light/dark theme and manual interruption.
- Local models; no remote LLM API required. Internet access is needed for initial model/dependency downloads.

## Architecture

```text
Browser (text / microphone, WebSocket)
  -> Silero VAD -> faster-whisper small (ASR)   [voice only]
  -> Orchestrator / conversation history
  -> General QA or multilingual-E5-small + FAISS -> Qwen3-1.7B
  -> Piper Vietnamese TTS                     [voice only]
  -> Playback / acknowledgement / listen again
```

The tested interactive profile uses CPU Silero, E5 and Piper; CUDA Whisper small (`int8_float16`) and GPU-offloaded Qwen3 Q4_K_M through llama.cpp. CPU ASR is a manual fallback. Manual interruption is supported; automatic voice barge-in and full-duplex conversation are not claimed. Experimental query repair is evaluated separately, not enabled as the default interactive policy.

## Quick start — existing WSL installation

From the repository root, in two terminals:

```bash
source .venv/bin/activate
# If the binary is elsewhere, export LLAMA_SERVER=/absolute/path/to/llama-server.
bash scripts/start_llm.sh
```

```bash
bash scripts/start_voicerag.sh cuda
```

Open <http://127.0.0.1:8000>. Use `bash scripts/start_voicerag.sh cpu` for CPU ASR (LLM remains on its separately configured device). The default demo database is `runtime/hust_demo.sqlite3`; override it using `VOICERAG_DB` for an empty history. Model readiness is visible at `/api/health`. Do not start a duplicate server on an occupied port.

For a new installation, including private corpus/index provisioning, CPU PyTorch, CUDA prerequisites, models and tests, follow [the release setup guide](docs/release/setup.md). The already working environment does not need reinstalling. A mock demo with no model inference is also available via `python scripts/run_local.py --mode mock` after installing the project and required test/audio dependencies.

## Evaluation summary

Internal question-held-out evaluation with one actual speaker, two readings per question, clean/20 dB/10 dB audio, and provisional evidence. B0 = clean question; B1 = raw ASR; B2 = ASR with query repair for retrieval.

| Test metric | B0 | B1 | B2-v2 |
|---|---:|---:|---:|
| Hit@5 | 91.67% | 28.13% | 28.13% |
| Recall@5 | 87.15% | 25.87% | 25.87% |
| MRR@5 | 0.7882 | 0.2050 | 0.2050 |
| Strict QA correctness (AI-assisted) | 56.25% | 9.72% | 9.72% |

Repair v2 improved development retrieval, but **did not improve held-out test metrics**. We retain the negative result and do not tune on test. In the 12-turn deployment pilot per profile, median time from end-input to first audio event fell from 2.73 s (CPU ASR) to 1.79 s (CUDA ASR); this is not full microphone-to-speaker latency.

See [results and limitations](docs/release/results.md) and [research replay source archive](scripts/research_replay/README.md). Source-only replay files do not include private receipts or data, and cannot reproduce the historical runs by themselves.

## Verification and handover

```bash
python -m pip check
python scripts/check_scaffold.py
python -m pytest -q -rs tests/unit tests/integration
python -m pytest -q -rs tests/browser
python scripts/audit_release.py
```

Use Node.js 22 and Playwright Chromium for browser tests. The Step 11C local reports recorded 497 unit/integration passes, five optional snapshot skips, and seven browser passes in a separate run after the fixture fix. Browser round trip uses a fake microphone and mock services; separate real-model E2E verified backend integration on CUDA.

- [Release setup](docs/release/setup.md)
- [Acceptance and release checklist](docs/release/checklist.md)
- [Architecture](docs/architecture.md) and [interfaces](docs/interfaces.md)
- [Data handling](data/README.md) and [model manifest](models/manifest.json)
- [Module handovers](docs/handover/)

## Privacy

Keep private lecture PDFs, personal audio, QA labels, model weights, indexes, databases, manifests/receipts containing private IDs, and run logs outside Git. `data/`, `models/`, `artifacts/` and `runtime/` are ignored except documentation and placeholders. The release audit is a path/size check of the Git index, not a content, secrets, licensing or history audit. Review staged changes before committing; share authorized private bundles separately. The app is intended for local use on loopback; do not expose it to the public Internet without authentication, transport security and a separate security review.
