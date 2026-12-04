# TV4 — LLM & QA

Scope: routing, query repair, grounding, 200 QA, shared history.
Source: src/voicerag/llm; evaluation/qa/.

## Handover checklist
- [ ] Owner / commit / model revision
- [ ] Setup, dependencies, model/data download
- [ ] Standalone run, sample I/O and unit tests
- [ ] API, errors, device/config assumptions
- [ ] Dataset/artifact paths, metrics and benchmark command
- [ ] Limitations, integration notes, reviewer

## Day 1 — local LLM pilot

- Qwen3-1.7B, ggml-org/Qwen3-1.7B-GGUF, Q4_K_M, Apache-2.0.
- Expected file SHA256: d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5.
- Download file to `models/llm/Qwen3-1.7B-Q4_K_M.gguf` from the model repository; do not commit it.
- Build llama.cpp separately following its official build guide. Record `git rev-parse HEAD` in pilot results.
- Install `requirements.txt`, `requirements-tv4.txt`, and `pip install -e .`.
- Start local `llama-server -m <gguf-path> --alias qwen3-1.7b --host 127.0.0.1 --port 8080 -c 4096 -np 1 -ngl 0 --jinja` (CPU); use CUDA build and `-ngl 99` for GPU pilot.
- Run `python scripts/demo_llm.py --question 'CNN là gì?'` or interactive demo. Each question is independent.
- Run `python -m pytest -q`. Tests mock transport; they do not verify actual model quality.
- `LocalLLMBackend.generate(messages, cancel_token=None)` is internal; shared service interfaces are unchanged.
- Synchronous call must run off the event loop. Cancellation discards stale output before/after request, not native inference; timeout is a socket timeout, not guaranteed end-to-end deadline. Do not start another heavy GPU task until old inference stops.
- Generation config in `configs/llm.yaml` is provisional; context size/model path must match server startup. No RAG, routing, memory, grounding, streaming or QA evaluation implemented yet.
- Step 1 CPU/GPU benchmark files not supplied; CUDA inference smoke test observed earlier. Runtime revision confirmed in Step 2. Independent human reviewer not supplied.

## Step 1 — Local LLM Integration Results

### Environment

- OS: Ubuntu 22.04 (WSL2)
- Python: 3.10.12 (Step 2 environment)
- GPU: RTX 3060, 6144 MiB (Step 2 environment)
- CUDA Toolkit: 12.6
- Inference engine: llama.cpp
- llama.cpp revision: ee4671584cbb7da8a281e7ee846c61083fb63f58 (build 12949; Step 2 environment)
- Model: Qwen3-1.7B
- Quantization: Q4_K_M
- Model path: `models/llm/Qwen3-1.7B-Q4_K_M.gguf`
- Context size: 4096
- Thinking mode: disabled

### Implementation

- Local HTTP inference backend.
- YAML-based generation configuration.
- Standalone single-turn LLM demo.
- CPU and GPU inference support.
- Request timeout and error handling.
- Cooperative cancellation checks before and after generation.
- Automated pilot benchmark.

### Validation

- Unit tests: 13 passed on Step 1 source snapshot; 22 passed on Step 2 (local and independent)
- CPU inference: benchmark evidence not supplied
- GPU inference: smoke test observed; 96 successful Step 2 requests with GPU operator label
- Model checksum verification: matches expected SHA256 in Step 2 environment

### Performance

| Metric | CPU | GPU |
|---|---:|---:|
| Successful requests | Not supplied | Not supplied |
| p50 latency (ms) | Not supplied | Not supplied |
| p95 latency (ms) | Not supplied | Not supplied |
| Effective throughput (tokens/s) | Not supplied | Not supplied |

### Known Limitations

- Some domain-specific questions produce incorrect or ambiguous answers.
- Prompt engineering has not yet been optimized.
- No conversation memory, routing, query repair, or RAG integration.
- No streaming generation or time-to-first-token measurement.
- Cancellation discards stale results but does not guarantee immediate termination of native inference.
- Pilot latency results are not equivalent to end-to-end voice-agent latency.

### Reproduction

Run `python scripts/demo_llm.py` for standalone inference.

Run `python scripts/benchmark_llm_pilot.py --device gpu --repeats 3 --out artifacts/runs/tv4_step1_gpu` after starting the CUDA llama-server.

Benchmark outputs are stored locally under `artifacts/runs/`.

Reviewer: AI-assisted development review; no independent human review recorded.
## Step 2 — General Q&A prompt pilot

- `prompts.py` builds separate system/user messages; `prompt_templates/general.py` freezes baseline_v1 (exact Step 1) and candidate general_v2. No change to model or sampling config.
- `general.py: answer_general(query, backend, profile, cancel_token)` is a standalone internal helper; shared `service.py` still pending explicit route contract. No history, RAG, query repair or automatic routing yet. The helper returns GenerationResult, not a fabricated document citation.
- `python scripts/demo_llm.py --profile general_v2 --question 'CNN là gì?'` (use baseline_v1 to reproduce Step 1).
- `python scripts/benchmark_llm_pilot.py` still uses exact baseline_v1.
- `python scripts/benchmark_general_qa.py --device gpu --repeats 3 --out artifacts/runs/tv4_step2_gpu` compares two prompts on 16 development questions; 96 attempts plus two warmups. Start the same llama-server as Step 1.
- Review randomized `review.csv` according to `evaluation/qa/general_pilot_rubric.md`; then `python scripts/benchmark_general_qa.py --score --out artifacts/runs/tv4_step2_gpu`.
- Report accuracy and voice pass rate separately from technical success; retain all outputs. Step 2 quality and measured performance completed below. No held-out QA or ASR robustness conclusion.
- Step 1 benchmark outputs were absent from the submission. No CPU/GPU speedup claim.

### Step 2 result and decision (2026-12-04)

Run: `tv4_step2_gpu_20261204_091758`; 16 development questions, three fixed-seed repeats each, 48 attempts per profile. Raw predictions/review IDs matched; AI-assisted scoring using the frozen rubric (not independent human evaluation). All 96 requests succeeded; 22 unit tests passed on WSL and independent review.

| Metric | baseline_v1 | general_v2 |
|---|---:|---:|
| Full correct rate | 31.25% | 18.75% |
| Normalized accuracy | 43.75% | 50.00% |
| Voice pass rate | 62.50% | 43.75% |
| p50 latency (ms) | 753.71 | 1388.12 |
| p95 latency (ms) | 1685.30 | 2409.35 |
| Effective tokens/s | 114.20 | 114.18 |
| Mean prompt tokens | 76 | 285 |
| Length stops | 0 | 6 |

Decision: do not promote general_v2; use baseline_v1 as provisional default for Step 3, retain both frozen profiles. Neither prompt is production-quality. general_v2 improves partial academic answers but degrades full correctness and voice suitability; both fail CNN news and sky questions under strict rubric. Future domain RAG is needed; consider a compact prompt/model comparison separately. No held-out or B0-B2 claim. GPU log lacks explicit layer-offload lines; environment collected after server stopped (health refused, VRAM 0). Step 1 benchmark still missing.

## Step 3 — Conversation memory (implementation; local inference pending)

`memory.build_context` receives prior committed user/assistant pairs scoped by TV6 to one conversation. It rejects malformed history; empty interrupted pairs are omitted. Interrupted assistant text must already contain only confirmed played segments. It cannot infer playback from text or access SQLite. `conversation.answer_conversation` keeps up to six latest pairs, with server template/tokenizer counting, 256 output tokens (from config), and 128 safety tokens; current query is never silently truncated. Actual usage is checked after generation. Server context must match the configured context size; tokenizer API failures fail closed. No global history. Standalone text demo `python scripts/demo_conversation.py`; `/reset` and `/exit`. No actual voice playback or persistence.

Run `python scripts/benchmark_memory.py --repeats 3 --out artifacts/runs/tv4_step3_gpu` with the same local model and selected baseline_v1. Synthetic 12-case fixed-history paired development pilot, 72 attempts, same generation config in both arms. No-memory control also counts tokens. Latency includes context selection; generation_ms is separately logged. Review rubric same 0–2/0–1 as Step 2; review both arms against full scenario. Real results pending. Shared service, schemas and storage unchanged. No actual ASR/RAG or Text/Voice integration claim.
