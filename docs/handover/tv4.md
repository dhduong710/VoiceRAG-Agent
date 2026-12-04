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
- Actual CPU/GPU results, exact runtime revision and reviewer: pending local pilot.

## Step 1 — Local LLM Integration Results

### Environment

- OS: Ubuntu 22.04 (WSL2)
- Python: TODO
- GPU: TODO
- CUDA Toolkit: 12.6
- Inference engine: llama.cpp
- llama.cpp revision: TODO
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

- Unit tests: TODO
- CPU inference: TODO
- GPU inference: TODO
- Model checksum verification: TODO

### Performance

| Metric | CPU | GPU |
|---|---:|---:|
| Successful requests | TODO | TODO |
| p50 latency (ms) | TODO | TODO |
| p95 latency (ms) | TODO | TODO |
| Effective throughput (tokens/s) | TODO | TODO |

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

Reviewer: TODO
## Step 2 — General Q&A prompt pilot

- `prompts.py` builds separate system/user messages; `prompt_templates/general.py` freezes baseline_v1 (exact Step 1) and candidate general_v2. No change to model or sampling config.
- `general.py: answer_general(query, backend, profile, cancel_token)` is a standalone internal helper; shared `service.py` still pending explicit route contract. No history, RAG, query repair or automatic routing yet. The helper returns GenerationResult, not a fabricated document citation.
- `python scripts/demo_llm.py --profile general_v2 --question 'CNN là gì?'` (use baseline_v1 to reproduce Step 1).
- `python scripts/benchmark_llm_pilot.py` still uses exact baseline_v1.
- `python scripts/benchmark_general_qa.py --device gpu --repeats 3 --out artifacts/runs/tv4_step2_gpu` compares two prompts on 16 development questions; 96 attempts plus two warmups. Start the same llama-server as Step 1.
- Review randomized `review.csv` according to `evaluation/qa/general_pilot_rubric.md`; then `python scripts/benchmark_general_qa.py --score --out artifacts/runs/tv4_step2_gpu`.
- Report accuracy and voice pass rate separately from technical success; retain all outputs. Step 2 quality and measured performance pending real local inference. No held-out QA or ASR robustness conclusion.
- Step 1 environment/benchmark TODO values above still require actual local logs. This patch does not fabricate them.
