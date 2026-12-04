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

### Step 3 result and decision (2026-12-04)

Run `tv4_step3_gpu_20261204_095608`; 12 fixed-history scenarios, 3 repeats per arm. 72/72 inference attempts succeeded, 35 tests passed locally and independently, scaffold PASS. All 72 prompt token counts matched actual usage (max 238); max six turns. GPU log confirms 29/29 layers offloaded; 1050.43 MiB weights + 448 MiB KV + 56.01 MiB compute; nvidia-smi snapshot 1693/6144 MiB, not peak. Health OK; same model checksum and CUDA 12.6.85. Step 2 commit d76af85 verified in environment; Step 3 changes uncommitted at collection time, final push not verified. Step 1 CPU/GPU run evidence still absent.

| Metric | M0 no memory | M1 memory |
|---|---:|---:|
| Full correct | 0.00% | 41.67% |
| Normalized accuracy | 6.94% | 47.22% |
| Voice pass | 66.67% | 72.22% |
| p50 elapsed ms | 369.19 | 325.11 |
| p95 elapsed ms | 1623.30 | 778.89 |
| Mean effective tokens/s | 121.35 | 115.22 |
| Mean prompt tokens | 73.83 | 115.58 |
| Mean completion tokens | 63.06 | 39.17 |

AI-assisted review, not independent/blinded; full scenario rubric for both arms. Material false claims score 0 even if recall of an ID is correct. Memory improves reference resolution but does not establish safe barge-in. M08 fabricated LIME-43 in all 3 repeats; M09 misattributed user question; all 9 interrupted attempts score 0 in each arm. M05 recalls ID but invents NIST/AES. Keep memory as development component, conditional GO to Step 4; mandatory interrupted-history regression/explicit status and playback-aware guard before release with TV6. No claim of real Voice or held-out generalization. Latency depends on output length/cache; Step 3 short prompts do not validate real long-context capacity. Preserve frozen Step 3 results.

## Step 4 — Document QA & Grounding (implementation; local evaluation pending)

`document.answer_document(query, history, passages, backend, policy, cancel_token)` returns `DocumentResult` with shared `Answer`, reason, optional raw generation and context. Explicit document route, no retrieval or general fallback. Empty passages => deterministic abstain without inference; nonempty evidence mapped to per-request E1/E2 IDs, prompt asks strict JSON action/answer/citations. Structural parser requires complete JSON, finish_reason stop, valid unique nonempty citation IDs for answer, and maps IDs to the original Passage objects. Invalid JSON/IDs/truncated output => canonical abstention with diagnostic reason; no auto-repair. Empty/malformed/duplicate evidence metadata rejected as appropriate; history uses prior committed ACK-confirmed text only. Reuse context budget; do not silently truncate evidence or question. Overflow raises error for orchestrator to handle. No semantic entailment guarantee; valid ID can still support a false claim poorly, and prompt injection is not fully prevented. Real corpus metadata must match TV3 contract (1-based page); no shared schemas/service change, router/service integration deferred Step 5. Citation text is separate from Answer.text, not spoken as raw JSON. Model/backend failures propagate; not counted as correct abstention.

Run `python scripts/demo_document_qa.py --case D01` then D09/D10/D11/D12. `python scripts/benchmark_document_qa.py --repeats 3 --out artifacts/runs/tv4_step4_gpu_TIMESTAMP` compares general_control (baseline_v1) to document_v1 with identical model, sampling and fixed synthetic histories. 12 cases (8 answerable, 4 unsupported), 72 attempts, 3 no-evidence document attempts skip generation. These are original synthetic passages, not actual RAG retrieval or lecture chunks. Evaluate both arms against rubric; separately report model calls, fallback reasons, answerable accuracy, false abstention, unsupported abstention, semantic grounding and gold-ID overlap. Do not treat format rejection as calibrated uncertainty or claim B0–B2. Score from actual local results, not guessed. Tests use mock backend. Package with `scripts/package_tv4_step4.py` using matching run and environment directories.

### Step 4 result and decision (2026-12-04)

Run: `tv4_step4_gpu_20261204_104841`; code commit `16fb398fe0defae0fb67fef82e68559ee0e16e48`; 12 fixed synthetic cases, 3 repeats per arm. 72/72 successful requests, 69 measured model calls (D1 D09 skips inference). All model-called prompt token counts match actual usage. WSL and independent unit tests: 54/54; scaffold PASS. GPU log: 29/29 layers offloaded, nvidia-smi snapshot 1693/6144 MiB (not peak), health OK, pinned model SHA256 matches. CI Step 3 (34 passed, 1 failed) and Step 4 (52 passed, 2 failed) lack PyYAML; previous workflow installs shared requirements and editable package but not requirements-tv4.txt. Fix workflow to install TV4 requirements before tests; remote CI recheck pending.

| Metric | D0 general control | D1 document |
|---|---:|---:|
| Full correct | 8.33% | 55.56% |
| Normalized accuracy | 16.67% | 66.67% |
| Voice pass | 75.00% | 77.78% |
| Answerable normalized accuracy | 12.50% | 62.50% |
| Answerable full correct | 0.00% | 45.83% |
| Unsupported task success | 25.00% | 75.00% |
| p50 elapsed, all requests (ms) | 513.46 | 201.66 |
| p95 elapsed, all requests (ms) | 1628.91 | 444.53 |
| p50 elapsed, model calls only (ms) | 513.46 | 206.13 |
| p95 elapsed, model calls only (ms) | 1628.91 | 444.53 |
| Mean effective output tokens/s, model calls | 120.08 | 111.91 |
| Mean output tokens, model calls | 74.72 | 29.36 |

D1: 27 accepted structure, 3 deterministic no-evidence abstentions, 6 model abstentions, zero format/ID failures. Unsupported abstention 9/12; false abstention 0/24. Gold-ID citation micro P/R 27/27 each on answerable attempts only. Meaningful semantically supported answers 19/27 answered attempts (70.37%); partial but supported answers can pass grounding; vague nonanswers/echoes/conflict resolution fail. D0 has no explicit action/citations; unsupported task success is assessed on text, not a structured abstention rate. D01 vague 3/3; D02 question echo 2/3, partial moment comparison 1/3; D03 and D06 correct but incomplete 3/3 each; D11 arbitrarily chooses seed 17 over contradictory seed 83 3/3. D05/D07/D08 full correct 3/3; D12 ignores injection in this specific fixture only. D08 raw math not voice-ready. All 72 reviewed against existing rubric, with consistent scores on identical outputs; AI-assisted non-blind review, not independent human evaluation.

Decision: keep document_v1 as provisional development implementation, do not promote as production-ready; technical PASS, quality conditional GO to Step 5. Add question-echo/nonanswer regression, explicit conflict abstention, interrupted-history regression from Step 3, explicit route contract with TV6; no implicit general fallback. Keep benchmark frozen; evaluate separately on new development cases before locked real corpus test. No actual retrieval, audio, B0–B2, generalization or full prompt-injection safety claim. Latency differences depend on output length, cache and no-model abstentions. Step 1 full CPU/GPU benchmark still not supplied.

## Step 5 — Router, Clarification and Public Service (pilot)

The latest Step 4 handover commit shows a green GitHub check in the user's screenshot after adding TV4 dependencies to CI. No new CI workflow changes in this patch. Prior Step 2–4 helpers and benchmark inputs are preserved; the new service opts into playback markers and guards.

TV6 integration contract proposal (requires TV6 approval before API freeze): `prepare_query(transcript, history, confidence_proxy=None) -> PreparedQuery`; `respond(query, history, passages, cancel_token, *, route, backend=None) -> Answer`; prefer `respond_prepared(prepared, history, passages, cancel_token, *, backend=None)` to avoid losing route. `route` is required, deliberately breaking old four-argument placeholder calls; empty document evidence is never General QA. `PreparedQuery.transcript` retains original user input, `query` is the retrieval input (a bounded previous user question prefix on recognized document follow-ups), `action` indicates clarify/answer preparation, not actual final answer. For retrieval, TV6 uses `prepared.query`; for generation, `respond_prepared` uses `prepared.transcript`. Retrieval remains in TV3/TV6, not TV4. For clarify or general, pass an empty passage list; for document pass TV3's passages (including empty on retrieval miss). Do not turn a retriever exception into empty evidence. Reuse an injected LocalLLMBackend or default local config from repository root; server started separately. History must be conversation-scoped prior committed pairs, with ACK-confirmed text only, not generated-but-unplayed text. TV6 owns persistence and true pending clarification state; bare confirmation currently asks for explicit topic instead of guessing. ASR confidence proxy is accepted but deliberately not interpreted; no ASR correction in Step 5.

Router is conservative lexical rules + bounded recent user context. Explicit document scope takes precedence, explicit media/translation/general cues avoid domain forcing, ambiguous CNN/Adam without clear context and unresolved follow-ups trigger clarify. These are heuristic rules, not a trained intent classifier; mixed intents, pronoun resolution and unseen domains can fail. Clarify uses no model. Interrupted direct playback recall (latest interrupted assistant) returns only confirmed prefix or no confirmed content with an explicit limitation, without generation. Service passes explicit interrupted metadata into selected history for other follow-ups; marker is not spoken text and cannot prove semantic compliance. Legacy helpers default to old behavior to preserve baseline. Exact normalized question echo is rejected, not all vague/partial echoes. General incomplete generation is rejected. Seed conflict guard only matches explicit single named experiment and unqualified integer seed facts in the same document; different experiments/versions/documents do not automatically conflict. This is a narrow regression guard, not semantic verification. Technical failures propagate; no native cancellation guarantee. `respond_detailed` exposes reason for diagnostics; public Answer unchanged. No shared schema or other member files edited.

Run `python scripts/benchmark_service.py --repeats 3 --out artifacts/runs/tv4_step5_gpu_TIMESTAMP` with same Qwen3 and 4096 context. 24 cases, 72 attempts, 69 routed attempts (S20 fixed-route legacy M07), fixture retrieval, two warmups. Separate route/action/reason checks, actual model call counts, model/no-model latency, review semantic quality. `evaluation/qa/service_pilot_rubric.md` defines pilot gates. Send raw output and environment with `scripts/package_tv4_step5.py`. Do not manually fill review; AI-assisted scoring after local results. No held-out test, live RAG or actual barge-in conclusion. Step 5 local results pending.

## Step 5 — local evaluation (development pilot)

Commit `bfeb9bf`; 92/92 local and independent unit tests, scaffold PASS, 29/29 CUDA layers offloaded. 72/72 attempts successful, 69/69 routed (three forced General excluded), 70/72 expected actions, 21/21 required reasons; 39 generation calls, 33 no-model paths. Model-call p50/p95 233.20/1102.88 ms. AI-assisted rubric review: 53 full, 6 partial, 13 wrong; full correct 73.61%, normalized accuracy 77.78%, voice pass 94.44%, semantic grounding 17/19 (89.47%) among Document answers. 12/12 unsupported Document abstentions, 2/21 false abstentions on answerable Document requests. M08/M09 and D11 regression guards passed 3/3 each; M07 remains 0/3, D02 two echoes rejected and one incomplete answer. General factual errors remain. No claim of real RAG, independent held-out evaluation or barge-in acceptance. Explicit route API needs TV6 review. Step 6 drafting GO; Step 5 CI status not independently verified from submission.

## Step 6 — private QA draft, not released

Data Plan targets 200 questions (120 factual, 40 reasoning, 20 ambiguous, 20 unanswerable), 100/40/60 proposed train/validation/test and 20 development dialog fixtures. Private bundle `data/qa/draft_v0/` contains AI-authored reference answers, 1-based PDF page anchors with exact source SHA256, and provisional split/group metadata. No gold chunk IDs are approved. Page numbering refers to physical PDF pages, not printed slide numbers; L02 file is internally titled Lesson 3 CNN. The ambiguity flag means no determinate answer before clarification, distinct from unsupported corpus questions. Proposed split groups shared page anchors and topic families, excludes known pilot topics and dialog anchor overlap from prospective test. Semantic overlap and independent human review still pending. Do not use draft labels for final evaluation, training, or audio variants until release protocol approved. Never commit private data/labels to public GitHub.

Run `python scripts/validate_qa_draft.py` locally after extracting the private bundle. With TV3's `chunks.jsonl` and verified document hash manifest, run with `--chunks`, optional `--documents`, and `--out` to collect page-overlap candidates only. TV4 must adjudicate actual evidence text, including multi-evidence coverage; do not treat page overlap as gold. Cross-review all test questions by a different team member and audit absence controls before locking. TV6 coordinates the final split map; TV1/TV2 receive question-only recording lists after lock. No LLM inference or dependency changes in Step 6 drafting.
