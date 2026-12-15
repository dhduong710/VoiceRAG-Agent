# Quality upgrade — Phase 1 (development only)

Base: `6d5dbd3d20a1d1f2b958aab14e35962b7afab53f`. Add-only changes; release configs and historical replay stay unchanged. No test split is run. Historical test is already disclosed, so final confirmation of a new method requires a fresh question-disjoint, independently reviewed holdout with additional speakers. Do not publish lecture PDFs, questions, evidence, audio, or private logs.

## A. ASR candidate selection

Stop the application and llama-server before GPU ASR benchmarks. Use the already working WSL venv; do not reinstall dependencies. Find the original human validation manifest (must have relative WAV paths, references, 40 IDs x 6 conditions, 240 rows). `find runtime data -type f -iname '*manifest*.csv'` helps locate it. Use the ASR input manifest, not a raw recording plan or a FLEURS manifest.

```bash
source .venv/bin/activate
export VAL_MANIFEST=/absolute/path/to/original/validation/asr_manifest.csv
python scripts/quality_upgrade/asr_sweep.py --manifest "$VAL_MANIFEST" --out artifacts/runs/quality_p1_asr
```

The five arms are small, small with course-vocabulary hotwords, turbo, turbo with hotwords, and PhoWhisper medium (community CT2 conversion). CUDA int8_float16, Vietnamese, beam 5, same samples. New Hub revisions are resolved and recorded before running. If a candidate cannot be downloaded or does not fit GPU, the sweep fails rather than silently switching devices. Use a new output path with `--arms small turbo` to isolate failures. Hotword arms are research-only, not yet application configs. Compare per-condition WER/CER, term recall when manifest supplies expected_terms, failure counts and warmed latency. No guaranteed improvement. Keep output private.

## B. Retrieval (run after A for small and strongest candidate)

Use the original aligned validation QA candidate JSONL (with proposed evidence IDs), not a draft missing labels. The script expects the original index/corpus and ASR run manifest. No gold IDs or clean reference are passed to the noisy-query branches.

```bash
export QA=/absolute/path/to/aligned/questions.jsonl
python scripts/quality_upgrade/retrieval_validation.py --questions "$QA" --audio "$VAL_MANIFEST" --asr artifacts/runs/quality_p1_asr/small/asr_outputs.jsonl --out artifacts/runs/quality_p1_retrieval_small
```

Repeat with the selected ASR arm in a new directory. Arms: clean dense, raw dense, historical alias v2 dense, raw char TF-IDF, raw dense+char RRF. Fusion is retrieval robustness, not a text correction; keep original transcript. Severe phonetic substitutions may require an explicit constrained repair method. No fine-tuning in Phase 1. Candidate selection only on validation. A new holdout is necessary before claiming generalization; previously disclosed test can only be reported as a historical comparison/diagnostic.

## C. LLM candidate (separate from ASR benchmark)

With baseline llama-server running, use existing fixed-evidence and general pilots, identical generation settings and one repeat. Stop the baseline server and then start the candidate server in another terminal; do not load both at once. The candidate GGUF comes from a community conversion of Qwen3-4B-Instruct-2507; setup resolves its revision and verifies SHA256 from Hub LFS metadata.

```bash
python scripts/benchmark_general_qa.py --device gpu --repeats 1 --config configs/llm.yaml --out artifacts/runs/quality_p1_general_17b
python scripts/benchmark_document_qa.py --repeats 1 --config configs/llm.yaml --out artifacts/runs/quality_p1_document_17b
# Stop original llama-server before next commands.
python scripts/quality_upgrade/setup_llm.py
bash scripts/quality_upgrade/start_llm.sh
# In another terminal with venv activated:
python scripts/benchmark_general_qa.py --device gpu --repeats 1 --config configs/quality_upgrade/llm_4b.yaml --out artifacts/runs/quality_p1_general_4b
python scripts/benchmark_document_qa.py --repeats 1 --config configs/quality_upgrade/llm_4b.yaml --out artifacts/runs/quality_p1_document_4b
```

Candidate application smoke (optional, ASR remains baseline; start 4B server first):

```bash
python scripts/run_local.py --mode real --llm-config configs/quality_upgrade/llm_4b.yaml --asr-config configs/asr_small.yaml --db runtime/quality_p1.sqlite3 --log runtime/quality_p1_turns.jsonl
```

Use CPU ASR first to avoid exhausting 6 GB VRAM. Compare generation quality using existing rubrics and fixed evidence; return review.csv and review_key.json privately for provisional grading. Measure real peak VRAM later with both models loaded. Do not switch defaults yet.

## Return

ASR first: `comparison.csv`, `sweep_manifest.json`, each arm's `asr_report.csv`, `run_manifest.json`, `asr_errors.jsonl` and `asr_outputs.jsonl` (private); include terminal output on failure. Retrieval and LLM stages are prepared but do not need to run before ASR results. For a private local archive: `zip -r quality_p1_asr_results.zip artifacts/runs/quality_p1_asr`.
