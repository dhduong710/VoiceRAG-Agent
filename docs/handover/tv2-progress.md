# TV2 — ASR

The synchronous ASR service accepts one completed speech segment from TV1 and returns a final Vietnamese transcript. The default backend is faster-whisper with the multilingual base model on CPU INT8.

## Setup and service

Install the ASR extra in the project environment:

```bash
python -m pip install -r requirements.txt
python -m pip install -e ".[asr]"
python -m pytest -q tests/unit/test_asr.py
```

Call `voicerag.asr.service.transcribe(segment, language_hint="vi")` with raw little-endian PCM16, mono, at 16 kHz. The waveform must have valid segment timestamps. A successful result contains final transcript text, language, chunk text with millisecond offsets relative to the start of the input segment, and audio duration in milliseconds. Timing of computation is reported separately as `elapsed_ms` by the benchmark. `confidence_proxy` is unset.

ASR raises `VoiceRAGError` with `BAD_AUDIO` for invalid format or timestamps, `NO_SPEECH` for empty or silent input or an empty transcription, and `MODEL_UNAVAILABLE` when the model cannot load or inference fails at runtime. TV6 calls the service outside the event loop and handles whether to commit or discard the final transcript.

The model is loaded on first valid input and reused for subsequent calls. The model may download on first use. Set `HF_HOME` to keep cached weights in a local location. To select a different model or device, use an `ASRService(ASRConfig.from_yaml(path))` instance. `configs/asr.yaml` provides the baseline settings.

## Single-file inference

Run one local mono 16 kHz PCM16 WAV through the same service used by the benchmark.

```bash
python scripts/transcribe_asr.py path/to/sample.wav --config configs/asr.yaml
```

The command prints a UTF-8 JSON object with the transcript, language, segment timestamps and audio duration. Use `--language` to override the language in the ASR configuration.

## Benchmark

The manifest is UTF-8 CSV with `audio_id`, `relative_path` and `reference_transcript`. Audio paths resolve relative to the manifest. Add `question_id`, `condition` and `split` for the linked speech-QA dataset. Set the optional `source_audio_id` column to link variants from the same recording. A public ASR manifest may use `sample_id` and `audio_path`. Input WAV files use mono 16 kHz PCM16. An empty reference marks a no-speech case.

```bash
python scripts/benchmark_asr.py --config configs/asr.yaml --manifest data/speech/audio_manifest.csv --split validation --out-dir artifacts/runs/asr-base-validation
```

The output directory contains:

- `asr_outputs.jsonl` with model transcripts, per-clip timings, statuses, decoding settings and segment diagnostics, for use by TV3 and TV4.
- `asr_report.csv` with corpus-level WER, CER and term recall as fractions, counts by condition, and p50/p95 latency for successful transcriptions after warm-up.
- `reference_transcripts.csv` with the reference text and sample metadata for each clip. Keep this table with the evaluation inputs.
- `asr_predictions.csv` with the same raw model predictions as `asr_outputs.jsonl`. The decoding parameters and segments cells contain JSON.
- `asr_errors.jsonl` with reference and predicted text and per-clip substitution, deletion and insertion counts on the normalized WER tokens. For `BAD_AUDIO`, the edit counts are null. Use `audio_id` for joins and `question_id` or `source_audio_id` to group clean and noisy cases when available.
- `run_manifest.json` with configuration, dependency versions, input hash and cold warm-up timing.

Scoring lowercases and normalizes punctuation and spacing while preserving Vietnamese diacritics. WER uses whitespace-delimited tokens. CER excludes spaces. `BAD_AUDIO` contributes to the total sample count and the separate error count. WER, CER, term recall and silence metrics use valid audio. WER and CER are blank for groups with no valid speech references. A `NO_SPEECH` result for valid audio with a speech reference counts as deletions. Benchmark latency covers the ASR call from an in-memory speech segment to a final transcript.

Each returned Whisper segment includes `avg_logprob`, `no_speech_prob` and `temperature` for diagnosis. These are raw decoder values. An aggregate `confidence_proxy` requires validation before TV4 uses it to make a routing or clarification decision.

Add `expected_terms` to score the domain terms in a clip. Use a JSON array of strings in the CSV cell and leave it blank for unlabeled clips. The sample row labels two terms.

```csv
audio_id,relative_path,reference_transcript,condition,split,expected_terms
a01,raw/a01.wav,Skip connection và gradient descent là gì?,clean,validation,"[""skip connection"", ""gradient descent""]"
```

`term_hits` counts the expected phrases found in the transcript and `term_total` counts the distinct expected phrases after normalization for each clip. Matching requires consecutive whole tokens. The report divides the summed hits by the summed total for `term_recall`. Groups without labeled terms have a blank recall. These labels are read by the evaluator during scoring.

## Pilot and handover

Run both pinned model configurations on a single validation manifest:

```bash
python scripts/benchmark_asr.py --manifest data/speech/audio_manifest.csv --split validation --config configs/asr.yaml --compare-config configs/asr_small.yaml --out-dir artifacts/runs/asr-validation
```

The comparison writes one set of benchmark files per model in `baseline/` and `candidate/`, plus `comparison.csv` with overall and per-condition metrics. The command accepts configurations that differ in model or revision and runs them sequentially on the same sample list.

### Compare decoding beam sizes

Run each configuration separately on the same annotated internal validation manifest. The `small` model revision and the other decoding settings are identical for beam sizes 1, 3 and 5.

```bash
for config in asr_small_beam1 asr_small_beam3 asr_small; do
  python scripts/benchmark_asr.py --manifest data/speech/audio_manifest.csv --split validation --config "configs/$config.yaml" --out-dir "artifacts/runs/$config-validation"
done
```

Compare the `asr_report.csv` files using term recall, WER, CER, p50 and p95 latency.

### Public FLEURS results

The 5 December 2026 [FLEURS `vi_vn`](https://huggingface.co/datasets/google/fleurs) run used 60 distinct validation sentence IDs. Each original recording has a paired 10 dB synthetic white Gaussian noise variant, for 120 WAVs used in paired validation. The fixed test manifest contains 200 original WAVs across 163 sentence IDs. A split audit found zero shared sentence IDs, WAV hashes or normalized reference sentences. One test WAV also had an earlier CLI smoke check. Model and beam selection used validation outputs.

| Split and condition | Configuration | WER | CER | p50 ASR (s) | p95 ASR (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation, 60 original WAVs | `base` beam 5 | 39.79% | 22.79% | 2.45 | 3.69 |
| Validation, 60 original WAVs | `small` beam 1 | 22.98% | 13.28% | 6.34 | 7.91 |
| Validation, 60 original WAVs | `small` beam 5 | 21.66% | 12.13% | 7.18 | 10.44 |
| Validation, 120 paired WAVs | `small` beam 1 | 28.19% | 16.83% | 6.04 | 7.49 |
| Validation, 120 paired WAVs | `small` beam 5 | 26.60% | 15.64% | 7.16 | 10.44 |
| Test, 200 original WAVs | `small` beam 5 | 19.90% | 11.50% | 6.68 | 9.94 |

The public experiment ranks candidates by WER, then CER, then p95. `small` beam 5 had the lowest WER in both validation rounds and was locked before test at revision `536b0662742c02347bc0e980a01041f333bce120`. On paired validation it reduced WER by 1.60 percentage points from beam 1, while p95 increased by 2.95 s. All 200 test WAVs returned `ok`. Latencies cover the ASR call after warm-up on the benchmark Windows CPU with INT8 and faster-whisper `1.2.1`.

#### Error analysis

| `small` beam 5 evaluation set | Reference tokens | Substitutions | Deletions | Insertions |
| --- | ---: | ---: | ---: | ---: |
| Validation, original | 1,754 | 325 | 22 | 33 |
| Validation, 10 dB noise | 1,754 | 489 | 24 | 40 |
| Public test, original | 6,382 | 1,119 | 59 | 92 |

Substitutions account for **88.1%** of the 1,270 test edits. On the 60 validation pairs, noise raises WER from 21.66% to 31.53%. The noisy variant has more word edits in 49 pairs, the same count in 6, and fewer edits in 5. These counts describe the synthetic 10 dB condition in this dataset.

- **Name substitution.** In validation `000059`, `Byzantine` becomes `Bajantin` on the original WAV and `bàn gian tiên` at 10 dB. Whole-clip edits increase from 3 to 5 on the same reference.
- **Deleted content.** In test `fleurs_vi_test_row_000747`, the alignment drops `hoá` from `nguyên tố hoá học` and `bạc` from `vàng bạc và đồng`.
- **Name segmentation and insertion.** In test `fleurs_vi_test_row_000182`, `haiti` becomes `Hai Ti`. The whitespace-token alignment counts `hai` as an insertion.
- **Number formatting.** In test `fleurs_vi_test_row_000764`, the reference `thế kỷ hai mươi` is written as `thế kỷ 20` by Whisper. The current scoring rules count token edits for that formatting difference.

#### Decoder-score analysis

For each of the 120 selected-model validation WAVs, the analysis averages `avg_logprob` across returned segments, weighted by segment duration. The table groups clips into equal-sized thirds by score within each condition and for the pooled validation set. A higher score is closer to zero. WER in each group uses the sum of token errors divided by the sum of reference tokens.

| Validation condition | WAVs per group | Lowest-score group WER | Middle group WER | Highest-score group WER |
| --- | ---: | ---: | ---: | ---: |
| Original | 20 | 33.09% | 21.44% | 12.17% |
| 10 dB noise | 20 | 44.64% | 31.35% | 21.43% |
| Pooled | 40 | 42.52% | 25.65% | 14.75% |

Lower scores are associated with more edits in both conditions. The highest-score pooled group still has edits in **39 of 40 WAVs**. The raw value can help prioritize clips for manual review. A `confidence_proxy` or clarification threshold for TV4 needs separate evaluation on annotated internal questions. The 200 test WAVs are used for error reporting, while this score analysis uses validation only.

### Reproduce the public benchmark and analysis

From the repository root, use a Python 3.12+ environment for data preparation. The first run downloads FLEURS from Hugging Face and may download the Whisper weights. The [validation subset](../../evaluation/asr/fleurs_validation_60.json) and [test subset](../../evaluation/asr/fleurs_test_200.json) pin the dataset revision, row indices and SHA-256 of each complete manifest. Each manifest includes a checksum for every WAV. The WAVs and reference transcripts are generated locally under `data/asr/`.

```bash
python -m pip install -r requirements.txt -r evaluation/asr/requirements.txt
python -m pip install -e ".[asr]"
python evaluation/asr/prepare_fleurs_pilot.py --subset-config evaluation/asr/fleurs_validation_60.json --out-dir data/asr/public_validation/fleurs_vi_validation_60_reproduced
python evaluation/asr/prepare_fleurs_test.py --subset-config evaluation/asr/fleurs_test_200.json --out-dir data/asr/public_test/fleurs_vi_test_200_reproduced
```

Use new output directories for repeat exports. For offline preparation, add `--arrow` with the local `fleurs-validation.arrow` or `fleurs-test.arrow` from the pinned Vietnamese revision. Both commands publish the output only after the manifest checksum matches. Validation exports 180 WAVs in total and writes `manifest_clean.csv` for the 60 originals and `manifest_paired.csv` for the 120 original and 10 dB WAVs. Test exports 200 original WAVs.

For validation, compare `configs/asr.yaml`, `configs/asr_small_beam1.yaml` and `configs/asr_small.yaml` on the clean manifest. Use separate run directories. Compare the top two on the paired manifest using WER, CER and then p95 to rank them. The following commands run the recorded `small` beam 5 configuration on paired validation and the fixed test split.

```bash
python scripts/benchmark_asr.py --manifest data/asr/public_validation/fleurs_vi_validation_60_reproduced/manifest_paired.csv --split validation --config configs/asr_small.yaml --out-dir artifacts/runs/asr-fleurs-validation-reproduced
python scripts/benchmark_asr.py --manifest data/asr/public_test/fleurs_vi_test_200_reproduced/manifest.csv --split test --config configs/asr_small.yaml --out-dir artifacts/runs/asr-fleurs-test200-reproduced
```

Use `asr_report.csv` to compare WER and CER with the recorded results. Latency depends on the host and warm-up protocol. `asr_errors.jsonl` lists individual edits, and `run_manifest.json` records the environment and input checksum.

With the original run directory containing `selection.json` and the `clean/`, `noise10/` and `test/` stage exports, run the offline error analysis. It uses saved reference, prediction and error files to produce the CSV summaries.

```bash
python -m evaluation.asr.analyze_fleurs_results --run-dir artifacts/runs/asr-fleurs-validation60-test200-20261205
```

For continued integration, use internal validation to choose the default based on recognition errors and latency for Voice. Record the selected model revision in the model manifest before running on the fixed internal test set. Pass the selected model's internal test transcripts to TV3 and TV4 for B1 and B2. The integration handover includes a retry check and a check for speech arriving after interruption with TV1 and TV6.
