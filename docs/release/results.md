# Internal evaluation and deployment results

## Data and method

- Candidate QA: 200 questions (120 factual, 40 reasoning, 20 ambiguous, 20 unanswerable), split 100/40/60; 20 development dialogs. Evidence labels and reference answers are provisional and not independently reviewed.
- Corpus: 11 lectures / 658 pages / 660 chunks. E5-small and FAISS IndexFlatIP, top-k 5, fixed original corpus/index.
- Audio: one actual speaker with two readings of each of 100 validation/test questions; 80/120 clean originals, 240/360 conditions after white Gaussian noise augmentation at 20 and 10 dB. Distinct test noise seeds. No unseen-speaker claim. Earlier eSpeak data retained only as an auxiliary development diagnostic (WER 117.29%, CER 82.95%).
- Whisper small GPU INT8_FLOAT16, same revision for validation and test. B0 reference text, B1 ASR transcript, B2 repaired retrieval query (original ASR transcript still passed to LLM). v2 rules developed from validation errors, then frozen before scoring test. Not the official independently reviewed dataset protocol.
- The 192 validation and 288 test answerable observations repeat 32 and 48 unique questions respectively; observations are not independent. No significance claim.

## ASR (WER / CER percentages)

| Condition | Validation WER | Validation CER | Test WER | Test CER |
|---|---:|---:|---:|---:|
| Clean | 38.97 | 22.06 | 44.05 | 24.37 |
| Noise 20 dB | 41.48 | 23.61 | 47.57 | 27.14 |
| Noise 10 dB | 50.55 | 30.64 | 59.66 | 36.40 |
| Overall | 43.67 | 25.44 | 50.43 | 29.30 |

Test ASR p50/p95: 266/453 ms. All 360 outputs had status ok (not accuracy). WER is word error rate; CER is character error rate.

## Retrieval (fractions, higher better)

| Split | Method | Hit@5 | Recall@5 | MRR@5 |
|---|---|---:|---:|---:|
| Validation | B0 | 0.8750 | 0.8385 | 0.7318 |
| Validation | B1 | 0.4583 | 0.3841 | 0.3622 |
| Validation | B2-v2 | 0.5521 | 0.5117 | 0.4694 |
| Test | B0 | 0.9167 | 0.8715 | 0.7882 |
| Test | B1 | 0.2813 | 0.2587 | 0.2050 |
| Test | B2-v2 | 0.2813 | 0.2587 | 0.2050 |

V1 activated on 3/240 validation transcripts; v2 activated on 85/240 validation and 2/360 test transcripts. V2 improved development Hit@5 by 9.38 percentage points but showed no held-out gain. Do not tune v3 using this already opened test. B0 is a clean-text upper-reference condition, not a perfect oracle. B3/B4 fine-tuning was not performed.

## QA replay

1,080 paired predictions with 399 distinct generation jobs, deduplicating identical question/evidence inputs. Fixed document route; not full application or routing accuracy. Qwen3-1.7B Q4_K_M. AI-assisted scoring against provisional references (0 incorrect, 1 partial, 2 correct) on 288 answerable observations per baseline:

| Method | Correct | Partial | Incorrect/no answer | Strict accuracy | Partial credit |
|---|---:|---:|---:|---:|---:|
| B0 | 162 | 60 | 66 | 56.25% | 66.67% |
| B1 | 28 | 12 | 248 | 9.72% | 11.81% |
| B2 | 28 | 12 | 248 | 9.72% | 11.81% |

Citation membership was checked on 1,080 predictions, not full semantic grounding. Only six review rows had grounding audited; no overall grounding score is claimed. Correctness is AI-assisted and not independent human assessment. Unanswerable abstentions: B0 30/36, B1/B2 33/36; B1/B2 also abstained on 140/288 answerable observations. Ambiguous clarification is not demonstrated by this forced-document replay. No claim of high QA accuracy.

## Interactive deployment pilot

| Metric | CPU ASR | CUDA ASR |
|---|---:|---:|
| Successful measured turns | 12/12 | 12/12 |
| ASR p50 (ms) | 1138.162 | 293.276 |
| First audio event p50 (ms) | 2728.885 | 1791.222 |
| First audio event p95 (ms) | 4283.954 | 3217.397 |
| WER | 40.85% | 39.44% |

Median first-audio event improved 34.36%. Minimum observed CUDA free VRAM was 3785 MiB. Both profiles had the LLM on GPU. This is a small validation pilot, with immediate simulated ACK and periodically sampled VRAM; not natural microphone-to-speaker latency or peak memory assurance. CUDA was selected for the tested RTX 3060.

Step 11C: 497 unit/integration passes with five optional snapshot skips; seven browser tests passed separately after fixture repair. Browser round trip uses fake microphone/mock backend; real E2E CUDA smoke independently passed document text request, voice/history, interrupt-before-ACK, and recovery. These are functional checks, not correctness guarantees. User-facing routing/identity policy differs from the frozen research path.

## Provenance and limits

Figures transcribed from the supplied Step 7B human/v2, Step 9A, Step 9B AI review, Step 11B comparison and Step 11C reports. Keep the original ZIPs, receipts, code revisions and results privately. The release contains aggregated figures and source-only replay tools, not the raw evidence or independent review. It is a local course-project release candidate, not a production service or evidence of robustness across speakers or environments.
