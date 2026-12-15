# TV4 Step 7A — conservative query-repair candidate

Status: development implementation, pending local WSL and independent owner review. No actual ASR/RAG/LLM benchmark, official B2 result, or semantic audit is claimed. This patch is based on the provided TV6 integration ZIP; it does not contain private data or models.

## Method and boundary

`tv4_exact_alias_v1`: exact bounded phrase substitution (11 rules, nine canonical terms), with a document/technical context gate, general/translation exclusions, a stricter contextual gate for `resident`, and at most one matched span. The canonical terms are observed in the provided lecture PDFs; the aliases are synthetic design hypotheses, not measured ASR confusions. R01/R07/R08 allow short question cues; other rules require technical context. No fuzzy matching, LLM rewrite, test labels, gold questions, history rewrite or confidence thresholds. Unknown cases remain unchanged; blank input clarifies. Ambiguous nonblank text is kept in this document-only repair baseline to avoid introducing an unrelated clarification intervention. Existing app routing handles its own clarification separately.

`repair_query` is wired into real Services only, and ordinary `prepare_query` is unchanged. B0/B1 unchanged. Existing Pipeline sends repaired query to retrieval and original transcript to generation. No shared schema modifications. B2 is retrieval-only intervention; a repaired retrieval query does not guarantee the LLM understands the original transcript. `without_documents` disables repair. Real B2 test in the older general experiment runner is blocked while development-only; use TV3's reviewed validation/replay/freeze protocol for official results. Pilot/mock retain their previous behavior.

## Local verification

From repository root in WSL (existing venv):

```bash
python -m pip install -e .
python -m pytest -q tests/unit/test_query_repair.py tests/unit/test_service.py tests/integration/test_experiment.py
python scripts/check_tv4_step7_inputs.py
```

If Step 6 private draft and corpus files exist, use `scripts/validate_qa_draft.py` and its `--chunks`, `--documents`, `--out` flags. Page overlap is not approved gold. Do not write a release lock yet. Return the presence-only report and local test log first; no private test labels are required for Step 7A.

## Validation handoff after TV3 M5

Given an actual checksum-bound M5 validation run (`report.json` and `predictions.jsonl`), use:

```bash
python scripts/export_tv4_repair_candidates.py --base-run PATH_TO_M5_VALIDATION --out artifacts/runs/tv4-step7a-validation
```

The export accepts validation only, verifies prediction hash and B1 count, rejects duplicate IDs, omits ineligible ASR rows with counts, uses raw transcript only, records per-row action/reason/time and method hash, and emits `repair_candidates.jsonl` and `candidate_manifest.json`. It never creates a reviewed lock. Scope stays fixture or official as supplied; neither is proof of successful inference. No gold/clean question/ranking is passed to repair. TV3's term bank must be separately reviewed against the same corpus/index; our manual rule list is not automatically an approved term bank. TV4/TV6 must review all changed validation queries for meaning, approve the exact adapter/config and agree gate before test. Then TV3 can prepare the actual `repair_lock.json` and run `benchmark_repair.py` under its existing checks. Do not use fixture or draft artifacts as official results. Keep B1 unless validation supports the change and semantic risk is acceptable. B3/B4 remain optional/no-go per current TV3 audit.

## Known limits

Exact aliases miss most ASR errors; short or ambiguous questions may remain unrepaired, and lexical context cannot prove intent. Normalization and tokenization are limited; repeated/multiple aliases stay unchanged. The candidate does not claim measured gains. No automatic barge-in or unrelated member changes. Input inventory is presence only, not integrity or release verification.
