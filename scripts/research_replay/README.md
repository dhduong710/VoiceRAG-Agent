# Source-only archive of internal experiments

These are unchanged Python source copies of the tools delivered during Steps 6–10. They preserve the method code and make the experiment workflow inspectable. They are not enabled in the application. The original scripts and private receipts should remain in `runtime/tv4_human_tools`, `runtime/tv4_synthetic_tools`, or `runtime/tv4_step6c` as originally supplied. The receipts, datasets and outputs are deliberately absent from Git. Some scripts require receipts next to their source and expect exact historical paths, SHA-256s and source revisions. Do not regenerate receipts to bypass mismatches; do not resume a historical QA run using the newer application source identity.

- `prepare_tv4_audio_handoff.py`: recording/ASR manifest preparation.
- `generate_synthetic.py`, `benchmark_synthetic_retrieval.py`: auxiliary synthetic development.
- `benchmark_human_retrieval.py`, `benchmark_human_retrieval_v2.py`, `query_repair_v2.py`, `test_repair_v2.py`: human validation and repair development.
- `run_frozen_test.py`: frozen candidate test preparation and scoring.
- `run_test_qa_replay.py`: locked retrieval-to-QA replay, needs original private receipt and compatible historical source.
- `run_real_e2e_smoke.py`: real/mock functional smoke harness, can be run here using explicit inputs.

Historical tools include validation-derived alias rules and test fixtures, not raw held-out labels or private audio. Review authorization for any source-derived examples before external distribution. The recorded paired-v1/v2 export had a literal newline serialization issue; original `predictions.jsonl` was valid and used for scoring. The source archive preserves the original code instead of silently modifying a frozen artifact.
