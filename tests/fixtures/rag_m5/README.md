# M5 fixture, not an ASR benchmark

The original M1 synthetic questions/chunks plus eight authored distractors form
a separate 12-chunk E5/FAISS index. All four questions are in `validation`.
`scenario.json` contains ten **invented audio metadata rows**, nine scripted
transcript/status records and no recordings. The ASR model ID explicitly says
`synthetic_asr_fixture_v1`; no speech recognition is performed.

Three B1 cases deliberately exercise failures: an empty `ok` transcript,
`NO_SPEECH`, and a missing output. B0 runs four times, B1 has ten observations
and seven searches. Error statuses stay in metrics/coverage. The unsupported
question can return nearest neighbors; this is not semantic support or a
hallucination/abstention measurement. Transcript edits are not WER references.

Generated data, lock/config/index and reports stay under ignored
`artifacts/runs/tv3-m5/`. The lock is `synthetic_fixture_only`, never an approval
of lecture gold/corpus/splits. No fixture labels enter official evaluation.
Use `python scripts/smoke_rag_m5.py`; tests never download models.
