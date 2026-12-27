# Local dataset layout

The published snapshot lives in [experiments](../experiments/), [materials](../materials/) and [results](../results/). Follow the [run guide](../docs/RUN_VI.md) to restore the working paths. Keep new recordings, personal chats, databases and local runs separate from those reviewed files.

| File to be produced | Owner |
|---|---|
| sources/source_registry.csv | TV3 |
| corpus/documents.jsonl, corpus/chunks.jsonl | TV3 |
| qa/questions.jsonl | TV4 |
| speech/audio_manifest.csv, speech/raw/, speech/augmented/ | TV1 |
| asr/asr_outputs.jsonl | TV2 |
| retrieval/train_pairs.jsonl | TV3 (optional training) |
| tts/reference_scripts.jsonl | TV5 |
| dialogs/dialogs.jsonl | TV4 |
| splits/split_map.csv | TV6 |
| audits/annotation_review.csv | TV4 + TV6 |

Freeze corpus_v1; preserve doc_id, chunk_id, page_start/page_end, heading, text, source_hash. QA fields: question_id, question_text, answer_reference, gold_chunk_ids, answerable, category, split, source_version. Split question IDs 100/40/60 before audio/noise variants. Keep gold labels outside inference. Never use test queries/pairs for training or prompt tuning. Test index may contain evidence from the frozen corpus.

## TV3 M2 local candidate

The supplied lecture archive is extracted under `corpus/raw_docs/dl_20261213/`.
`sources/source_registry.csv` explicitly selects the 11 PDF sources. The complete
candidate bundle lives at `corpus/builds/corpus_v1-m2-candidate/`; its own
`sources/`, `corpus/`, and `audits/` subdirectories follow the layout above.
It is not a frozen replacement for the team's shared data root. See
[TV3 M2 handover](../docs/handover/tv3-m2.md) for source hashes, commands,
review flags and outstanding gold/visual-content approval.
