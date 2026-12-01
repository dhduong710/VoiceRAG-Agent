# Dataset layout (private by default)

Do not commit actual lecture PDFs, personal audio, transcripts, test labels or restricted material. Share authorized data separately through a team-controlled private channel. Git tracks directories via `.gitkeep`. Review licensing before explicitly tracking any data.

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
