# TV3 M1 synthetic fixture

These three short documents were authored for software checks. They are not
lecture extracts, approved course evidence, training data, or held-out QA.

`fixture.json` keeps document pages, chunk metadata and questions together so the
small fixture can be inspected without private files. Pages are 1-based. Each
chunk stays on one page. IDs are fixed and prefixed with `m1_`; the corpus is
`fixture_tv3_m1_v1`, never `corpus_v1`. `source_hash` is SHA-256 of the document's
pages serialized as UTF-8 JSON with sorted keys and compact separators.

`gold_chunk_ids` describe only this synthetic fixture. The unsupported question
has no gold chunks. Dense nearest-neighbor search still returns candidates for
that question: this fixture does not establish a no-evidence threshold.

Run the offline checks with `python -m pytest -q tests/unit/test_rag_m1.py`.
Run a real CPU embedding/FAISS probe with `python scripts/smoke_rag_m1.py` after
following the dependency and model setup in `docs/handover/tv3.md`.
