# Dataset card - TV3 M2 candidate

Updated 2026-12-13. Owner of corpus preparation: TV3. QA/gold: TV4; split: TV6.

- Sources: 11 Deep Learning lecture PDFs supplied by the user in
  `DL-20261213T042453Z-1-001.zip`, authorized for this local project work.
  The archive also contains 4 notebooks, which were not executed.
- The published snapshot includes the [source PDFs](../materials/), [original candidate build](../experiments/corpus/) and [FAISS index](../experiments/lecture-index.zip). The original build ID is preserved for reproducibility.
- Provenance: raw source-file SHA-256 in `sources/source_registry.csv` and
  `corpus/documents.jsonl` inside the candidate bundle. Extracted text has a
  separate `text_hash`. Physical PDF pages start at 1.
- Candidate: `data/corpus/builds/corpus_v1-m2-candidate/`, 11 documents,
  658 pages, 660 nonempty chunks. Fingerprint and reproduction instructions:
  [TV3 M2 handover](../docs/handover/tv3-m2.md).
- Processing: NFC/whitespace normalization, raw page text retained, page-bounded
  E5-tokenizer chunks with budget 350 and overlap target 60. No OCR performed.
  Headings are heuristic and unverified. Margins were not stripped in this build.
- Quality: 112 low-body-text candidates, with overlapping formula/table/glyph
  review flags. This includes valid title slides as well as image-heavy pages.
  A 20-chunk, 11-source AI visual audit and 7 supplemental page checks are local;
  independent human cross-review is pending. Diagrams/code embedded as images
  are not fully represented by the PDF text layer.
- Labels/splits: official QA/gold/audio/ASR/split files have not been supplied.
  No train/validation/test assignment or final evaluation is claimed. Pilot
  synthetic sources are separate and excluded from this candidate.
- M3 dense index: `artifacts/indexes/corpus_v1-m3-v1/`, all 660
  candidate chunks with original quality flags retained, CPU E5 + IndexFlatIP.
  Building an index does not approve or freeze the source text/gold. Commands
  and measured limits: [TV3 M3 handover](../docs/handover/tv3-m3.md).
- Freeze: TV4 must review gold evidence/coverage and TV6 coordinate split/release.
  Changes after locking require a new corpus version and reviewed gold mapping.
- M5 tooling: retrieval-only B0/B1 validator and metrics are available; official
  QA/split/audio/ASR files and reviewed evaluation lock are still absent.
  Synthetic fixture results are not lecture/ASR accuracy. See
  [TV3 M5 handover](../docs/handover/tv3-m5.md).
- M6 term candidates are exported from corpus text only and require TV4 review;
  they are not approved ASR corrections. B1 error sidecars are validation-only,
  separate from extraction. Real B2 remains blocked by owner handoff/data:
  [TV3 M6 handover](../docs/handover/tv3-m6.md).
- M7 ablation tooling is validation-only. Eight k/cutoff variants were verified
  on a separate synthetic fixture with real E5; no lecture gold or production
  threshold was selected. No chunk IDs were remapped and no B3/B4 training ran.
  Official validation and final selection remain pending:
  [TV3 M7 handover](../docs/handover/tv3-m7.md).
- M8 adds a pretest-freeze checker and private report export. The checker hashes
  QA/ASR files but parses only split/audio/case IDs, not held-out gold or text.
  No official test or production selection was performed. Independent reviewer
  rerun, real B0-B2 and grounding/demo/release review remain pending:
  [TV3 M8 handover](../docs/handover/tv3-m8.md).
