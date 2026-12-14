# M6 scripted repair fixture

`repairs.json` contains authored decisions, not TV4 inference or corrections
learned from gold. It is applied only to explicitly synthetic M5 transcripts.
Keep, repair, clarify and an intentionally missing output exercise replay/audit.
Failed or missing ASR inputs have no repair records. No query repair method is
implemented in the TV3/LLM owner package.

The driver builds its own M5 fixture and bank, locks identities, reuses B0/B1
rankings, and searches only the B2 queries with real E5/FAISS. Scope remains
`scripted_fixture_only`; no actual audio/ASR/repair inference is claimed. Two
changed queries remain pending semantic review. A clarification and missing
repair can reduce the fixture metric; keep all pairs and report the result.

`probe_b2_pipeline.py --mode fixture` separately checks the real TV6 Pipeline
and TV4 response policy with a scripted repair/backend and real RAG. It proves
query/transcript wiring and no silent fallback, not a working TV4 method.
`--mode real` is only a handoff readiness probe and currently returns B2_BLOCKED.
