"""Optional compatibility probe against the supplied TV4 aligner, not gold approval."""
import importlib.util
from pathlib import Path

import pytest

from voicerag.rag.chunking import ChunkPolicy, chunk_page
from voicerag.rag.ingest import ingest_source, read_registry


def test_actual_tv4_matches_raw_hash_and_page_only(tmp_path):
    root = Path(__file__).resolve().parents[2]
    script = root / "runtime/tv3-m1/integration-baseline/VoiceRAG-Agent-feature-tv6-integration/scripts/validate_qa_draft.py"
    if not script.is_file(): pytest.skip("Optional supplied TV4 snapshot is unavailable")
    spec = importlib.util.spec_from_file_location("tv4_alignment_probe", script)
    tv4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tv4)
    # Reuse no production extraction mocks: create a real small PDF and ingest it.
    helper_spec = importlib.util.spec_from_file_location("m2_test_helpers", root / "tests/unit/test_rag_m2.py")
    helper = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helper)
    registry, source, _ = helper.registry(tmp_path, "source.pdf", None)
    helper.make_pdf(source)
    doc, pages = ingest_source(read_registry(registry, tmp_path)[0], corpus_id="pilot_test")
    chunks = [c for page in pages for c in chunk_page(page, helper.CharacterTokenizer(), ChunkPolicy())]
    manifest = [{"source_sha256": doc["source_hash"], "draft_doc_id": "tv4_different_id", "pdf_pages": 3}]
    q = [{"question_id": "q1", "evidence_pages": [{"source_sha256": doc["source_hash"], "draft_doc_id": "tv4_different_id", "pdf_page": 2}]}]
    aligned, stats = tv4.align(q, [], manifest, chunks, [doc])
    assert stats["complete_candidate_coverage"] == 1 and stats["gold_approved"] == 0
    assert aligned[0]["gold_chunk_ids"] == [] and aligned[0]["status"] == "candidate_only"
    assert all(c["page_start"] == 2 for c in aligned[0]["anchors"][0]["candidates"])
    q[0]["evidence_pages"][0]["source_sha256"] = "0" * 64
    aligned, _ = tv4.align(q, [], manifest, chunks, [doc])
    assert aligned[0]["status"] == "missing_page_candidates"
