"""Optional small real E5/FAISS test, isolated from lecture QA evaluation."""
from dataclasses import replace
import gc
import os
from pathlib import Path
import subprocess
import sys

import pytest

from voicerag.rag.config import RAGSettings, ROOT, REVISION
from voicerag.rag.m1_fixture import load_fixture


def test_real_e5_fixture_build_metadata_and_rebuild(tmp_path):
    cache = ROOT / "models/rag/hub"
    snapshot = cache / "models--intfloat--multilingual-e5-small/snapshots" / REVISION
    if not (snapshot / "model.safetensors").is_file():
        pytest.skip("Explicit local E5 model setup required; tests never download")
    # A separate process releases all native/model allocations before TV6's own
    # cold-load subprocess. This test must not retain a second model runtime.
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
                            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "HF_HUB_OFFLINE": "1", "USE_TORCH": "1"},
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def _exercise_fixture(tmp_path):
    from voicerag.rag.embeddings import E5Encoder
    from voicerag.rag.index import file_hash, write_index
    from voicerag.rag.service import RAGService

    fixture_path = ROOT / "tests/fixtures/rag_m1/fixture.json"
    fixture = load_fixture(fixture_path)
    settings = RAGSettings(tmp_path / "unused-corpus", tmp_path / "first-index",
                           fixture["corpus_id"], file_hash(fixture_path))
    rows = [{**chunk, "row": i} for i, chunk in enumerate(sorted(fixture["chunks"], key=lambda c: c["chunk_id"]))]
    manifest = dict(corpus_id=settings.corpus_id, corpus_hash=settings.corpus_hash,
                    status="synthetic_fixture_only", scope="pilot", stats={"chunks": len(rows)},
                    files={"fixture.json": file_hash(fixture_path)}, processing={"fixture": "authored M1, not lecture gold"})
    encoder = E5Encoder(settings)
    for target in (settings.index_dir, tmp_path / "rebuilt-index"):
        vectors = encoder.encode_passages([row["text"] for row in rows])
        write_index(target, rows, vectors, identity=encoder.identity, corpus_manifest=manifest, build_config={"test_only": True})
    for name in ("mapping.jsonl", "index.faiss"):
        assert file_hash(settings.index_dir / name) == file_hash(tmp_path / "rebuilt-index" / name)

    first = RAGService(settings, encoder_factory=lambda _: encoder)
    reloaded = RAGService(replace(settings, index_dir=tmp_path / "rebuilt-index"), encoder_factory=lambda _: encoder)
    metadata = {row["chunk_id"]: row for row in rows}
    for query in fixture["questions"]:
        found = first.retrieve(query["question_text"], 5)
        assert found == reloaded.retrieve(query["question_text"], 5)
        assert len(found) == len(rows)  # No calibrated cutoff, including outside-domain query.
        if query["answerable"]:
            assert found[0].chunk_id in query["gold_chunk_ids"]
        for passage in found:
            source = metadata[passage.chunk_id]
            assert (passage.doc_id, passage.page, passage.text) == (source["doc_id"], source["page_start"], source["text"])
    del first, reloaded, encoder
    gc.collect()


if __name__ == "__main__":
    import faulthandler
    faulthandler.enable()
    _exercise_fixture(Path(sys.argv[1]))
    print("Real E5 fixture: metadata, known queries, rebuild and reload passed.")
