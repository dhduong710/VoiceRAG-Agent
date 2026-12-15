"""M3 index/error/concurrency regressions with synthetic vectors, no model I/O."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from threading import Lock
from time import sleep

import pytest

np = pytest.importorskip("numpy", reason="Install RAG dependencies")
pytest.importorskip("faiss", reason="Install RAG dependencies")

from voicerag.common.errors import ErrorCode, VoiceRAGError
from voicerag.rag.config import RAGSettings
from voicerag.rag.embeddings import E5Encoder
from voicerag.rag.index import canonical_hash, file_hash, load_index, write_index
from voicerag.rag.service import RAGService

IDENTITY = {"implementation": "synthetic_test_encoder", "model_id": "test_only",
            "revision": "test_v1", "dimension": 384, "normalized": True, "device": "cpu"}


class FakeEncoder:
    identity = IDENTITY
    load_ms = 0.0

    def __init__(self, settings):
        self.settings = settings
        self.calls = []
        self.active = self.peak_active = 0
        self.lock = Lock()

    def encode_queries(self, texts):
        with self.lock:
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
        try:
            sleep(0.005)
            self.calls.extend(texts)
            vectors = np.zeros((len(texts), 384), dtype=np.float32)
            for i, text in enumerate(texts): vectors[i, 2 if text == "no-match" else 0] = 1
            return vectors
        finally:
            with self.lock: self.active -= 1


def settings(tmp_path):
    return RAGSettings(tmp_path / "corpus", tmp_path / "index", "pilot_m3_test", "a" * 64)


def corpus_manifest(count=3):
    return dict(corpus_id="pilot_m3_test", corpus_hash="a" * 64, status="candidate_not_frozen",
                scope="pilot", stats={"chunks": count}, files={}, processing={"scope": "synthetic_test_only"})


def rows():
    return [{"row": i, "chunk_id": cid, "doc_id": "doc_test", "page_start": i + 1,
             "page_end": i + 1, "text": "Synthetic test passage " + cid, "source_hash": "b" * 64}
            for i, cid in enumerate(("chunk_a", "chunk_b", "chunk_c"))]


def make_index(tmp_path, *, empty=False):
    s = settings(tmp_path)
    metadata = [] if empty else rows()
    vectors = np.zeros((len(metadata), 384), dtype=np.float32)
    if metadata:
        vectors[0, 0] = vectors[1, 0] = vectors[2, 1] = 1  # Exact score tie across a/b.
    manifest = write_index(s.index_dir, metadata, vectors, identity=IDENTITY,
                           corpus_manifest=corpus_manifest(len(metadata)), build_config={"test_only": True})
    return s, manifest


def rehash_manifest(path, mutation):
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutation(manifest)
    manifest["index_id"] = canonical_hash({k: v for k, v in manifest.items() if k not in {"index_id", "created_at_utc"}})
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_public_contract_stable_ties_large_k_and_reload(tmp_path, monkeypatch):
    from voicerag.rag import service

    s, manifest = make_index(tmp_path)
    runtime = RAGService(s, encoder_factory=FakeEncoder)
    monkeypatch.setattr(service, "_default_service", runtime)
    query = "  original prepared query\nwith context  "
    result = service.retrieve(query, 99)
    assert [p.chunk_id for p in result] == ["chunk_a", "chunk_b", "chunk_c"]
    assert [p.page for p in result] == [1, 2, 3]
    assert all(type(p.score) is float for p in result)
    assert runtime._retriever.encoder.calls == [query]
    assert service.retrieve(query, 1)[0].chunk_id == "chunk_a"
    other = RAGService(s, encoder_factory=FakeEncoder)
    assert other.retrieve(query, 99) == result
    assert runtime.diagnostics()["index_id"] == manifest["index_id"]


@pytest.mark.parametrize("query,k", [("", 5), (" \n", 5), ("question", 0), ("question", -3)])
def test_empty_request_does_not_load_index_or_model(tmp_path, query, k):
    def forbidden(_): pytest.fail("Empty request loaded an encoder")
    assert RAGService(settings(tmp_path), encoder_factory=forbidden).retrieve(query, k) == []


@pytest.mark.parametrize("query,k", [(None, 5), ("x", True), ("x", 1.5), ("x", "5")])
def test_invalid_request_types_fail_explicitly(tmp_path, query, k):
    with pytest.raises(TypeError): RAGService(settings(tmp_path)).retrieve(query, k)


def test_valid_empty_index_is_a_miss_without_model_encoding(tmp_path):
    s, _ = make_index(tmp_path, empty=True)
    runtime = RAGService(s, encoder_factory=FakeEncoder)
    assert runtime.retrieve("valid query", 5) == []
    assert runtime._retriever.encoder.calls == []


def test_explicit_synthetic_cutoff_miss_and_uncalibrated_default(tmp_path):
    s, _ = make_index(tmp_path)
    assert len(RAGService(s, encoder_factory=FakeEncoder).retrieve("no-match", 5)) == 3
    selected = replace(s, min_score=0.5, threshold_validation_id="synthetic-contract-test-only")
    assert RAGService(selected, encoder_factory=FakeEncoder).retrieve("no-match", 5) == []
    with pytest.raises(ValueError): replace(s, min_score=0.5).validate()


@pytest.mark.parametrize("defect", ["missing", "corrupt", "format", "count", "dimension", "model", "corpus", "version", "duplicate", "page", "source_count"])
def test_infrastructure_failures_are_not_no_evidence(tmp_path, defect):
    s, _ = make_index(tmp_path)
    if defect == "missing": (s.index_dir / "index.faiss").unlink()
    elif defect == "corrupt": (s.index_dir / "index.faiss").write_bytes(b"invalid native bytes")
    elif defect == "source_count": rehash_manifest(s.index_dir, lambda m: m["corpus_stats"].update(chunks=9))
    elif defect in {"duplicate", "page"}:
        metadata = rows()
        if defect == "duplicate": metadata[1]["chunk_id"] = metadata[0]["chunk_id"]
        else: metadata[0]["page_start"] = metadata[0]["page_end"] = 0
        (s.index_dir / "mapping.jsonl").write_text("".join(json.dumps(r) + "\n" for r in metadata), encoding="utf-8")
        rehash_manifest(s.index_dir, lambda m: m["files"].update({"mapping.jsonl": file_hash(s.index_dir / "mapping.jsonl")}))
    else:
        field, value = {"format": ("format_version", 99), "count": ("count", 9),
                        "dimension": ("dimension", 4), "model": ("embedding", {**IDENTITY, "revision": "wrong"}),
                        "corpus": ("corpus_hash", "0" * 64), "version": ("faiss_version", "incompatible")}[defect]
        rehash_manifest(s.index_dir, lambda m: m.update({field: value}))
    with pytest.raises(VoiceRAGError) as caught:
        RAGService(s, encoder_factory=FakeEncoder).retrieve("private question must not appear", 5)
    assert caught.value.code is ErrorCode.MODEL_UNAVAILABLE
    assert "private question" not in str(caught.value)


@pytest.mark.parametrize("defect", ["nan", "unnormalized", "wrong_dimension", "duplicate_id", "bad_page"])
def test_writer_rejects_invalid_vectors_or_metadata_before_publish(tmp_path, defect):
    metadata = rows()
    vectors = np.zeros((3, 384), dtype=np.float32); vectors[:, 0] = 1
    if defect == "nan": vectors[0, 0] = np.nan
    elif defect == "unnormalized": vectors[0, 0] = 2
    elif defect == "wrong_dimension": vectors = vectors[:, :3]
    elif defect == "duplicate_id": metadata[1]["chunk_id"] = metadata[0]["chunk_id"]
    else: metadata[0]["page_start"] = 0
    with pytest.raises(ValueError):
        write_index(tmp_path / "bad", metadata, vectors, identity=IDENTITY,
                    corpus_manifest=corpus_manifest(), build_config={})
    assert not (tmp_path / "bad").exists()


def test_no_overwrite_and_concurrent_lazy_load_is_serialized(tmp_path):
    s, _ = make_index(tmp_path)
    constructed = []
    def factory(s):
        encoder = FakeEncoder(s); constructed.append(encoder); return encoder
    runtime = RAGService(s, encoder_factory=factory)
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: runtime.retrieve("query", 2), range(12)))
    assert len(constructed) == 1 and constructed[0].peak_active == 1
    assert all([p.chunk_id for p in result] == ["chunk_a", "chunk_b"] for result in results)
    with pytest.raises(FileExistsError):
        write_index(s.index_dir, [], np.empty((0,384), dtype=np.float32), identity=IDENTITY,
                    corpus_manifest=corpus_manifest(), build_config={})


def test_model_failure_is_a_stage_error(tmp_path):
    s, _ = make_index(tmp_path)
    class Broken(FakeEncoder):
        def encode_queries(self, texts): raise RuntimeError("model failed")
    with pytest.raises(VoiceRAGError) as caught:
        RAGService(s, encoder_factory=Broken).retrieve("query", 5)
    assert caught.value.code is ErrorCode.MODEL_UNAVAILABLE


def test_readiness_distinguishes_index_only_and_warm_model(tmp_path, monkeypatch):
    from voicerag.rag import service
    s, _ = make_index(tmp_path)
    runtime = RAGService(s, encoder_factory=FakeEncoder)
    assert runtime.readiness(warm_model=False)["state"] == "index_verified"
    assert runtime._retriever.encoder.calls == []
    ready = runtime.readiness()
    assert ready["state"] == "ready" and ready["model_checked"] is True and ready["rows"] == 3
    assert runtime._retriever.encoder.calls == ["readiness check"]
    monkeypatch.setattr(service, "_default_service", runtime)
    assert service.check_ready()["state"] == "ready"
    assert runtime._retriever.encoder.calls == ["readiness check", "readiness check"]
    with pytest.raises(TypeError): runtime.readiness(warm_model="yes")


def test_readiness_failure_is_not_ready_or_no_evidence(tmp_path):
    with pytest.raises(VoiceRAGError) as caught:
        RAGService(settings(tmp_path), encoder_factory=FakeEncoder).readiness()
    assert caught.value.code is ErrorCode.MODEL_UNAVAILABLE


def test_e5_prefixes_and_no_silent_truncation_with_stub_model(tmp_path):
    class StubModel:
        calls = []
        def tokenizer(self, inputs, **kwargs):
            assert kwargs["truncation"] is False
            return {"input_ids": [[0] * len(t.split()) for t in inputs]}
        def encode(self, inputs, **kwargs):
            self.calls.append(inputs)
            assert kwargs["normalize_embeddings"] is True
            result = np.zeros((len(inputs),384), dtype=np.float32); result[:,0] = 1
            return result
    encoder = E5Encoder(settings(tmp_path)); encoder._model = StubModel()
    encoder.encode_passages(["fixture passage"])
    encoder.encode_queries(["prepared query"])
    assert encoder._model.calls == [["passage: fixture passage"], ["query: prepared query"]]
    with pytest.raises(ValueError, match="512"):
        encoder.encode_queries(["word " * 513])
    assert len(encoder._model.calls) == 2


def test_local_pooling_or_tokenizer_changes_are_rejected(tmp_path, monkeypatch):
    from hashlib import sha256
    from voicerag.rag import embeddings

    path = tmp_path / "1_Pooling/config.json"
    path.parent.mkdir(); path.write_bytes(b'{"pooling_mode_mean_tokens":true}')
    monkeypatch.setattr(embeddings, "SNAPSHOT_HASHES", {"1_Pooling/config.json": sha256(path.read_bytes()).hexdigest()})
    embeddings.verify_snapshot(tmp_path)
    path.write_bytes(b'{"pooling_mode_mean_tokens":false}')
    with pytest.raises(ValueError, match="snapshot checksum"):
        embeddings.verify_snapshot(tmp_path)


def test_torch_threads_are_configured_once_per_process(monkeypatch):
    from voicerag.rag import embeddings
    class StubTorch:
        calls = []
        def set_num_threads(self, count): self.calls.append(count)
    torch = StubTorch()
    monkeypatch.setattr(embeddings, "_TORCH_THREADS", None)
    with embeddings._MODEL_INIT_LOCK:
        embeddings._configure_torch_threads(torch, 4)
        embeddings._configure_torch_threads(torch, 4)
        with pytest.raises(ValueError, match="consistent"):
            embeddings._configure_torch_threads(torch, 1)
    assert torch.calls == [4]
