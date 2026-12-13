"""Source provenance, lossless page coverage and immutable corpus regression checks."""
from copy import deepcopy
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

pytest.importorskip("pypdf", reason="Install requirements-rag.txt to run M2 ingestion tests")
pytest.importorskip("transformers", reason="Install requirements-rag.txt to run M2 tokenizer tests")

from voicerag.rag.chunking import ChunkPolicy, chunk_page, load_tokenizer, token_count
from voicerag.rag.corpus import build_corpus, read_jsonl, validate_bundle, validate_gold, validate_rows
from voicerag.rag.ingest import REGISTRY_FIELDS, ingest_source, normalize_page, read_registry


class CharacterTokenizer:
    """Deterministic tokenizer double; real E5 is tested separately when cached."""
    def __call__(self, text, *, add_special_tokens=True, truncation=False, return_offsets_mapping=False, verbose=True):
        assert truncation is False
        offsets = [(i, i + 1) for i, char in enumerate(text) if not char.isspace()]
        data = {"input_ids": list(range(len(offsets) + (2 if add_special_tokens else 0)))}
        if return_offsets_mapping:
            data["offset_mapping"] = offsets
        return data


def registry(tmp_path, name="source.txt", text="Attention\nAttention combines relevant information.\fGradient\nLearning rate controls the update step."):
    source = tmp_path / name
    if text is not None:
        source.write_text(text, encoding="utf-8", newline="\n")
    row = dict(source_id="synthetic_a", relative_path=name, title="Synthetic source",
               document_version="v1", permission="synthetic_authored", status="approved")
    path = tmp_path / "registry.csv"
    write_registry(path, [row])
    return path, source, row


def write_registry(path, rows):
    fields = list(REGISTRY_FIELDS) + (["source_hash"] if any("source_hash" in r for r in rows) else [])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_pdf(path):
    pytest.importorskip("pypdf")
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    for text in ("SYNTHETIC Attention combines relevant information.", "SYNTHETIC Learning rate controls the update step.", ""):
        page = writer.add_blank_page(width=400, height=200)
        if text:
            page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 11 Tf 20 160 Td ({text}) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as stream:
        writer.write(stream)


def test_pdf_raw_hash_physical_pages_and_scan_flag(tmp_path):
    path, source, _ = registry(tmp_path, "source.pdf", None)
    make_pdf(source)
    doc, pages = ingest_source(read_registry(path, tmp_path)[0], corpus_id="pilot_test")
    assert doc["source_hash"] == sha256(source.read_bytes()).hexdigest()
    assert doc["pdf_pages"] == 3 and doc["page_count"] == 3
    assert [p["page"] for p in pages] == [1, 2, 3]
    assert "Learning rate" in pages[1]["raw_text"]
    assert pages[2]["status"] == "needs_ocr_or_review"
    assert "no_extractable_text" in pages[2]["flags"]
    assert pages[0]["source_hash"] == doc["source_hash"] != doc["text_hash"]


def test_nfc_raw_preservation_and_opt_in_margins(tmp_path):
    text = "HEADER\nTiếng Việt x = a + b\nFOOTER\fHEADER\nBody two\nFOOTER\fHEADER\nBody three\nFOOTER"
    path, _, _ = registry(tmp_path, text=text)
    source = read_registry(path, tmp_path)[0]
    _, normal = ingest_source(source, corpus_id="pilot_test")
    _, clean = ingest_source(source, corpus_id="pilot_test", strip_margins=True)
    assert normal[0]["raw_text"] == text.split("\f")[0]
    assert "HEADER" in normal[0]["text"] and "HEADER" not in clean[0]["text"]
    assert "x = a + b" in clean[0]["text"] and "Tiếng Việt" in clean[0]["text"]
    assert len(clean[0]["removed_margins"]) == 2
    assert clean[0]["raw_text"] == normal[0]["raw_text"]


def test_repeated_headers_do_not_hide_weak_body(tmp_path):
    text = "COURSE HEADER\nSCHOOL\n1\fCOURSE HEADER\nSCHOOL\n2\fCOURSE HEADER\nSCHOOL\nReal body text explains dropout and optimization.\n3"
    path, _, _ = registry(tmp_path, text=text)
    _, pages = ingest_source(read_registry(path, tmp_path)[0], corpus_id="pilot_test")
    assert pages[0]["body_alpha_chars"] == 0
    assert "low_body_text_candidate" in pages[0]["flags"]
    assert "low_body_text_candidate" not in pages[2]["flags"]
    assert "COURSE HEADER" in pages[0]["text"]  # Screening does not remove source text.


def test_pdf_margins_use_position_not_stream_order(tmp_path):
    pytest.importorskip("pypdf")
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    path, source, _ = registry(tmp_path, "source.pdf", None)
    writer = PdfWriter()
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    for i in range(3):
        page = writer.add_blank_page(width=400, height=200)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
        stream = DecodedStreamObject()
        # Footer is drawn before body; the repeated body ending is not a footer.
        stream.set_data(("BT /F1 8 Tf 10 195 Td (HEADER) Tj ET\n"
                         "BT /F1 8 Tf 10 5 Td (FOOTER) Tj ET\n"
                         f"BT /F1 10 Tf 10 150 Td (Body {i}) Tj ET\n"
                         "BT /F1 10 Tf 10 100 Td (CONCLUSION) Tj ET").encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    with source.open("wb") as stream: writer.write(stream)
    _, pages = ingest_source(read_registry(path, tmp_path)[0], corpus_id="pilot_test", strip_margins=True)
    for page in pages:
        assert "CONCLUSION" in page["text"]
        assert "HEADER" not in page["text"] and "FOOTER" not in page["text"]
        assert "FOOTER" in page["raw_text"]


@pytest.mark.parametrize("defect", ["unapproved", "duplicate", "escape", "hash_mismatch"])
def test_registry_rejects_invalid_sources(tmp_path, defect):
    path, _, row = registry(tmp_path)
    rows = [row]
    if defect == "unapproved": row["status"] = "pending"
    elif defect == "duplicate": rows.append(deepcopy(row))
    elif defect == "escape": row["relative_path"] = "../outside.txt"
    else: row["source_hash"] = "0" * 64
    write_registry(path, rows)
    with pytest.raises((ValueError, FileNotFoundError)):
        for source in read_registry(path, tmp_path):
            ingest_source(source, corpus_id="pilot_test")


@pytest.mark.parametrize("overlap", [0, 6])
def test_chunks_cover_page_exactly_with_no_truncation(tmp_path, overlap):
    path, _, _ = registry(tmp_path, text=("Tiếng Việt, Dropout và Attention. x = a + b.\n\n" * 70))
    doc, pages = ingest_source(read_registry(path, tmp_path)[0], corpus_id="pilot_test")
    policy = ChunkPolicy(chunk_tokens=50, overlap_tokens=overlap)
    tokenizer = CharacterTokenizer()
    chunks = chunk_page(pages[0], tokenizer, policy)
    assert len(chunks) > 20
    validate_rows([doc], pages, chunks, tokenizer, policy, "pilot_test")
    assert all(c["token_count"] <= 50 and c["page_start"] == c["page_end"] == 1 for c in chunks)
    assert chunk_page(pages[0], tokenizer, policy) == chunks
    wrong_heading = deepcopy(chunks)
    wrong_heading[0]["heading"] = "wrong source heading"
    with pytest.raises(ValueError, match="source/page/text"):
        validate_rows([doc], pages, wrong_heading, tokenizer, policy, "pilot_test")
    changed = chunk_page(pages[0], tokenizer, replace(policy, chunk_tokens=60))
    assert {c["chunk_id"] for c in chunks}.isdisjoint(c["chunk_id"] for c in changed)
    bad = deepcopy(chunks)
    bad.pop(len(bad) // 2)
    with pytest.raises(ValueError, match="Uncovered"):
        validate_rows([doc], pages, bad, tokenizer, policy, "pilot_test")


def test_build_repeatability_no_overwrite_hashes_and_gold(tmp_path):
    path, source, _ = registry(tmp_path)
    tok, policy = CharacterTokenizer(), ChunkPolicy(chunk_tokens=50, overlap_tokens=6)
    kwargs = dict(corpus_id="pilot_test", scope="pilot", tokenizer=tok, policy=policy)
    first = build_corpus(path, tmp_path, tmp_path / "first", **kwargs)
    second = build_corpus(path, tmp_path, tmp_path / "second", **kwargs)
    assert first["files"] == second["files"] and first["corpus_hash"] == second["corpus_hash"]
    assert validate_bundle(tmp_path / "first", tok)["stats"] == first["stats"]
    with pytest.raises(FileExistsError): build_corpus(path, tmp_path, tmp_path / "first", **kwargs)
    chunks = read_jsonl(tmp_path / "first/corpus/chunks.jsonl")
    qa = [{"question_id": "q1", "source_version": "pilot_test", "answerable": True, "gold_chunk_ids": [chunks[0]["chunk_id"]]}]
    assert validate_gold(qa, chunks, "pilot_test")["gold_references"] == 1
    for field, value in (("gold_chunk_ids", ["missing"]), ("source_version", "other"), ("answerable", False)):
        bad = deepcopy(qa); bad[0][field] = value
        with pytest.raises(ValueError): validate_gold(bad, chunks, "pilot_test")
    source.write_text("Changed source bytes and content.", encoding="utf-8")
    third = build_corpus(path, tmp_path, tmp_path / "third", **kwargs)
    assert third["corpus_hash"] != first["corpus_hash"]
    (tmp_path / "first/corpus/chunks.jsonl").write_text("corrupted\n", encoding="utf-8")
    with pytest.raises(ValueError, match="file hash mismatch"):
        validate_bundle(tmp_path / "first", tok)


def test_failures_do_not_publish_bundle(tmp_path):
    path, source, _ = registry(tmp_path, text="\f\f")
    kwargs = dict(corpus_id="pilot_test", scope="pilot", tokenizer=CharacterTokenizer(), policy=ChunkPolicy())
    with pytest.raises(ValueError, match="nonempty chunk"):
        build_corpus(path, tmp_path, tmp_path / "empty", **kwargs)
    assert not (tmp_path / "empty").exists()
    with pytest.raises(ValueError, match="pilot_"):
        build_corpus(path, tmp_path, tmp_path / "mixed", **{**kwargs, "corpus_id": "corpus_v1"})
    path, _, row = registry(tmp_path, text="Real source-shaped content, synthetic provenance.")
    row["permission"] = "Synthetic_authored"
    write_registry(path, [row])
    with pytest.raises(ValueError, match="Synthetic sources"):
        build_corpus(path, tmp_path, tmp_path / "official", **{**kwargs, "scope": "official", "corpus_id": "corpus_v1"})


@pytest.mark.parametrize("field,value", [("permission", "contradictory_permission"), ("relative_path", "other.txt")])
def test_validator_rejects_registry_metadata_contradiction(tmp_path, field, value):
    from voicerag.rag.ingest import digest

    path, _, _ = registry(tmp_path)
    tok, policy = CharacterTokenizer(), ChunkPolicy()
    out = tmp_path / "bundle"
    build_corpus(path, tmp_path, out, corpus_id="pilot_test", scope="pilot", tokenizer=tok, policy=policy)
    registry_path = out / "sources/source_registry.csv"
    with registry_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream); fields = reader.fieldnames; rows = list(reader)
    rows[0][field] = value
    with registry_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["sources/source_registry.csv"] = digest(registry_path.read_bytes())
    manifest["corpus_hash"] = digest(json.dumps({"files": manifest["files"], "processing": manifest["processing"], "corpus_id": manifest["corpus_id"]}, sort_keys=True).encode("utf-8"))
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Registry/document"):
        validate_bundle(out, tok)


def test_real_cached_e5_tokenizer_coverage(tmp_path):
    cache = Path(__file__).resolve().parents[2] / "models/rag/hub"
    if not cache.is_dir(): pytest.skip("Run explicit M1 setup to cache the pinned tokenizer")
    tok, policy = load_tokenizer(cache, ChunkPolicy()), ChunkPolicy()
    path, _, _ = registry(tmp_path, text=("Attention và dropout giúp mô hình học biểu diễn. x = a + b.\n\n" * 120))
    doc, pages = ingest_source(read_registry(path, tmp_path)[0], corpus_id="pilot_test")
    chunks = chunk_page(pages[0], tok, policy)
    validate_rows([doc], pages, chunks, tok, policy, "pilot_test")
    assert len(chunks) > 2 and all(token_count(tok, c["text"], policy) <= 350 for c in chunks)
