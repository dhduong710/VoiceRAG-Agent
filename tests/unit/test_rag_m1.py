"""M1 data integrity checks; no model download and no RAG quality claims."""
from copy import deepcopy
from pathlib import Path

import pytest

from voicerag.common.schemas import Passage
from voicerag.rag.m1_fixture import load_fixture, validate_fixture

FIXTURE = Path(__file__).parents[1] / "fixtures" / "rag_m1" / "fixture.json"


def test_synthetic_source_and_passage_mapping():
    data = load_fixture(FIXTURE)
    assert len(data["documents"]) == 3
    for chunk in data["chunks"]:
        passage = Passage(chunk["chunk_id"], chunk["doc_id"], chunk["page_start"], chunk["text"], 0.5)
        assert type(passage.page) is int and passage.page >= 1
        assert isinstance(passage.score, float)
    assert any(not q["answerable"] and q["gold_chunk_ids"] == [] for q in data["questions"])


@pytest.mark.parametrize("defect", ["duplicate_id", "wrong_hash", "wrong_page", "empty_text", "missing_gold", "unsupported_gold", "official_corpus"])
def test_rejects_corrupt_or_mixed_fixture(defect):
    data = deepcopy(load_fixture(FIXTURE))
    if defect == "duplicate_id":
        data["chunks"].append(deepcopy(data["chunks"][0]))
    elif defect == "wrong_hash":
        data["chunks"][0]["source_hash"] = "0" * 64
    elif defect == "wrong_page":
        data["chunks"][0]["page_start"] = data["chunks"][0]["page_end"] = 999
    elif defect == "empty_text":
        data["chunks"][0]["text"] = " "
    elif defect == "missing_gold":
        data["questions"][0]["gold_chunk_ids"] = ["m1_missing"]
    elif defect == "unsupported_gold":
        data["questions"][-1]["gold_chunk_ids"] = [data["chunks"][0]["chunk_id"]]
    elif defect == "official_corpus":
        data["corpus_id"] = "corpus_v1"
    with pytest.raises(ValueError):
        validate_fixture(data)
