"""Synthetic contract fixture, not an actual pipeline/inference test."""
from voicerag.common.schemas import ASRResult, Passage, Answer, PreparedQuery

def test_synthetic_document_turn():
    asr = ASRResult("What is a test fixture?", "en")
    prepared = PreparedQuery(asr.transcript, asr.transcript, "document")
    passage = Passage("fixture_c1", "fixture_d1", 1, "Synthetic example.", 1.0)
    answer = Answer("Synthetic example.", [passage])
    assert prepared.route == "document"
    assert answer.citations[0].chunk_id == "fixture_c1"
