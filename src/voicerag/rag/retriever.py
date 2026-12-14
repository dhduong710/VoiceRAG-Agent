"""Synchronous serialized query encoder and exact cosine retrieval."""
import logging
from threading import Lock
from time import perf_counter

from voicerag.common.schemas import Passage

logger = logging.getLogger(__name__)


def valid_request(query, top_k):
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if type(top_k) is not int:
        raise TypeError("top_k must be an integer, not bool/float")
    return bool(query.strip()) and top_k > 0


class Retriever:
    def __init__(self, index, encoder, *, min_score=None):
        if index.manifest["embedding"] != encoder.identity:
            raise ValueError("Query encoder differs from index encoder")
        self.index, self.encoder, self.min_score = index, encoder, min_score
        self._lock = Lock()
        self.last_timings = {}

    def warm_up(self):
        """Check real query encoding without storing a user query or ranking."""
        with self._lock:
            self.encoder.encode_queries(["readiness check"])

    def retrieve(self, query, top_k):
        if not valid_request(query, top_k):
            return []
        with self._lock:
            started = perf_counter()
            if not self.index.rows:
                self.last_timings = {"encode_ms": 0.0, "search_ms": 0.0, "total_ms": 0.0}
                return []
            vector = self.encoder.encode_queries([query])  # Preserve the supplied TV4 query.
            encoded = perf_counter()
            found = self.index.search(vector, min(top_k, len(self.index.rows)), self.min_score)
            done = perf_counter()
            self.last_timings = {"encode_ms": (encoded - started) * 1000,
                                 "search_ms": (done - encoded) * 1000,
                                 "total_ms": (done - started) * 1000}
            logger.debug("RAG timings encode_ms=%.3f search_ms=%.3f rows=%d", self.last_timings["encode_ms"],
                         self.last_timings["search_ms"], len(found))
            return [Passage(row["chunk_id"], row["doc_id"], row["page_start"], row["text"], score)
                    for score, row in found]
