"""TV3 entry points. Model/index I/O starts at retrieval or explicit readiness."""
from threading import Lock
from time import perf_counter

from voicerag.common.errors import ErrorCode, VoiceRAGError
from voicerag.common.schemas import Passage
from voicerag.rag.retriever import valid_request


class RAGService:
    def __init__(self, settings=None, *, encoder_factory=None):
        self.settings = settings
        self.encoder_factory = encoder_factory
        self._retriever = None
        self._lock = Lock()
        self.index_load_ms = 0.0

    def _load(self):
        with self._lock:
            if self._retriever is None:
                from voicerag.rag.config import load_settings
                from voicerag.rag.embeddings import E5Encoder
                from voicerag.rag.index import load_index
                from voicerag.rag.retriever import Retriever

                settings = self.settings or load_settings()
                settings.validate()
                encoder = (self.encoder_factory or E5Encoder)(settings)
                start = perf_counter()
                index = load_index(settings.index_dir, identity=encoder.identity, corpus_id=settings.corpus_id,
                                   corpus_hash=settings.corpus_hash, threads=settings.threads)
                self.index_load_ms = (perf_counter() - start) * 1000
                self.settings = settings
                self._retriever = Retriever(index, encoder, min_score=settings.min_score)
            return self._retriever

    def retrieve(self, query, top_k):
        if not valid_request(query, top_k):
            return []
        try:
            return self._load().retrieve(query, top_k)
        except VoiceRAGError:
            raise
        except Exception as exc:
            # Do not include raw queries, passages, local paths or native error text.
            raise VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE,
                                "RAG index/model is missing, incompatible or unavailable.") from exc

    def diagnostics(self):
        r = self._retriever
        if r is None:
            return {"loaded": False}
        return {"loaded": True, "index_load_ms": self.index_load_ms,
                "model_load_ms": getattr(r.encoder, "load_ms", None),
                "last_timings": dict(r.last_timings), "index_id": r.index.manifest["index_id"],
                "corpus_status": r.index.manifest["corpus_status"], "rows": len(r.index.rows)}

    def readiness(self, *, warm_model=True):
        """Explicit startup check; index-only success never claims model readiness."""
        if type(warm_model) is not bool:
            raise TypeError("warm_model must be bool")
        started = perf_counter()
        try:
            retriever = self._load()
            if warm_model:
                retriever.warm_up()
            return {**self.diagnostics(), "state": "ready" if warm_model else "index_verified",
                    "model_checked": warm_model, "device": "cpu", "elapsed_ms": (perf_counter() - started) * 1000,
                    "dimension": retriever.index.manifest["dimension"],
                    "embedding": retriever.index.manifest["embedding"]}
        except VoiceRAGError:
            raise
        except Exception as exc:
            raise VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE, "RAG readiness check failed.") from exc


_default_service = RAGService()


def retrieve(query: str, top_k: int) -> list[Passage]:
    return _default_service.retrieve(query, top_k)


def check_ready(*, warm_model=True):
    """Check/warm the same default service used by public retrieve (off event loop)."""
    return _default_service.readiness(warm_model=warm_model)
