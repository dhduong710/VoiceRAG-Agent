"""TV3 settings; importing service/config never imports model or FAISS libraries."""
from dataclasses import dataclass
from pathlib import Path
import math
import os
import re

ROOT = Path(__file__).resolve().parents[3]
MODEL_ID = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


@dataclass(frozen=True)
class RAGSettings:
    corpus_dir: Path
    index_dir: Path
    corpus_id: str
    corpus_hash: str
    model_cache: Path = ROOT / "models/rag/hub"
    model_id: str = MODEL_ID
    revision: str = REVISION
    dimension: int = 384
    max_input_tokens: int = 512
    batch_size: int = 16
    threads: int = 4
    min_score: float | None = None
    threshold_validation_id: str | None = None

    def validate(self):
        if not self.corpus_id or not re.fullmatch(r"[0-9a-f]{64}", self.corpus_hash):
            raise ValueError("A corpus ID and exact SHA-256 fingerprint are required")
        if self.model_id != MODEL_ID or self.revision != REVISION or self.dimension != 384:
            raise ValueError("M3 requires the pinned multilingual E5 small model")
        if (self.max_input_tokens != 512 or type(self.batch_size) is not int or self.batch_size < 1
                or type(self.threads) is not int or self.threads < 1):
            raise ValueError("Invalid encoder length/batch/thread settings")
        if self.min_score is not None:
            if (type(self.min_score) not in (int, float) or not math.isfinite(self.min_score)
                    or not -1 <= self.min_score <= 1 or not self.threshold_validation_id):
                raise ValueError("A finite cosine cutoff needs an explicit validation run ID")


def load_settings(path=None):
    import yaml

    path = Path(path or os.environ.get("VOICERAG_RAG_CONFIG", ROOT / "configs/rag.yaml"))
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("index_backend") != "faiss":
        raise ValueError("Expected a FAISS RAG configuration")

    def location(key, default=None):
        value = data.get(key, default)
        if not isinstance(value, str) or not value:
            raise ValueError(f"Missing path setting: {key}")
        result = Path(value)
        return result if result.is_absolute() else ROOT / result

    settings = RAGSettings(
        corpus_dir=location("corpus_dir"), index_dir=location("index_dir"),
        corpus_id=data["corpus_id"], corpus_hash=data["corpus_hash"],
        model_cache=location("model_cache", "models/rag/hub"),
        model_id=data["embedding_model"], revision=data["embedding_revision"],
        batch_size=data.get("embedding_batch_size", 16), threads=data.get("cpu_threads", 4),
        min_score=data.get("min_score"), threshold_validation_id=data.get("threshold_validation_id"),
    )
    settings.validate()
    return settings
