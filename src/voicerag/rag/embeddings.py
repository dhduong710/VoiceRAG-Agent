"""Pinned, local-only E5 encoder. CPU inference is lazy and serialized."""
from importlib.metadata import version
from pathlib import Path
from threading import RLock
from time import perf_counter

from voicerag.rag.config import RAGSettings

_MODEL_INIT_LOCK = RLock()
_TORCH_THREADS = None


def _configure_torch_threads(torch, requested):
    """Called under the process-wide initialization lock, before model code."""
    global _TORCH_THREADS
    if _TORCH_THREADS is None:
        torch.set_num_threads(requested)
        _TORCH_THREADS = requested
    elif _TORCH_THREADS != requested:
        raise ValueError("RAG CPU thread count must be consistent within one process")


SNAPSHOT_HASHES = {
    "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    "config.json": "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
    "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
    "1_Pooling/config.json": "987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0",
    "sentence_bert_config.json": "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "special_tokens_map.json": "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "tokenizer_config.json": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
}


def verify_snapshot(snapshot):
    from hashlib import sha256

    for name, expected in SNAPSHOT_HASHES.items():
        h = sha256()
        with (Path(snapshot) / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError(f"Pinned E5 snapshot checksum mismatch: {name}")


def _load_pread_model(snapshot, max_input_tokens):
    """Preserve the pinned ST modules while avoiding native mmap tensor slicing.

    This is local to this encoder: other services' Transformers loaders are not
    patched. The snapshot hashes above pin Transformer + mean Pooling + Normalize.
    """
    from safetensors.torch import load_file
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.models import Normalize, Pooling, Transformer
    from transformers import BertModel
    import torch

    class PreadBertModel(BertModel):
        @classmethod
        def get_init_context(cls, is_quantized, _is_ds_init_called):
            # Transformers 4.55 moves parameters to meta only AFTER allocating
            # each CPU tensor. Avoid that transient second embedding table.
            return [torch.device("meta"), *super().get_init_context(is_quantized, _is_ds_init_called)]

    class PreadTransformer(Transformer):
        def _load_model(self, model_name_or_path, config, cache_dir, backend, is_peft_model, **model_args):
            if backend != "torch" or is_peft_model or config.model_type != "bert":
                raise ValueError("Pinned E5 requires a plain CPU Torch model")
            state = load_file(str(Path(model_name_or_path) / "model.safetensors"), device="cpu", backend="pread")
            self.auto_model, info = PreadBertModel.from_pretrained(
                None, config=config, state_dict=state, local_files_only=True,
                trust_remote_code=False, output_loading_info=True,
            )
            if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise ValueError("Pinned E5 weights do not match the model configuration")
            # These two deterministic, nonpersistent Bert buffers are not loaded
            # from the checkpoint. Materialize them explicitly after meta init.
            embeddings = self.auto_model.embeddings
            embeddings.position_ids = torch.arange(config.max_position_embeddings, device="cpu").expand((1, -1))
            embeddings.token_type_ids = torch.zeros(embeddings.position_ids.size(), dtype=torch.long, device="cpu")
            if any(t.device.type != "cpu" for t in list(self.auto_model.parameters()) + list(self.auto_model.buffers())):
                raise ValueError("Pinned E5 has unmaterialized or non-CPU tensors")

    transformer = PreadTransformer(str(snapshot), max_seq_length=max_input_tokens, do_lower_case=False,
                                   config_args={"local_files_only": True, "trust_remote_code": False},
                                   tokenizer_args={"local_files_only": True, "trust_remote_code": False})
    pooling = Pooling.load(str(Path(snapshot) / "1_Pooling"))
    return SentenceTransformer(modules=[transformer, pooling, Normalize()], device="cpu")


class E5Encoder:
    def __init__(self, settings: RAGSettings):
        settings.validate()
        self.settings = settings
        self._model = None
        self._lock = RLock()
        self.load_ms = 0.0

    @property
    def identity(self):
        s = self.settings
        return {"implementation": "sentence_transformers_e5_v1", "model_id": s.model_id,
                "revision": s.revision, "dimension": s.dimension, "device": "cpu",
                "max_input_tokens": s.max_input_tokens, "query_prefix": "query: ",
                "passage_prefix": "passage: ", "normalized": True, "dtype": "float32",
                "weight_loading": "safetensors_pread_meta_v1", "snapshot_sha256": dict(SNAPSHOT_HASHES),
                "versions": {n: version(n) for n in ("torch", "sentence-transformers", "transformers", "numpy", "safetensors")}}

    def _load(self):
        if self._model is not None:
            return self._model
        started = perf_counter()
        s = self.settings
        snapshot = Path(s.model_cache) / ("models--" + s.model_id.replace("/", "--")) / "snapshots" / s.revision
        if not snapshot.is_dir():
            raise FileNotFoundError("Pinned E5 snapshot is missing; use the explicit model setup command")
        # Pin both weights and tokenizer/pooling/config; a revision name alone
        # cannot detect accidental modification of a local snapshot.
        verify_snapshot(snapshot)
        # Torch's thread setting is process-wide. Configure it before importing
        # model code, and never reconfigure it while another encoder may infer.
        with _MODEL_INIT_LOCK:
            import torch
            _configure_torch_threads(torch, s.threads)
            model = _load_pread_model(snapshot, s.max_input_tokens)
            model.max_seq_length = s.max_input_tokens
            model.eval()
            if model.device.type != "cpu" or model.get_sentence_embedding_dimension() != s.dimension:
                raise ValueError("Unexpected encoder device or dimension")
        self.load_ms = (perf_counter() - started) * 1000
        self._model = model
        return model

    @property
    def tokenizer(self):
        with self._lock:
            return self._load().tokenizer

    def _encode(self, texts, prefix):
        import numpy as np

        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Embedding input must be nonempty text")
        if not texts:
            return np.empty((0, self.settings.dimension), dtype=np.float32)
        with self._lock:
            model = self._load()
            inputs = [prefix + text for text in texts]
            lengths = [len(row) for row in model.tokenizer(inputs, add_special_tokens=True,
                       truncation=False, verbose=False)["input_ids"]]
            if max(lengths) > self.settings.max_input_tokens:
                raise ValueError("Embedding input exceeds 512 tokens; silent truncation is disabled")
            vectors = np.ascontiguousarray(model.encode(
                inputs, batch_size=self.settings.batch_size, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            ), dtype=np.float32)
            validate_vectors(vectors, len(texts), self.settings.dimension)
            return vectors

    def encode_passages(self, texts):
        return self._encode(texts, "passage: ")

    def encode_queries(self, texts):
        return self._encode(texts, "query: ")


def validate_vectors(vectors, count, dimension):
    import numpy as np

    if (vectors.shape != (count, dimension) or vectors.dtype != np.float32
            or not np.isfinite(vectors).all()
            or count and not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)):
        raise ValueError("Expected finite, normalized float32 embedding vectors")
