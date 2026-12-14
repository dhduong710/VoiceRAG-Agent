"""Build a TV3 M2 candidate bundle from an approved registry (CPU tokenizer only)."""
import argparse
from pathlib import Path

import yaml

from voicerag.rag.chunking import ChunkPolicy, load_tokenizer
from voicerag.rag.corpus import build_corpus


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New bundle directory; existing output is never overwritten")
    p.add_argument("--scope", choices=("pilot", "official"), required=True)
    p.add_argument("--corpus-id", required=True)
    p.add_argument("--config", type=Path, default=Path("configs/rag.yaml"))
    p.add_argument("--model-cache", type=Path, default=Path("models/rag/hub"))
    p.add_argument("--strip-repeated-margins", action="store_true")
    a = p.parse_args()
    config = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    policy = ChunkPolicy(chunk_tokens=config["chunk_tokens"], overlap_tokens=config["overlap_tokens"])
    if config["embedding_model"] != policy.model_id:
        p.error("Config model must match the pinned M2 tokenizer")
    tokenizer = load_tokenizer(a.model_cache, policy)
    result = build_corpus(a.registry, a.source_dir, a.out, corpus_id=a.corpus_id, scope=a.scope,
                          tokenizer=tokenizer, policy=policy, strip_margins=a.strip_repeated_margins)
    print(f"CANDIDATE | {result['scope']} | {result['stats']} | {a.out}")
    print("NOT FROZEN: source/chunk review and official gold approval remain separate.")


if __name__ == "__main__":
    main()
