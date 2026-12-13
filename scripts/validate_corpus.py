"""Check corpus hashes, source/page links, token coverage and supplied gold IDs."""
import argparse
import json
from pathlib import Path

from voicerag.rag.chunking import ChunkPolicy, load_tokenizer
from voicerag.rag.corpus import validate_bundle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus-dir", type=Path, required=True)
    p.add_argument("--model-cache", type=Path, default=Path("models/rag/hub"))
    p.add_argument("--questions", type=Path, help="Reviewed canonical QA, not an unreleased draft")
    p.add_argument("--source-dir", type=Path, help="Recheck the original raw source file hashes")
    a = p.parse_args()
    manifest = json.loads((a.corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    policy = ChunkPolicy(**manifest["processing"]["chunk_policy"])
    result = validate_bundle(a.corpus_dir, load_tokenizer(a.model_cache, policy), questions=a.questions, source_dir=a.source_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
