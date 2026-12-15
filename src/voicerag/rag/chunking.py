"""Single-page chunks measured with the pinned embedding tokenizer (M2)."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from voicerag.rag.ingest import digest


@dataclass(frozen=True)
class ChunkPolicy:
    chunk_tokens: int = 350  # Includes passage prefix and special tokens.
    overlap_tokens: int = 60  # Content tokens, not characters or whitespace words.
    max_input_tokens: int = 512
    prefix: str = "passage: "
    model_id: str = "intfloat/multilingual-e5-small"
    revision: str = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    strategy: str = "single_page_paragraph_token_v1"

    def validate(self):
        if (type(self.chunk_tokens) is not int or type(self.overlap_tokens) is not int
                or not 16 <= self.chunk_tokens <= self.max_input_tokens <= 512
                or not 0 <= self.overlap_tokens < self.chunk_tokens // 2):
            raise ValueError("Require 16 <= chunk_tokens <= 512 and overlap < half the budget")

    @property
    def policy_id(self):
        self.validate()
        return digest(json.dumps(asdict(self), sort_keys=True).encode("utf-8"))[:16]


def load_tokenizer(cache_dir: str | Path, policy: ChunkPolicy):
    """Local-only tokenizer; no inference, GPU initialization or implicit download."""
    from transformers import AutoTokenizer

    policy.validate()
    snapshot = (Path(cache_dir) / ("models--" + policy.model_id.replace("/", "--"))
                / "snapshots" / policy.revision)
    if not snapshot.is_dir():
        raise ValueError("Pinned tokenizer missing; run the explicit M1 model download first")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True,
                                             trust_remote_code=False)
    if not tokenizer.is_fast:
        raise ValueError("Fast tokenizer offsets are required for source-preserving chunks")
    return tokenizer


def token_count(tokenizer, text: str, policy: ChunkPolicy) -> int:
    return len(tokenizer(policy.prefix + text, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])


def chunk_page(page: dict, tokenizer, policy: ChunkPolicy) -> list[dict]:
    policy.validate()
    text = page["text"]
    if not text:
        return []
    offsets = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False,
                        return_offsets_mapping=True)["offset_mapping"]
    offsets = [(lo, hi) for lo, hi in offsets if hi > lo]
    if not offsets:
        raise ValueError("Nonempty page yielded no tokenizer offsets")
    ends = [hi for _, hi in offsets]
    if ends != sorted(ends):
        raise ValueError("Tokenizer offsets must preserve source order")
    boundaries = [m.end() for m in re.finditer(r"\n\s*\n|[.!?](?:[\"”')\]]*)\s+|\n", text)]
    prefix_tokens = token_count(tokenizer, "", policy)
    if policy.overlap_tokens >= policy.chunk_tokens - prefix_tokens:
        raise ValueError("Overlap leaves no forward progress after prefix tokens")
    cursor, chunks = 0, []
    while cursor < len(text):
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor == len(text):
            break
        start_idx = bisect_right(ends, cursor)
        end_idx = min(len(offsets), start_idx + policy.chunk_tokens - prefix_tokens)
        end = len(text) if end_idx == len(offsets) else offsets[end_idx - 1][1]
        while end > cursor and token_count(tokenizer, text[cursor:end].rstrip(), policy) > policy.chunk_tokens:
            previous = end
            while end_idx > start_idx and offsets[end_idx - 1][1] >= previous:
                end_idx -= 1
            end = offsets[end_idx - 1][1] if end_idx > start_idx else cursor
        if end <= cursor:
            raise ValueError("Cannot fit a source character in the chunk token budget")
        if end < len(text):
            for boundary in reversed(boundaries):
                if cursor < boundary <= end:
                    n = token_count(tokenizer, text[cursor:boundary].rstrip(), policy)
                    if n >= policy.chunk_tokens // 2:
                        end = boundary
                        break
        content = text[cursor:end].rstrip()
        end = cursor + len(content)
        count = token_count(tokenizer, content, policy)
        ordinal = len(chunks) + 1
        chunk_id = (f"{page['doc_id']}_p{page['page']:04d}_{policy.policy_id}"
                    f"_c{ordinal:04d}_{digest(content.encode('utf-8'))[:12]}")
        chunks.append({"chunk_id": chunk_id, "doc_id": page["doc_id"],
                       "page_start": page["page"], "page_end": page["page"],
                       "heading": page["heading"], "heading_status": "heuristic_unverified", "text": content,
                       "source_hash": page["source_hash"], "char_start": cursor, "char_end": end,
                       "token_count": count, "chunk_policy_id": policy.policy_id})
        if end >= len(text.rstrip()):
            break
        end_idx = bisect_right(ends, end)
        next_idx = max(start_idx + 1, end_idx - policy.overlap_tokens)
        next_cursor = end if policy.overlap_tokens == 0 else min(end, offsets[min(next_idx, len(offsets) - 1)][0])
        cursor = next_cursor if next_cursor > cursor else end
    return chunks
