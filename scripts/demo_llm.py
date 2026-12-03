"""Day 1 standalone single-turn demo; no ASR, RAG or persistent history."""
import argparse
import json
from pathlib import Path

from voicerag.llm.backend import LLMConfig, LocalLLMBackend
from voicerag.common.errors import VoiceRAGError

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ("Bạn là VoiceRAG-Agent. Trả lời bằng tiếng Việt, ngắn gọn, dễ hiểu, "
          "giữ thuật ngữ chuyên ngành tiếng Anh khi phù hợp. "
          "Nếu không chắc chắn, hãy nói rõ. Không bịa nguồn trích dẫn.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/llm.yaml")
    p.add_argument("--question")
    args = p.parse_args()
    backend = LocalLLMBackend(LLMConfig.from_yaml(args.config))

    def ask(question):
        try:
            r = backend.generate([{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": question}])
        except (VoiceRAGError, ValueError) as exc:
            print(f"ERROR: {exc}")
            return False
        print("Agent:", r.text)
        print(json.dumps({"elapsed_ms": round(r.elapsed_ms, 2),
                          "prompt_tokens": r.prompt_tokens,
                          "completion_tokens": r.completion_tokens,
                          "finish_reason": r.finish_reason}, ensure_ascii=False))
        return True

    if args.question is not None:
        return 0 if ask(args.question) else 1
    print("Single-turn demo; type /exit to quit.")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if q == "/exit":
            return 0
        if q:
            ask(q)


if __name__ == "__main__":
    raise SystemExit(main())
