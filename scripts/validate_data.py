"""Validate held-out QA, splits, audio manifest and ASR joins before evaluation."""
import argparse
from pathlib import Path

from voicerag.evaluation import load_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--asr-model", required=True)
    parser.add_argument("--corpus-id", default="corpus_v1")
    parser.add_argument("--split", choices=("test", "val", "validation"), default="test")
    args = parser.parse_args()
    data = args.data_dir
    try:
        cases = load_cases(data / "qa/questions.jsonl", data / "speech/audio_manifest.csv",
                           data / "asr/asr_outputs.jsonl", data / "splits/split_map.csv",
                           split=args.split, model_id=args.asr_model, corpus_id=args.corpus_id)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{len(cases)} audio pairs, {len({case.question_id for case in cases})} unique questions.")


if __name__ == "__main__":
    main()
