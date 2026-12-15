"""Run B0/B1/B2 on held-out inputs or run a clearly marked mock smoke test."""
import argparse
import asyncio
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import yaml

from voicerag.agent.orchestrator import Pipeline
from voicerag.agent.services import load_services
from voicerag.evaluation import BASELINES, METRICS, evaluate, load_cases, mock_cases, summarize, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("mock", "real"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", choices=("test", "val", "validation"), default="test")
    parser.add_argument("--asr-model")
    parser.add_argument("--baselines", nargs="+", choices=BASELINES, default=BASELINES)
    parser.add_argument("--llm-config", type=Path, default=Path("configs/llm.yaml"))
    parser.add_argument("--llm-url")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    paths = {}
    baselines = tuple(dict.fromkeys(args.baselines))
    if args.mode == "real" and args.split == "test" and "B2" in baselines:
        parser.error("TV4 B2 is a development candidate. Use validation only; official test requires the reviewed TV3 replay/method freeze protocol.")
    try:
        services = load_services(args.mode, llm_config=args.llm_config, llm_url=args.llm_url)
        if "B2" in baselines and services.repair_query is None:
            raise ValueError("B2 requires TV4's ASR-aware query-repair service. "
                             "Use --baselines B0 B1 when the corpus and ASR outputs are ready.")
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        top_k = int(config["top_k"])
        timeout = float(config["stage_timeout_s"])
        corpus_id = config["corpus_id"]
        if top_k <= 0 or timeout <= 0:
            raise ValueError("top_k and stage_timeout_s must be positive")
        if args.mode == "mock":
            cases = mock_cases()
        else:
            if not args.asr_model:
                raise ValueError("--asr-model is required in real mode")
            paths = {
                "questions": args.data_dir / "qa/questions.jsonl",
                "audio": args.data_dir / "speech/audio_manifest.csv",
                "asr": args.data_dir / "asr/asr_outputs.jsonl",
                "splits": args.data_dir / "splits/split_map.csv",
            }
            cases = load_cases(**paths, split=args.split, model_id=args.asr_model, corpus_id=corpus_id)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        out = args.out or Path("artifacts/runs") / f"{args.mode}-{timestamp}"
        out.mkdir(parents=True, exist_ok=False)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    pipeline = Pipeline(services, timeout, top_k)
    try:
        rows = asyncio.run(evaluate(pipeline, cases, args.mode, baselines))
    finally:
        pipeline.close()
    summary = summarize(rows)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_csv(out / "scores.csv", rows, ["mode", "baseline", "question_id", "audio_id",
              "condition", "answerable", "route", "status", "error", "action", "elapsed_ms", "recorded_asr_ms",
              *METRICS])
    write_csv(out / "summary.csv", summary, list(summary[0]))
    snapshots = {label: sha256(path.read_bytes()).hexdigest() for label, path in paths.items()}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                    text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit = dirty = None
    manifest = {"mode": args.mode, "timestamp_utc": timestamp, "split": args.split,
                "corpus_id": corpus_id if args.mode == "real" else "mock-fixture",
                "top_k": top_k, "stage_timeout_s": timeout, "asr_model": args.asr_model,
                "baselines": baselines,
                "input_sha256": snapshots, "git_commit": commit, "git_dirty": dirty}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    n_failed = sum(row["status"] != "ok" for row in rows)
    print(f"{args.mode.upper()} | {len(rows)} baseline rows | {n_failed} failed | {out}")
    return int(n_failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
