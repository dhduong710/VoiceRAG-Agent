"""Export app timing rows and aggregate p50/p95 across completed and failed turns."""
import argparse
from pathlib import Path
from statistics import median

from voicerag.evaluation import p95, read_rows, write_csv

STAGES = ("vad", "asr", "prepare_query", "retrieve", "respond", "tts", "playback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("mock", "pilot", "real"))
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        data = [r for r in read_rows(args.log) if r["mode"] == args.mode]
        if not data:
            raise ValueError(f"No {args.mode} turns found in {args.log}")
        args.out.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    details = [dict(r, **{f"{s}_ms": r["stage_timings_ms"].get(s) for s in STAGES}) for r in data]
    fields = ["mode", "request_id", "channel", "status", "error", "route", "elapsed_ms"]
    write_csv(args.out / "E2E_latency.csv", details, [*fields, *(f"{s}_ms" for s in STAGES)])
    summary = []
    for channel in sorted({r["channel"] for r in data}):
        selected = [r for r in data if r["channel"] == channel]
        durations = [r["elapsed_ms"] for r in selected]
        summary.append(dict(mode=args.mode, channel=channel, n=len(selected),
                            completed_n=sum(r["status"] == "completed" for r in selected),
                            failed_n=sum(r["status"] == "failed" for r in selected),
                            interrupted_n=sum(r["status"] == "interrupted" for r in selected),
                            p50_ms=median(durations), p95_ms=p95(durations)))
    write_csv(args.out / "latency_summary.csv", summary, list(summary[0]))
    print(f"{len(details)} {args.mode} turn timings | {args.out}")


if __name__ == "__main__":
    main()
