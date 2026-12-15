"""Export app timing rows and aggregate p50/p95 across completed and failed turns.

E2E_latency.csv has one row per turn. latency_summary.csv has one row per
channel with total and per-stage p50/p95. Failed and interrupted turns stay in
the totals so that latency is not reported only for successful turns.
"""
import argparse
from pathlib import Path
from statistics import median

from voicerag.evaluation import p95, read_rows, write_csv

STAGES = ("vad", "asr", "prepare_query", "retrieve", "respond", "tts", "playback")
FIELDS = ["mode", "request_id", "channel", "asr", "status", "error", "route", "audio_ms", "elapsed_ms"]


def export(data, out: Path, mode: str):
    out.mkdir(parents=True, exist_ok=False)
    details = [dict(r, **{f"{s}_ms": r["stage_timings_ms"].get(s) for s in STAGES}) for r in data]
    write_csv(out / "E2E_latency.csv", details, [*FIELDS, *(f"{s}_ms" for s in STAGES)])
    summary = []
    for channel in sorted({r["channel"] for r in data}):
        selected = [r for r in data if r["channel"] == channel]
        durations = [r["elapsed_ms"] for r in selected]
        row = {"mode": mode, "channel": channel, "n": len(selected),
                   "completed_n": sum(r["status"] == "completed" for r in selected),
                   "failed_n": sum(r["status"] == "failed" for r in selected),
                   "interrupted_n": sum(r["status"] == "interrupted" for r in selected),
                   "p50_ms": round(median(durations), 3), "p95_ms": p95(durations)}
        for stage in STAGES:
            values = [r["stage_timings_ms"][stage] for r in selected if stage in r["stage_timings_ms"]]
            row[f"{stage}_n"] = len(values)
            row[f"{stage}_p50_ms"] = round(median(values), 3) if values else None
            row[f"{stage}_p95_ms"] = p95(values) if values else None
        summary.append(row)
    write_csv(out / "latency_summary.csv", summary, list(summary[0]))
    return details, summary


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
        details, _ = export(data, args.out, args.mode)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"{len(details)} {args.mode} turn timings | {args.out}")


if __name__ == "__main__":
    main()
