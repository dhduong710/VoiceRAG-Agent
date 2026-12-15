"""Summarize saved FLEURS ASR runs and inspect decoder scores on validation only."""

import argparse
import csv
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import median

from scripts.benchmark_asr import write_csv
from voicerag.asr.normalize import normalize_for_scoring
from voicerag.common.errors import ErrorCode

EDIT_TYPES = ("substitutions", "deletions", "insertions")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def clip_logprob(segments: list[dict]) -> float | None:
    total_ms = 0
    weighted_scores = []
    for segment in segments:
        score = segment.get("avg_logprob")
        duration_ms = segment["end_ms"] - segment["start_ms"]
        if score is not None and isfinite(score) and duration_ms > 0:
            total_ms += duration_ms
            weighted_scores.append(score * duration_ms)
    return fsum(weighted_scores) / total_ms if total_ms else None


def load_run(folder: Path, split: str, diagnose: bool = False) -> list[dict]:
    references = read_csv(folder / "reference_transcripts.csv")
    predictions = read_jsonl(folder / "asr_outputs.jsonl")
    errors = {row["audio_id"]: row for row in read_jsonl(folder / "asr_errors.jsonl")}
    clips = []

    for reference, prediction in zip(references, predictions, strict=True):
        audio_id = reference["audio_id"]
        if audio_id != prediction["audio_id"] or reference["split"] != split or prediction["split"] != split:
            raise ValueError(f"Reference and prediction do not match {split} for {audio_id} in {folder}")
        normalized = normalize_for_scoring(reference["reference_transcript"])
        if not normalized or prediction["status"] == ErrorCode.BAD_AUDIO.value:
            continue
        counts = {key: errors.get(audio_id, {}).get(key, 0) for key in EDIT_TYPES}
        clips.append({
            "audio_id": audio_id,
            "source_audio_id": reference["source_audio_id"],
            "reference_transcript": reference["reference_transcript"],
            "transcript": prediction["transcript"],
            "reference_words": len(normalized.split()),
            **counts,
            "word_errors": sum(counts.values()),
            "avg_logprob": clip_logprob(prediction["segments"]) if diagnose else None,
        })

    recorded = next(row for row in read_csv(folder / "asr_report.csv") if row["scope"] == "all")
    summary = edit_summary(clips)
    if len(clips) != int(recorded["speech_references"]) or not isclose(summary["wer"], float(recorded["wer"])):
        raise ValueError(f"Edit counts do not reproduce the saved word error rate in {folder}")
    return clips


def edit_summary(clips: list[dict]) -> dict:
    reference_words = sum(clip["reference_words"] for clip in clips)
    word_errors = sum(clip["word_errors"] for clip in clips)
    return {
        "clips": len(clips),
        "clips_with_edits": sum(clip["word_errors"] > 0 for clip in clips),
        "reference_words": reference_words,
        **{key: sum(clip[key] for clip in clips) for key in EDIT_TYPES},
        "word_errors": word_errors,
        "wer": word_errors / reference_words if reference_words else None,
    }


def noise_pairs(candidate: str, clean: list[dict], noisy: list[dict]) -> list[dict]:
    clean_by_id = {clip["source_audio_id"]: clip for clip in clean}
    noisy_by_id = {clip["source_audio_id"]: clip for clip in noisy}
    if len(clean_by_id) != len(clean) or len(noisy_by_id) != len(noisy) or clean_by_id.keys() != noisy_by_id.keys():
        raise ValueError(f"Expected one clean clip and one noisy clip per source recording for {candidate}")

    pairs = []
    for source_id, original in clean_by_id.items():
        variant = noisy_by_id[source_id]
        if not source_id or original["reference_transcript"] != variant["reference_transcript"]:
            raise ValueError(f"Expected identical reference text for the paired WAVs for {source_id}")
        pairs.append({
            "candidate": candidate,
            "source_audio_id": source_id,
            "clean_audio_id": original["audio_id"],
            "noisy_audio_id": variant["audio_id"],
            "reference_transcript": original["reference_transcript"],
            "clean_transcript": original["transcript"],
            "noisy_transcript": variant["transcript"],
            "reference_words": original["reference_words"],
            "clean_word_errors": original["word_errors"],
            "noisy_word_errors": variant["word_errors"],
            "delta_word_errors": variant["word_errors"] - original["word_errors"],
        })
    return pairs


def logprob_groups(condition: str, clips: list[dict]) -> list[dict]:
    ordered = sorted(
        (clip for clip in clips if clip["avg_logprob"] is not None),
        key=lambda clip: (clip["avg_logprob"], clip["audio_id"]),
    )
    group_count = min(3, len(ordered))
    groups = []
    for index in range(group_count):
        members = ordered[index * len(ordered) // group_count:(index + 1) * len(ordered) // group_count]
        scores = [clip["avg_logprob"] for clip in members]
        groups.append({
            "condition": condition,
            "score_group": index + 1,
            "total_clips": len(clips),
            "clips_with_scores": len(ordered),
            "min_avg_logprob": scores[0],
            "median_avg_logprob": median(scores),
            "max_avg_logprob": scores[-1],
            **edit_summary(members),
        })
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="FLEURS experiment directory with selection.json")
    args = parser.parse_args()

    root = args.run_dir
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    selected = selection["candidate"]
    clean = {
        candidate: load_run(root / "clean" / candidate, "validation", diagnose=candidate == selected)
        for candidate in selection["clean_order"]
    }
    noisy = {
        candidate: load_run(root / "noise10" / candidate, "validation", diagnose=candidate == selected)
        for candidate in selection["paired_order"]
    }
    test = load_run(root / "test" / selected, "test")
    edit_rows = [
        {"split": "validation", "condition": condition, "candidate": candidate, **edit_summary(clips)}
        for condition, runs in (("clean", clean), ("gaussian_10db", noisy))
        for candidate, clips in runs.items()
    ]
    edit_rows.append({"split": "test", "condition": "original", "candidate": selected, **edit_summary(test)})

    pairs = [pair for candidate in noisy for pair in noise_pairs(candidate, clean[candidate], noisy[candidate])]
    score_groups = [
        group
        for condition, clips in (
            ("pooled", clean[selected] + noisy[selected]),
            ("clean", clean[selected]),
            ("gaussian_10db", noisy[selected]),
        )
        for group in logprob_groups(condition, clips)
    ]
    if not score_groups:
        raise ValueError("No decoder log-probabilities found on the selected validation outputs")

    analysis_dir = root / "analysis"
    analysis_dir.mkdir(exist_ok=True)
    write_csv(analysis_dir / "error_breakdown.csv", edit_rows)
    write_csv(analysis_dir / "noise_pairs.csv", pairs)
    write_csv(analysis_dir / "decoder_score_groups.csv", score_groups)
    print(f"Analyzed {len(test)} test clips and {len(pairs)} validation pairs across the two finalists")
    print(f"Saved error breakdown, paired transcripts and validation diagnostics to {analysis_dir}")


if __name__ == "__main__":
    main()
