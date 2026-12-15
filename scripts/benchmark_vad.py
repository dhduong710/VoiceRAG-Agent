import csv
import json
import wave
from pathlib import Path
from time import perf_counter

import numpy as np

from voicerag.audio.capture import iter_pcm_frames
from voicerag.audio.config import load_audio_config
from voicerag.audio.service import feed, reset_session, set_playback

ROOT = Path("runtime/tv1-pilot")
OUTPUT = ROOT / "benchmark"
SR = 16000


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_pcm(path):
    with wave.open(str(path), "rb") as file:
        assert (file.getframerate(), file.getnchannels(),
                file.getsampwidth()) == (SR, 1, 2)
        return file.readframes(file.getnframes())


def save_segment(path, segment):
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(segment.sr_hz)
        file.writeframes(segment.pcm16)


def evaluate(row, gold):
    audio_id = row["audio_id"]
    pcm = read_pcm(ROOT / row["relative_path"])
    duration_ms = len(pcm) / 32
    segments = []
    starts = 0
    elapsed = 0.0

    if gold is not None:
        start, end = gold
        assert 0 <= start < end <= duration_ms, audio_id

    reset_session(audio_id)

    try:
        set_playback(audio_id, False)
        clock = perf_counter()

        for frame in iter_pcm_frames(pcm):
            elapsed += len(frame) / 32

            for event in feed(frame, SR, audio_id):
                if event.type == "speech_start":
                    starts += 1
                elif event.type == "speech_end":
                    segments.append((event.segment, elapsed))

        processing_ms = (perf_counter() - clock) * 1000

    finally:
        reset_session(audio_id)

    for i, (segment, _) in enumerate(segments, 1):
        save_segment(
            OUTPUT / "segments" / f"{audio_id}_{i:02d}.wav",
            segment,
        )

    result = dict(
        audio_id=audio_id,
        question_id=row.get("question_id", ""),
        condition=row["condition"],
        duration_ms=round(duration_ms, 2),
        speech_starts=starts,
        segment_count=len(segments),
        detected=0,
        false_trigger=0,
        fragmented=0,
        incomplete=int(starts > len(segments)),
        gold_start_ms="",
        gold_end_ms="",
        predicted_start_ms="",
        predicted_end_ms="",
        start_clipping_ms="",
        end_clipping_ms="",
        endpoint_latency_ms="",
        processing_ms=round(processing_ms, 3),
        real_time_factor=round(processing_ms / duration_ms, 5),
    )

    if gold is None:
        result["false_trigger"] = int(starts > 0 or bool(segments))
        return result

    result["gold_start_ms"] = start
    result["gold_end_ms"] = end

    matching = [
        (segment, arrival)
        for segment, arrival in segments
        if segment.end_ms > start and segment.start_ms < end
    ]

    result["detected"] = int(bool(matching))
    result["fragmented"] = int(len(matching) > 1)
    result["false_trigger"] = int(len(segments) > len(matching))

    if matching:
        first = matching[0][0]
        last, arrival = matching[-1]

        result.update(
            predicted_start_ms=first.start_ms,
            predicted_end_ms=last.end_ms,
            start_clipping_ms=max(0, first.start_ms - start),
            end_clipping_ms=max(0, end - last.end_ms),
            endpoint_latency_ms=round(arrival - end, 2),
        )

    return result


def percentile(rows, key, p):
    values = [float(row[key]) for row in rows if row[key] != ""]
    return round(float(np.percentile(values, p)), 3) if values else ""


def summarize(rows):
    conditions = [
        "clean-original",
        "noisy-light",
        "noisy-hard",
        "silence",
        "noise-only",
    ]

    summary = []

    for condition in conditions:
        group = [row for row in rows if row["condition"] == condition]
        n = len(group)
        detected = sum(row["detected"] for row in group)
        control = condition in {"silence", "noise-only"}

        summary.append(dict(
            condition=condition,
            samples=n,
            detected=detected if not control else "",
            detection_rate_pct=round(detected / n * 100, 2)
                if not control else "",
            false_trigger_files=sum(row["false_trigger"] for row in group),
            fragmented_files=sum(row["fragmented"] for row in group),
            incomplete_files=sum(row["incomplete"] for row in group),
            start_clipped_files=sum(
                row["start_clipping_ms"] != ""
                and row["start_clipping_ms"] > 0 for row in group
            ),
            end_clipped_files=sum(
                row["end_clipping_ms"] != ""
                and row["end_clipping_ms"] > 0 for row in group
            ),
            start_clipping_max_ms=percentile(group, "start_clipping_ms", 100),
            end_clipping_max_ms=percentile(group, "end_clipping_ms", 100),
            endpoint_p50_ms=percentile(group, "endpoint_latency_ms", 50),
            endpoint_p95_ms=percentile(group, "endpoint_latency_ms", 95),
            processing_p50_ms=percentile(group, "processing_ms", 50),
            processing_p95_ms=percentile(group, "processing_ms", 95),
            rtf_p50=percentile(group, "real_time_factor", 50),
        ))

    return summary


def main():
    (OUTPUT / "segments").mkdir(parents=True, exist_ok=True)

    for path in (OUTPUT / "segments").glob("*.wav"):
        path.unlink()

    labels = read_csv(ROOT / "ground_truth.csv")

    gold = {
        row["question_id"]: (
            float(row["speech_start_ms"]),
            float(row["speech_end_ms"]),
        )
        for row in labels
    }

    assert len(labels) == len(gold) == 20
    assert set(gold) == {f"P{i:03d}" for i in range(1, 21)}

    sources = read_csv(ROOT / "audio_manifest.csv")
    assert len(sources) == 60

    sources.extend([
        dict(
            audio_id="control_silence",
            condition="silence",
            relative_path="controls/silence.wav",
        ),
        dict(
            audio_id="control_noise",
            condition="noise-only",
            relative_path="controls/noise_only.wav",
        ),
    ])

    rows = []

    for i, source in enumerate(sources, 1):
        result = evaluate(source, gold.get(source.get("question_id")))
        rows.append(result)

        print(
            f"[{i:02d}/{len(sources)}] {result['audio_id']} "
            f"segments={result['segment_count']} "
            f"processing={result['processing_ms']:.1f}ms"
        )

    summary = summarize(rows)

    write_csv(OUTPUT / "vad_eval.csv", rows)
    write_csv(OUTPUT / "vad_summary.csv", summary)

    with (OUTPUT / "config.json").open("w") as file:
        json.dump(load_audio_config(), file, indent=2)

    for row in summary:
        print(row)

    print("Benchmark complete")


if __name__ == "__main__":
    main()
