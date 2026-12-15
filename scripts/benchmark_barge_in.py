import csv
import wave
from pathlib import Path

import numpy as np

from voicerag.audio.capture import iter_pcm_frames
from voicerag.audio.service import feed, reset_session, set_playback

ROOT = Path("runtime/tv1-pilot")
OUTPUT = ROOT / "barge-in"
SR = 16000


def read_pcm(path):
    with wave.open(str(path), "rb") as file:
        assert (file.getframerate(), file.getnchannels(),
                file.getsampwidth()) == (SR, 1, 2)
        return file.readframes(file.getnframes())


def save_segment(path, segment):
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, SR, 0, "NONE", "not compressed"))
        file.writeframes(segment.pcm16)


def evaluate(case_id, condition, pcm, gold=None):
    elapsed_ms = 0.0
    triggers = []
    segments = []

    reset_session(case_id)

    try:
        set_playback(case_id, True)

        for frame in iter_pcm_frames(pcm + bytes(SR * 2)):
            elapsed_ms += len(frame) / 32

            for event in feed(frame, SR, case_id):
                if event.type == "barge_in":
                    triggers.append(elapsed_ms)
                    set_playback(case_id, False)

                elif event.type == "speech_end":
                    segments.append(event.segment)

    finally:
        reset_session(case_id)

    expected = gold is not None
    triggered = bool(triggers)
    trigger_ms = triggers[0] if triggered else None

    success = (
        expected
        and triggered
        and gold[0] <= trigger_ms <= gold[1]
    )

    result = dict(
        case_id=case_id,
        condition=condition,
        expected_interrupt=int(expected),
        triggered=int(triggered),
        success=int(success) if expected else "",
        false_trigger=int(triggered and (
            not expected or trigger_ms < gold[0]
        )),
        trigger_count=len(triggers),
        trigger_ms=trigger_ms if triggered else "",
        detection_latency_ms="",
        segment_count=len(segments),
        start_clipping_ms="",
        end_clipping_ms="",
        segment_preserved="",
    )

    if expected and success:
        result["detection_latency_ms"] = round(
            trigger_ms - gold[0], 2
        )

    if expected:
        matching = [
            segment for segment in segments
            if segment.end_ms > gold[0]
            and segment.start_ms < gold[1]
        ]

        result["segment_preserved"] = 0

        if matching:
            start_clip = max(0, matching[0].start_ms - gold[0])
            end_clip = max(0, gold[1] - matching[-1].end_ms)

            result.update(
                start_clipping_ms=start_clip,
                end_clipping_ms=end_clip,
                segment_preserved=int(
                    len(segments) == 1
                    and start_clip == 0
                    and end_clip == 0
                ),
            )

        for i, segment in enumerate(segments, 1):
            save_segment(
                OUTPUT / "segments" / f"{case_id}_{i:02d}.wav",
                segment,
            )

    print(
        f"{case_id}: triggered={int(triggered)}, "
        f"success={result['success']}, "
        f"false_trigger={result['false_trigger']}, "
        f"latency={result['detection_latency_ms']} ms"
    )

    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    (OUTPUT / "segments").mkdir(parents=True, exist_ok=True)

    with (ROOT / "ground_truth.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        gold = {
            row["question_id"]: (
                float(row["speech_start_ms"]),
                float(row["speech_end_ms"]),
            )
            for row in csv.DictReader(file)
        }

    rows = []

    for i in range(1, 11):
        question_id = f"P{i:03d}"
        pcm = read_pcm(ROOT / "clean" / f"{question_id}.wav")

        rows.append(evaluate(
            f"interrupt_{question_id}",
            "user-speech",
            pcm,
            gold[question_id],
        ))

    for i in range(10):
        if i == 0:
            pcm = bytes(SR * 2 * 5)
        else:
            rng = np.random.default_rng(2026 + i)
            noise = rng.normal(0, 1000, SR * 5)
            pcm = np.clip(
                np.rint(noise), -32768, 32767
            ).astype("<i2").tobytes()

        rows.append(evaluate(
            f"control_{i + 1:02d}",
            "non-speech",
            pcm,
        ))

    for i in range(11, 21):
        question_id = f"P{i:03d}"
        pcm = read_pcm(ROOT / "clean" / f"{question_id}.wav")

        samples = np.frombuffer(pcm, dtype="<i2")
        echo = np.rint(
            samples.astype(np.float64) * 0.2
        ).astype("<i2")

        rows.append(evaluate(
            f"echo_{question_id}",
            "simulated-playback-leakage",
            echo.tobytes(),
        ))

    summary = []

    for condition in (
        "user-speech",
        "non-speech",
        "simulated-playback-leakage",
    ):
        group = [r for r in rows if r["condition"] == condition]
        n = len(group)
        positive = condition == "user-speech"

        success = sum(r["success"] == 1 for r in group)
        false_triggers = sum(r["false_trigger"] for r in group)

        latency = [
            r["detection_latency_ms"]
            for r in group
            if r["detection_latency_ms"] != ""
        ]

        summary.append(dict(
            condition=condition,
            samples=n,
            successful_interrupts=success if positive else "",
            success_rate_pct=100 * success / n if positive else "",
            false_triggers=false_triggers,
            false_trigger_rate_pct=100 * false_triggers / n,
            latency_p50_ms=round(float(np.percentile(latency, 50)), 2)
                if latency else "",
            latency_p95_ms=round(float(np.percentile(latency, 95)), 2)
                if latency else "",
            preserved_segments=sum(
                r["segment_preserved"] == 1 for r in group
            ) if positive else "",
        ))

    write_csv(OUTPUT / "barge_in_eval.csv", rows)
    write_csv(OUTPUT / "barge_in_summary.csv", summary)

    print("\nBenchmark summary:")

    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
