import argparse
import csv
import wave
from pathlib import Path

import numpy as np

SR = 16000
VERSION = "white_noise_v1"


def read_wav(path):
    with wave.open(str(path), "rb") as file:
        if (file.getframerate(), file.getnchannels(),
                file.getsampwidth()) != (SR, 1, 2):
            raise ValueError(f"Invalid WAV format: {path}")
        pcm = np.frombuffer(
            file.readframes(file.getnframes()), dtype="<i2"
        )

    if not 0 < len(pcm) <= 30 * SR or not np.any(pcm):
        raise ValueError(f"Empty, silent or too long: {path}")

    return pcm


def write_wav(path, pcm):
    path.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, SR, 0, "NONE", "not compressed"))
        file.writeframes(pcm.astype("<i2").tobytes())


def rms(x):
    return np.sqrt(np.mean(x.astype(np.float64) ** 2))


def add_noise(pcm, snr_db, seed):
    signal = pcm.astype(np.float64)
    noise = np.random.default_rng(seed).standard_normal(len(signal))

    noise *= rms(signal) / (
        rms(noise) * 10 ** (snr_db / 20)
    )

    mixed = signal + noise
    gain = min(1.0, 32766 / np.max(np.abs(mixed)))
    output = np.rint(mixed * gain).astype("<i2")

    measured = 20 * np.log10(
        rms(signal * gain) / rms(output - signal * gain)
    )

    return output, float(measured), gain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("runtime/tv1-pilot"),
    )
    parser.add_argument("--source-manifest", type=Path)
    args = parser.parse_args()
    root = args.root

    if args.source_manifest:
        with args.source_manifest.open(
            encoding="utf-8", newline=""
        ) as file:
            sources = list(csv.DictReader(file))
    else:
        sources = [
            dict(
                audio_id=f"P{i:03d}_clean",
                question_id=f"P{i:03d}",
                speaker_code="S001",
                split="pilot",
                relative_path=f"clean/P{i:03d}.wav",
            )
            for i in range(1, 21)
        ]

    rows = []
    splits = {}
    ids = set()

    for i, source in enumerate(sources):
        audio_id = source["audio_id"]
        question_id = source["question_id"]
        split = source["split"]

        if (not audio_id or Path(audio_id).name != audio_id
                or audio_id in ids):
            raise ValueError(f"Invalid or duplicate audio ID: {audio_id}")

        ids.add(audio_id)

        if (not question_id or not source["speaker_code"]
                or split not in {"pilot", "train", "validation", "test"}):
            raise ValueError(f"Invalid metadata: {audio_id}")

        if splits.setdefault(question_id, split) != split:
            raise ValueError(f"Split mismatch: {question_id}")

        pcm = read_wav(root / source["relative_path"])

        common = dict(
            question_id=question_id,
            speaker_code=source["speaker_code"],
            split=split,
            duration_s=round(len(pcm) / SR, 4),
            sr_hz=SR,
        )

        rows.append(dict(
            common,
            audio_id=audio_id,
            relative_path=source["relative_path"],
            condition="clean-original",
            source_audio_id="",
            snr_db="",
            measured_snr_db="",
            noise_seed="",
            augmentation_version="",
            gain=1.0,
        ))

        for j, snr in enumerate((20, 10)):
            seed = 2026 + i * 2 + j
            noisy, measured, gain = add_noise(pcm, snr, seed)

            if abs(measured - snr) > 0.2:
                raise ValueError(f"SNR mismatch: {audio_id}")

            variant = f"{audio_id}_noise{snr}"
            relative = f"augmented/{variant}.wav"

            write_wav(root / relative, noisy)

            rows.append(dict(
                common,
                audio_id=variant,
                relative_path=relative,
                condition="noisy-light" if snr == 20 else "noisy-hard",
                source_audio_id=audio_id,
                snr_db=snr,
                measured_snr_db=round(measured, 4),
                noise_seed=seed,
                augmentation_version=VERSION,
                gain=round(gain, 8),
            ))

    if not rows or len({row["audio_id"] for row in rows}) != len(rows):
        raise ValueError("Empty manifest or duplicate output IDs")

    with (root / "audio_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Clean: {len(sources)}, noisy: {len(sources) * 2}, total: {len(rows)}")


if __name__ == "__main__":
    main()
