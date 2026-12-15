"""Export the Vietnamese FLEURS validation recordings and noise variants."""

import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from datasets import Audio, Dataset, load_dataset

DATASET_ID = "google/fleurs"
DATASET_CONFIG = "vi_vn"
SPLIT = "validation"
SAMPLE_RATE = 16_000
NOISE_LEVELS = (20, 10)


def noisy_audio(signal: np.ndarray, snr_db: int, seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).standard_normal(signal.shape)
    noise *= np.sqrt(np.mean(signal**2) / (np.mean(noise**2) * 10 ** (snr_db / 10)))
    mixture = signal + noise
    # Apply one gain to the mixture so clipping does not change the target SNR.
    return mixture * min(1.0, 0.99 / np.max(np.abs(mixture)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrow", type=Path, help="Optional cached vi_vn fleurs-validation.arrow")
    parser.add_argument("--subset-config", type=Path, help="Reproduce a fixed validation subset")
    parser.add_argument("--revision", help="FLEURS revision when preparing a new pilot")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    if args.arrow is not None and args.arrow.name != "fleurs-validation.arrow":
        parser.error("Select the FLEURS validation Arrow file")
    if args.subset_config is not None:
        if any(value is not None for value in (args.revision, args.samples, args.seed)):
            parser.error("Use --subset-config by itself or specify --revision and optional --samples and --seed")
        locked = json.loads(args.subset_config.read_text(encoding="utf-8"))
        if (locked["dataset_id"], locked["dataset_config"], locked["split"]) != (DATASET_ID, DATASET_CONFIG, SPLIT):
            parser.error("The subset configuration must describe Vietnamese FLEURS validation")
        if tuple(locked["generated_noise"]["snr_db"]) != NOISE_LEVELS:
            parser.error("The subset configuration must specify the original 20 dB and 10 dB noise levels")
        revision, sample_count, seed = locked["dataset_revision"], locked["source_recordings"], locked["seed"]
    else:
        locked = None
        revision = args.revision
        sample_count = args.samples if args.samples is not None else 20
        seed = args.seed if args.seed is not None else 42
    if not revision:
        parser.error("Provide a pinned --revision or --subset-config")
    if sample_count < 1 or seed < 0 or args.out_dir.exists():
        parser.error("Use a positive sample count, a non-negative seed and a new output directory")

    if args.arrow is None:
        dataset = load_dataset(DATASET_ID, DATASET_CONFIG, split=SPLIT, revision=revision)
    else:
        dataset = Dataset.from_file(str(args.arrow))
    dataset = dataset.cast_column("audio", Audio(decode=False))
    # Multiple recordings can have the same FLEURS sentence ID.
    # Sample distinct sentences before constructing their audio variants.
    by_sentence = {}
    for index, source_id in enumerate(dataset["id"]):
        by_sentence.setdefault(source_id, []).append(index)
    if sample_count > len(by_sentence):
        parser.error(f"Only {len(by_sentence)} distinct sentence IDs are available")

    rng = random.Random(seed)
    sentence_ids = rng.sample(sorted(by_sentence), sample_count)
    indices = sorted(rng.choice(by_sentence[source_id]) for source_id in sentence_ids)
    if locked is not None and indices != locked["selected_indices"]:
        parser.error("Selected validation rows differ from the fixed subset. Check the dataset revision and split")
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir.parent, prefix=".fleurs-pilot-") as temp_dir:
        destination = Path(temp_dir) / "dataset"
        audio_dir = destination / "audio"
        audio_dir.mkdir(parents=True, exist_ok=False)
        records = []
        for index in indices:
            item = dataset[index]
            source_audio = item["audio"]
            audio_input = io.BytesIO(source_audio["bytes"]) if source_audio["bytes"] is not None else source_audio["path"]
            signal, sample_rate = sf.read(audio_input, dtype="float64")
            if sample_rate != SAMPLE_RATE or signal.ndim != 1 or not np.any(signal):
                raise ValueError(f"Expected non-silent 16 kHz mono audio at row {index}")
            clean_id = f"fleurs_vi_validation_{index:06d}"
            for level in (None, *NOISE_LEVELS):
                noise_seed = rng.getrandbits(32) if level is not None else None
                condition = f"gaussian_{level}db" if level is not None else "clean"
                waveform = noisy_audio(signal, level, noise_seed) if level is not None else signal
                audio_id = clean_id if level is None else f"{clean_id}_{condition}"
                path = audio_dir / f"{audio_id}.wav"
                sf.write(path, waveform, SAMPLE_RATE, subtype="PCM_16")
                records.append({
                    "audio_id": audio_id,
                    "source_audio_id": clean_id,
                    "source_row_index": index,
                    "source_sentence_id": item["id"],
                    "relative_path": path.relative_to(destination).as_posix(),
                    "reference_transcript": item["raw_transcription"],
                    "condition": condition,
                    "split": SPLIT,
                    "snr_db": level,
                    "noise_seed": noise_seed,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                })

        views = {
            "manifest.csv": records,
            "manifest_clean.csv": [record for record in records if record["condition"] == "clean"],
            "manifest_paired.csv": [record for record in records if record["condition"] in {"clean", "gaussian_10db"}],
        }
        for filename, rows in views.items():
            with (destination / filename).open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(rows)

        manifest_sha256 = hashlib.sha256((destination / "manifest.csv").read_bytes()).hexdigest()
        if locked is not None and manifest_sha256 != locked["manifest_sha256"]:
            parser.error("Validation manifest SHA-256 differs from the fixed subset. Check the source and dependency versions")

        metadata = {
            "dataset_id": DATASET_ID,
            "dataset_config": DATASET_CONFIG,
            "dataset_url": "https://huggingface.co/datasets/google/fleurs",
            "dataset_license": "CC-BY-4.0",
            "dataset_revision": revision,
            "split": SPLIT,
            "seed": seed,
            "selected_indices": indices,
            "source_recordings": len(indices),
            "generated_noise": {"type": "white Gaussian", "snr_db": NOISE_LEVELS},
            "audio_variants": len(records),
            "numpy": np.__version__,
            "soundfile": sf.__version__,
            "manifest_sha256": manifest_sha256,
        }
        (destination / "subset_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if args.out_dir.exists():
            parser.error("The output directory was created during preparation")
        destination.rename(args.out_dir)
    print(f"Prepared {len(records)} WAV files from {len(indices)} public validation recordings")


if __name__ == "__main__":
    main()
