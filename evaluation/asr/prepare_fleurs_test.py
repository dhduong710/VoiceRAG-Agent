"""Export a fixed Vietnamese FLEURS test subset and verify its manifest."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf
from datasets import Audio, Dataset, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset-config", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--arrow", type=Path, help="Optional cached vi_vn fleurs-test.arrow")
    args = parser.parse_args()

    config = json.loads(args.subset_config.read_text(encoding="utf-8"))
    source = config["dataset_id"], config["config"], config["split"]
    if source != ("google/fleurs", "vi_vn", "test") or not config["revision"]:
        parser.error("The subset configuration must pin a Vietnamese FLEURS test revision")
    indices = config["selected_indices"]
    if (
        not indices
        or len(indices) != config["sample_count"]
        or any(type(index) is not int or index < 0 for index in indices)
        or indices != sorted(set(indices))
    ):
        parser.error("The subset configuration must provide the fixed, sorted test rows without duplicates")
    if args.out_dir.exists():
        parser.error("Use a new output directory")
    if args.arrow is not None and args.arrow.name != "fleurs-test.arrow":
        parser.error("Select the FLEURS test Arrow file")

    if args.arrow is None:
        dataset = load_dataset(source[0], source[1], split=source[2], revision=config["revision"])
    else:
        dataset = Dataset.from_file(str(args.arrow))
    if indices[-1] >= len(dataset):
        parser.error("A fixed test row falls outside the dataset. Check the revision and split")
    dataset = dataset.cast_column("audio", Audio(decode=False))

    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir.parent, prefix=".fleurs-test-") as temp_dir:
        destination = Path(temp_dir) / "dataset"
        audio_dir = destination / "audio"
        audio_dir.mkdir(parents=True)
        records = []
        for index in indices:
            sample = dataset[index]
            audio = sample["audio"]
            audio_input = io.BytesIO(audio["bytes"]) if audio["bytes"] is not None else audio["path"]
            waveform, sample_rate = sf.read(audio_input, dtype="float32", always_2d=True)
            if sample_rate != 16000 or waveform.shape[1] != 1:
                parser.error(f"Expected 16 kHz mono audio at test row {index}")

            sample_id = f"fleurs_vi_test_row_{index:06d}"
            audio_path = audio_dir / f"{sample_id}.wav"
            sf.write(audio_path, waveform, sample_rate, subtype="PCM_16")
            records.append({
                "sample_id": sample_id,
                "source_id": sample["id"],
                "source_row_index": index,
                "source_audio_path": sample["path"],
                "audio_path": audio_path.relative_to(destination).as_posix(),
                "reference_transcript": sample["transcription"],
                "raw_transcription": sample["raw_transcription"],
                "sample_rate": sample_rate,
                "duration_s": round(len(waveform) / sample_rate, 4),
                "split": "test",
                "sha256": hashlib.sha256(audio_path.read_bytes()).hexdigest(),
            })

        manifest_path = destination / "manifest.csv"
        with manifest_path.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        actual_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if actual_hash != config["manifest_sha256"]:
            parser.error("Test manifest SHA-256 differs from the fixed subset. Check the source and dependency versions")

        (destination / "subset_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        if args.out_dir.exists():
            parser.error("The output directory was created during preparation")
        destination.rename(args.out_dir)
    print(f"Prepared {len(records)} WAV files from the fixed test split in {args.out_dir}")


if __name__ == "__main__":
    main()
