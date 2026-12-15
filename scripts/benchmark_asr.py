"""Benchmark the ASR service on a CSV manifest of local WAV files."""

import argparse
import csv
import hashlib
import json
import platform
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path

import jiwer
from tqdm import tqdm
import numpy as np

from voicerag.asr.normalize import normalize_for_scoring
from voicerag.asr.service import ASRService
from voicerag.asr.transcribe import read_wav
from voicerag.asr.whisper_backend import ASRConfig
from voicerag.common.errors import ErrorCode, VoiceRAGError


@dataclass
class Sample:
    audio_id: str
    path: Path
    reference: str
    condition: str
    split: str
    question_id: str | None
    expected_terms: tuple[str, ...] = ()
    source_audio_id: str | None = None


@dataclass
class ScoredSample:
    reference: str
    hypothesis: str
    status: str
    elapsed_ms: float | None
    term_hits: int
    term_total: int


def parse_expected_terms(value: str, line: int) -> tuple[str, ...]:
    message = f"Manifest line {line} requires expected_terms to be a JSON array of non-empty strings"
    try:
        terms = json.loads(value.strip() or "[]")
    except json.JSONDecodeError as error:
        raise ValueError(message) from error
    if not isinstance(terms, list) or any(not isinstance(term, str) for term in terms):
        raise ValueError(message)

    # Count each distinct normalized phrase once per audio sample.
    normalized_terms = tuple(dict.fromkeys(normalize_for_scoring(term) for term in terms))
    if "" in normalized_terms:
        raise ValueError(message)
    return normalized_terms


def read_manifest(path: Path, split: str | None) -> list[Sample]:
    samples = []
    seen_ids = set()
    with path.open(encoding="utf-8-sig", newline="") as manifest:
        for line, row in enumerate(csv.DictReader(manifest), start=2):
            sample_split = row.get("split") or ""
            if split and sample_split != split:
                continue
            audio_id = row.get("audio_id") or row.get("sample_id")
            relative_path = row.get("relative_path") or row.get("audio_path")
            reference = row.get("reference_transcript")
            if not audio_id or not relative_path or reference is None:
                raise ValueError(f"Manifest line {line} requires an ID, audio path, and reference_transcript")
            if audio_id in seen_ids:
                raise ValueError(f"Duplicate audio ID {audio_id!r} at manifest line {line}")
            seen_ids.add(audio_id)
            samples.append(Sample(
                audio_id,
                path.parent / relative_path,
                reference,
                row.get("condition") or "unspecified",
                sample_split,
                row.get("question_id") or None,
                parse_expected_terms(row.get("expected_terms") or "", line),
                row.get("source_audio_id") or None,
            ))
    if not samples:
        raise ValueError("No audio samples matched the manifest and split")
    return samples


def sample_metadata(sample: Sample) -> dict:
    return {
        "audio_id": sample.audio_id,
        "question_id": sample.question_id,
        "source_audio_id": sample.source_audio_id,
        "split": sample.split,
        "condition": sample.condition,
    }


def evaluate_sample(sample: Sample, service: ASRService, config: ASRConfig) -> dict:
    prediction = {
        **sample_metadata(sample),
        "model_id": config.model,
        "checkpoint_version": config.revision,
        "decoding_parameters": config.decoding_parameters(config.language),
        "transcript": "",
        "elapsed_ms": None,
        "status": "ok",
        "segments": [],
    }
    try:
        segment = read_wav(sample.path)
    except VoiceRAGError as error:
        prediction["status"] = error.code.value
        return prediction

    started = time.perf_counter()
    try:
        result = service.transcribe(segment)
        prediction["transcript"] = result.transcript
        prediction["segments"] = result.segments
    except VoiceRAGError as error:
        if error.code not in (ErrorCode.NO_SPEECH, ErrorCode.BAD_AUDIO):
            raise
        prediction["status"] = error.code.value
    prediction["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return prediction


def score(samples: list[Sample], predictions: list[dict]) -> tuple[list[dict], list[dict]]:
    by_condition = defaultdict(list)
    errors = []
    all_items = []
    for sample, prediction in zip(samples, predictions, strict=True):
        reference = normalize_for_scoring(sample.reference)
        hypothesis = normalize_for_scoring(prediction["transcript"])
        padded_hypothesis = f" {hypothesis} "
        item = ScoredSample(
            reference=reference,
            hypothesis=hypothesis,
            status=prediction["status"],
            elapsed_ms=prediction["elapsed_ms"],
            term_hits=sum(f" {term} " in padded_hypothesis for term in sample.expected_terms),
            term_total=len(sample.expected_terms),
        )
        all_items.append(item)
        by_condition[sample.condition].append(item)
        bad_audio = item.status == ErrorCode.BAD_AUDIO.value
        if bad_audio or reference != hypothesis:
            edits = None if bad_audio else jiwer.process_words(reference, hypothesis)
            errors.append({
                **sample_metadata(sample),
                "status": prediction["status"],
                "reference_transcript": sample.reference,
                "transcript": prediction["transcript"],
                "substitutions": edits.substitutions if edits is not None else None,
                "deletions": edits.deletions if edits is not None else None,
                "insertions": edits.insertions if edits is not None else None,
            })

    groups = [("all", "", all_items)]
    groups.extend(("condition", condition, items) for condition, items in sorted(by_condition.items()))
    report = []
    for scope, condition, items in groups:
        scorable = [item for item in items if item.status != ErrorCode.BAD_AUDIO.value]
        speech = [(item.reference, item.hypothesis) for item in scorable if item.reference]
        silence = [item.hypothesis for item in scorable if not item.reference]
        latency = [item.elapsed_ms for item in scorable if item.status == "ok"]
        p50, p95 = np.percentile(latency, [50, 95]).tolist() if latency else (None, None)
        term_hits = sum(item.term_hits for item in scorable)
        term_total = sum(item.term_total for item in scorable)
        wer, cer = None, None
        if speech:
            refs, hyps = zip(*speech)
            wer = jiwer.wer(list(refs), list(hyps))
            cer = jiwer.cer([ref.replace(" ", "") for ref in refs], [hyp.replace(" ", "") for hyp in hyps])
        report.append({
            "scope": scope,
            "condition": condition,
            "samples": len(items),
            "speech_references": len(speech),
            "silence_references": len(silence),
            "false_transcripts_on_silence": sum(bool(hyp) for hyp in silence),
            "ok": len(latency),
            "no_speech": sum(item.status == ErrorCode.NO_SPEECH.value for item in items),
            "bad_audio": len(items) - len(scorable),
            "wer": wer,
            "cer": cer,
            "p50_ms": p50,
            "p95_ms": p95,
            "term_hits": term_hits,
            "term_total": term_total,
            "term_recall": term_hits / term_total if term_total else None,
        })
    return report, errors


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark(config: ASRConfig, samples: list[Sample], provenance: dict, out_dir: Path) -> list[dict]:
    print(f"Benchmarking {config.model} on {len(samples)} audio samples", flush=True)
    service = ASRService(config)
    # Warm up separately, then measure the same sample list for each model.
    print("Loading model and warming up...", flush=True)
    warmup = None
    for sample in samples:
        if normalize_for_scoring(sample.reference):
            prediction = evaluate_sample(sample, service, config)
            if prediction["status"] == "ok":
                warmup = prediction
                break

    predictions = [
        evaluate_sample(sample, service, config)
        for sample in tqdm(
            samples,
            desc=f"ASR {config.model} ({config.device})",
            unit="audio",
        )
    ]
    report, errors = score(samples, predictions)
    manifest = {
        **provenance,
        "config": asdict(config),
        "samples": len(samples),
        "warmup_audio_id": warmup["audio_id"] if warmup else None,
        "warmup_elapsed_ms": warmup["elapsed_ms"] if warmup else None,
    }

    out_dir.mkdir()
    write_jsonl(out_dir / "asr_outputs.jsonl", predictions)
    write_jsonl(out_dir / "asr_errors.jsonl", errors)
    write_csv(out_dir / "asr_report.csv", report)
    reference_rows = [{**sample_metadata(sample), "reference_transcript": sample.reference} for sample in samples]
    write_csv(out_dir / "reference_transcripts.csv", reference_rows)
    prediction_rows = [
        {
            **prediction,
            "decoding_parameters": json.dumps(prediction["decoding_parameters"], ensure_ascii=False),
            "segments": json.dumps(prediction["segments"], ensure_ascii=False),
        }
        for prediction in predictions
    ]
    write_csv(out_dir / "asr_predictions.csv", prediction_rows)
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return report


def run_benchmark(
    manifest_path: Path,
    split: str | None,
    out_dir: Path,
    baseline: ASRConfig,
    candidate: ASRConfig | None = None,
) -> int:
    if out_dir.exists():
        raise ValueError("Choose a new output directory for this run")
    if candidate is not None and replace(baseline, model=candidate.model, revision=candidate.revision) != candidate:
        raise ValueError("Comparison configurations may differ only in model and revision")

    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    samples = read_manifest(manifest_path, split)
    provenance = {
        "input_manifest": str(manifest_path.resolve()),
        "input_manifest_sha256": manifest_hash,
        "split": split,
        "packages": {name: version(name) for name in ("faster-whisper", "ctranslate2", "numpy", "jiwer")},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=".asr-run-") as temp_dir:
        staged = Path(temp_dir) / "results"
        if candidate is None:
            benchmark(baseline, samples, provenance, staged)
        else:
            staged.mkdir()
            comparison = []
            for role, config in (("baseline", baseline), ("candidate", candidate)):
                report = benchmark(config, samples, provenance, staged / role)
                comparison.extend({"model": config.model, "revision": config.revision, **row} for row in report)
            write_csv(staged / "comparison.csv", comparison)

        if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != manifest_hash:
            raise ValueError("The input manifest changed during the benchmark")
        if out_dir.exists():
            raise ValueError("The output directory was created during the benchmark")
        staged.rename(out_dir)
    return len(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/asr.yaml")
    parser.add_argument("--compare-config", type=Path, help="Second model configuration for a paired comparison")
    parser.add_argument("--split")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    try:
        baseline = ASRConfig.from_yaml(args.config)
        candidate = ASRConfig.from_yaml(args.compare_config) if args.compare_config else None
        count = run_benchmark(args.manifest, args.split, args.out_dir, baseline, candidate)
    except (OSError, ValueError, TypeError, VoiceRAGError) as error:
        parser.exit(1, f"ASR benchmark failed: {error}\n")

    print(f"Benchmark saved for {count} audio samples in {args.out_dir}")


if __name__ == "__main__":
    main()
