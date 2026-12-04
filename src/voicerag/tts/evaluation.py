"""Repeatable CSV benchmark and an unscored sheet for human listening review.

This module accepts any service with ``synthesize(...).to_dict()``.  It does not
load a voice, estimate human scores, or download anything.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CASE_FIELDS = ("case_id", "category", "text", "expected_reading", "split")
RESULT_FIELDS = (
    "request_id",
    "audio_id",
    "audio_path",
    "voice_id",
    "engine_version",
    "voice_version",
    "sample_rate_hz",
    "audio_duration_ms",
    "processing_ms",
    "normalization_ms",
    "synthesis_ms",
    "rtf",
    "normalized_text",
    "segments_count",
    "length_scale",
    "normalization_enabled",
)
EVAL_FIELDS = (
    *CASE_FIELDS,
    "repeat_index",
    "repeats",
    "status",
    "error_code",
    "error_message",
    "attempt_elapsed_ms",
    "model_loaded_before",
    "text_chars",
    *RESULT_FIELDS,
)
LISTENING_FIELDS = (
    "case_id",
    "category",
    "split",
    "repeat_index",
    "audio_id",
    "audio_path",
    "text",
    "expected_reading",
    "normalized_text",
    "voice_id",
    "length_scale",
    "reviewer_code",
    "listened_at",
    "intelligibility_score",
    "naturalness_score",
    "pronunciation_errors",
    "comments",
)


def _read_cases(path: Path) -> tuple[list[dict[str, str]], int]:
    cases: list[dict[str, str]] = []
    skipped = 0
    seen: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(CASE_FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError("Missing case CSV columns: " + ", ".join(sorted(missing)))
        for line_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Unexpected extra CSV columns on row {line_number}")
            case = {key: (row.get(key) or "").strip() for key in CASE_FIELDS}
            if not case["text"]:
                skipped += 1
                continue
            if not case["case_id"] or not case["category"]:
                raise ValueError(f"Row {line_number} needs case_id and category")
            if case["case_id"] in seen:
                raise ValueError(f"Duplicate case_id: {case['case_id']}")
            if case["split"] not in {"dev", "test"}:
                raise ValueError(f"Invalid split on row {line_number}: use dev or test")
            seen.add(case["case_id"])
            cases.append(case)
    return cases, skipped


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _numbers(rows: list[dict[str, Any]], field: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(field)
        if value is None or value == "" or isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number >= 0:
            values.append(number)
    return values


def _percentile(values: list[float], fraction: float) -> float | None:
    """Linear interpolation; the single observed value is its own percentile."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower), 6)


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [row for row in rows if row["status"] == "ok"]
    processing = _numbers(successful, "processing_ms")
    synthesis = _numbers(successful, "synthesis_ms")
    rtfs = _numbers(successful, "rtf")
    return {
        "n": len(rows),
        "success": len(successful),
        "fail": len(rows) - len(successful),
        "success_rate": round(len(successful) / len(rows), 6) if rows else None,
        "p50_processing_ms": _percentile(processing, 0.5),
        "p95_processing_ms": _percentile(processing, 0.95),
        "p50_synthesis_ms": _percentile(synthesis, 0.5),
        "p95_synthesis_ms": _percentile(synthesis, 0.95),
        "rtf_mean": round(statistics.mean(rtfs), 6) if rtfs else None,
        "rtf_p50": _percentile(rtfs, 0.5),
        "rtf_p95": _percentile(rtfs, 0.95),
        "metric_sample_counts": {
            "processing_ms": len(processing),
            "synthesis_ms": len(synthesis),
            "rtf": len(rtfs),
        },
    }


def benchmark(
    service: Any,
    cases_path: Path,
    output_dir: Path,
    *,
    repeats: int = 1,
    length_scale: float = 1.0,
    normalize: bool = True,
    split: str | None = None,
) -> dict[str, Any]:
    """Synthesize nonempty cases; persist every attempt including failures.

    Use split="dev" while tuning, and split="test" after freezing the
    configuration.  split=None evaluates all nonempty cases.
    Existing files with these output names are replaced; use a fresh directory
    for each configuration.  Repeats rerun synthesis and are not independent
    questions.  Timing percentiles and RTF describe successful attempts only.
    """
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if (
        isinstance(length_scale, bool)
        or not isinstance(length_scale, (int, float))
        or not 0.5 <= length_scale <= 2.0
        or not math.isfinite(length_scale)
    ):
        raise ValueError("length_scale must be a finite number from 0.5 to 2.0")
    if not isinstance(normalize, bool):
        raise ValueError("normalize must be bool")
    if split not in {None, "dev", "test"}:
        raise ValueError("split must be dev, test, or None")
    cases_path = Path(cases_path)
    output_dir = Path(output_dir)
    cases, skipped = _read_cases(cases_path)
    n_cases_in_file = len(cases)
    if split is not None:
        cases = [case for case in cases if case["split"] == split]
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    listening_rows: list[dict[str, Any]] = []

    def health_snapshot() -> dict:
        health_method = getattr(service, "health", None)
        return health_method() if callable(health_method) else {}

    initial_health = health_snapshot()
    for case in cases:
        for repeat_index in range(1, repeats + 1):
            row: dict[str, Any] = {
                **case,
                "repeat_index": repeat_index,
                "repeats": repeats,
                "length_scale": length_scale,
                "normalization_enabled": normalize,
                "request_id": f"benchmark-{case['case_id']}-r{repeat_index}",
                "model_loaded_before": health_snapshot().get("model_loaded"),
                "text_chars": len(case["text"]),
            }
            started = time.perf_counter()
            try:
                result = service.synthesize(
                    case["text"],
                    request_id=row["request_id"],
                    length_scale=length_scale,
                    normalize=normalize,
                ).to_dict()
                if not isinstance(result, dict):
                    raise TypeError("SynthesisResult.to_dict() must return a dict")
                row.update({key: result[key] for key in RESULT_FIELDS if key in result})
                row["status"] = result.get("status", "error")
                if row["status"] != "ok":
                    row["status"] = "error"
                    row["error_code"] = result.get("error_code", "synthesis_failed")
                    row["error_message"] = result.get(
                        "error_message", "Service did not return status=ok"
                    )
            except Exception as error:
                row["status"] = "error"
                row["error_code"] = str(getattr(error, "code", "unexpected_error"))
                row["error_message"] = str(getattr(error, "message", str(error)))
            row["attempt_elapsed_ms"] = round((time.perf_counter() - started) * 1000, 6)
            rows.append(row)
            if row["status"] == "ok":
                listening_rows.append({key: row.get(key, "") for key in LISTENING_FIELDS})

    _write_csv(output_dir / "tts_eval.csv", EVAL_FIELDS, rows)
    _write_csv(output_dir / "listening_sheet.csv", LISTENING_FIELDS, listening_rows)
    summary = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "cases_path": str(cases_path.resolve()),
        "cases_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "service_before": initial_health,
        "service_after": health_snapshot(),
        "n_cases_in_file": n_cases_in_file,
        "n_cases": len(cases),
        "skipped_empty_text_rows": skipped,
        "skipped_other_split_rows": n_cases_in_file - len(cases),
        "evaluated_split": split or "all",
        "configuration": {
            "repeats": repeats,
            "length_scale": length_scale,
            "normalize": normalize,
            "split": split,
        },
        "latency_scope": "successful_attempts_only; no warm-up excluded",
        "percentile_method": "linear interpolation at (n - 1) * percentile",
        "repeat_note": "Repeated attempts are not independent questions or listeners.",
        **_metrics(rows),
        "warm_model_metrics": _metrics(
            [row for row in rows if row.get("model_loaded_before") is True]
        ),
        "per_category": {
            category: _metrics([row for row in rows if row["category"] == category])
            for category in sorted({row["category"] for row in rows})
        },
        "per_split": {
            split: _metrics([row for row in rows if row["split"] == split])
            for split in sorted({row["split"] for row in rows})
        },
        "voices": sorted({str(row["voice_id"]) for row in rows if row.get("voice_id")}),
        "human_scores": "not_collected; listening_sheet.csv contains blank score fields",
        "outputs": {
            "evaluation_csv": str((output_dir / "tts_eval.csv").resolve()),
            "listening_csv": str((output_dir / "listening_sheet.csv").resolve()),
        },
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return summary
