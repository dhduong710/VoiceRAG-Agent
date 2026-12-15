"""Strict M5 joins and reviewed-lock checks. No queries or labels enter a model here."""
from collections import Counter
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

from voicerag.rag.index import file_hash

INPUTS = {"questions": "qa/questions.jsonl", "splits": "splits/split_map.csv",
          "audio": "speech/audio_manifest.csv", "asr": "asr/asr_outputs.jsonl"}
SPLITS = {"train", "val", "validation", "test"}
ASR_STATUSES = {"ok", "NO_SPEECH", "BAD_AUDIO", "MODEL_UNAVAILABLE", "TIMEOUT", "ERROR"}


class DatasetBlocked(ValueError):
    def __init__(self, reasons):
        self.reasons = reasons
        super().__init__("; ".join(reasons))


def read_rows(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix == ".csv":
            return list(csv.DictReader(stream))
        rows = []
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            def invalid(value): raise ValueError("Nonfinite JSON constant: " + value)
            row = json.loads(line, parse_constant=invalid)
            if not isinstance(row, dict):
                raise ValueError(f"Expected object in {path.name}, line {number}")
            rows.append(row)
        return rows


def text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Nonempty string required: {key}")
    # IDs are exact; whitespace must not silently change joins/model selection.
    if key.endswith("_id") and value != value.strip():
        raise ValueError(f"Whitespace around identifier: {key}")
    return value


def keyed(rows, key):
    found = {}
    for row in rows:
        identifier = text(row, key)
        if identifier in found:
            raise ValueError(f"Duplicate {key}: {identifier}")
        found[identifier] = row
    return found


def finite_optional(row, key):
    value = row.get(key)
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value)
                              or key == "elapsed_ms" and value < 0):
        raise ValueError(f"Invalid numeric ASR field: {key}")


@dataclass
class EvalDataset:
    questions: list[dict]
    pairs: list[dict]
    lock: dict
    coverage: dict
    input_sha256: dict
    split: str
    scope: str


def load_dataset(data_dir, *, index_manifest, index_rows, split, model_id, scope,
                 retrieval_policy, rag_config_sha256, lock_path=None):
    if split not in {"val", "validation", "test"} or scope not in {"official", "fixture"}:
        raise ValueError("Select exact val/validation/test label and official/fixture scope")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("An exact ASR model_id is required")
    root = Path(data_dir)
    paths = {name: root / relative for name, relative in INPUTS.items()}
    lock_path = Path(lock_path) if lock_path else root / "retrieval/evaluation_lock.json"
    missing = ["missing:" + relative for name, relative in INPUTS.items() if not paths[name].is_file()]
    if not lock_path.is_file(): missing.append("missing:retrieval/evaluation_lock.json")
    if missing: raise DatasetBlocked(missing)
    lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
    hashes = {name: file_hash(path) for name, path in paths.items()}
    if (type(lock.get("schema_version")) is not int or lock.get("schema_version") != 1 or lock.get("scope") != scope
            or lock.get("input_sha256") != hashes
            or lock.get("corpus_id") != index_manifest["corpus_id"]
            or lock.get("corpus_hash") != index_manifest["corpus_hash"]
            or lock.get("index_id") != index_manifest["index_id"]
            or lock.get("rag_config_sha256") != rag_config_sha256
            or retrieval_policy.get("search_k") != 10
            or json.dumps(lock.get("retrieval_policy"), sort_keys=True, allow_nan=False)
            != json.dumps(retrieval_policy, sort_keys=True, allow_nan=False)):
        raise ValueError("Evaluation lock differs from exact inputs/corpus/index/scope")
    if scope == "official":
        review = lock.get("review", {})
        if (lock.get("status") != "locked" or review.get("corpus") != "frozen"
                or review.get("gold") != "approved" or review.get("splits") != "locked"
                or not isinstance(review.get("record"), str) or not review["record"].strip()
                or index_manifest.get("corpus_scope") != "official"):
            raise DatasetBlocked(["reviewed frozen corpus/gold/split lock required; candidate scope is not approval"])
    elif lock.get("status") != "synthetic_fixture_only":
        raise ValueError("Fixture runs need an explicitly synthetic lock")
    selection = lock.get("asr_selection", {})
    if (selection.get("model_id") != model_id or not isinstance(selection.get("checkpoint_version"), str)
            or not selection["checkpoint_version"].strip() or not isinstance(selection.get("decoding_parameters"), dict)
            or not selection["decoding_parameters"]):
        raise ValueError("Lock exact ASR model, checkpoint_version and decoding_parameters")

    questions = keyed(read_rows(paths["questions"]), "question_id")
    split_map = keyed(read_rows(paths["splits"]), "question_id")
    recordings = keyed(read_rows(paths["audio"]), "audio_id")
    if not questions or set(questions) != set(split_map):
        raise ValueError("QA and split-map question sets must be identical and nonempty")
    chunk_ids = {r["chunk_id"] for r in index_rows}
    groups = {}
    for qid, q in questions.items():
        text(q, "question_text"); text(q, "category")
        if q.get("split") not in SPLITS or q["split"] != split_map[qid].get("split"):
            raise ValueError("QA/split mismatch: " + qid)
        gold = q.get("gold_chunk_ids")
        if (q.get("source_version") != lock["corpus_id"] or type(q.get("answerable")) is not bool
                or not isinstance(gold, list) or any(not isinstance(g, str) or g not in chunk_ids for g in gold)
                or len(set(gold)) != len(gold) or bool(gold) != q["answerable"]):
            raise ValueError("Unknown/duplicate gold or inconsistent answerable/source_version: " + qid)
        if q["answerable"]: text(q, "answer_reference")
        action = q.get("expected_action", "answer" if q["answerable"] else "abstain")
        if action not in ({"answer"} if q["answerable"] else {"abstain", "clarify"}):
            raise ValueError("Invalid expected_action: " + qid)
        q["expected_action"] = action
        for key in ("group_id", "topic_family", "split_group"):
            if q.get(key):
                identity = key, text(q, key)
                if identity in groups and groups[identity] != q["split"]:
                    raise ValueError("Declared question group crosses split")
                groups[identity] = q["split"]
    for aid, audio in recordings.items():
        qid = text(audio, "question_id"); text(audio, "condition")
        if qid not in questions or audio.get("split") and audio["split"] != questions[qid]["split"]:
            raise ValueError("Audio question/split mismatch: " + aid)
        source = audio.get("source_audio_id")
        if source and (source not in recordings or recordings[source].get("question_id") != qid):
            raise ValueError("Audio augmentation source belongs to another/missing question: " + aid)
        seen, cursor = set(), aid
        while recordings[cursor].get("source_audio_id"):
            parent = recordings[cursor]["source_audio_id"]
            if parent == cursor: break  # Explicit self-root used by TV2 FLEURS exports.
            if parent not in recordings: raise ValueError("Missing audio augmentation parent")
            if parent in seen: raise ValueError("Cyclic audio augmentation lineage")
            seen.add(cursor); cursor = parent

    all_outputs = read_rows(paths["asr"])
    for row in all_outputs: text(row, "model_id")
    outputs = keyed([r for r in all_outputs if r["model_id"] == model_id], "audio_id")
    if not outputs:
        raise ValueError("Requested exact ASR model_id has no records in the ASR file")
    if set(outputs) - set(recordings):
        raise ValueError("Selected ASR outputs refer to audio outside manifest")
    for aid, output in outputs.items():
        audio = recordings[aid]
        if (output.get("checkpoint_version") != selection["checkpoint_version"]
                or json.dumps(output.get("decoding_parameters"), sort_keys=True, allow_nan=False)
                != json.dumps(selection["decoding_parameters"], sort_keys=True, allow_nan=False)):
            raise ValueError("Mixed ASR revision/decoder configuration: " + aid)
        for key in ("question_id", "condition", "source_audio_id", "split"):
            expected = audio.get(key) or (questions[audio["question_id"]]["split"] if key == "split" else "")
            if output.get(key) not in (None, "") and output[key] != expected:
                raise ValueError("ASR/audio join metadata mismatch: " + aid + ":" + key)
        if output.get("status") not in ASR_STATUSES or not isinstance(output.get("transcript"), str):
            raise ValueError("Explicit ASR status and transcript required: " + aid)
        for key in ("confidence_proxy", "elapsed_ms"): finite_optional(output, key)

    selected = [questions[q] for q in sorted(questions) if questions[q]["split"] == split]
    if not selected: raise ValueError("Exact requested split has no questions: " + split)
    pairs, missing_audio, missing_asr = [], [], []
    for q in selected:
        audio_rows = sorted((r for r in recordings.values() if r["question_id"] == q["question_id"]), key=lambda r: r["audio_id"])
        if not audio_rows:
            missing_audio.append(q["question_id"])
            pairs.append({"question": q, "audio": None, "asr": None})
        for audio in audio_rows:
            result = outputs.get(audio["audio_id"])
            if result is None: missing_asr.append(audio["audio_id"])
            pairs.append({"question": q, "audio": audio, "asr": result})
    coverage = {"selected_questions": len(selected), "selected_audio": sum(p["audio"] is not None for p in pairs),
                "questions_without_audio": missing_audio, "audio_without_selected_asr": missing_asr,
                "asr_status_counts": dict(Counter(p["asr"]["status"] for p in pairs if p["asr"])),
                "split_counts": dict(Counter(q["split"] for q in questions.values())),
                "conditions": dict(Counter(p["audio"]["condition"] for p in pairs if p["audio"])),
                "ignored_other_model_rows": len(all_outputs) - len(outputs),
                "b0_expected": len(selected), "b1_expected": len(pairs)}
    expected_counts = lock.get("expected_split_counts")
    if expected_counts is not None and (not isinstance(expected_counts, dict)
            or any(k not in SPLITS or type(v) is not int or v < 0 for k, v in expected_counts.items())):
        raise ValueError("Expected split counts must be nonnegative integers")
    if ((scope == "official" and not isinstance(expected_counts, dict))
            or expected_counts is not None and expected_counts != coverage["split_counts"]):
        raise ValueError("Question split counts differ from the reviewed lock")
    return EvalDataset(selected, pairs, lock, coverage, hashes, split, scope)


def evaluation_identity(dataset):
    return {"input_sha256": dataset.input_sha256, "index_id": dataset.lock["index_id"],
            "asr_selection": dataset.lock["asr_selection"], "scope": dataset.scope,
            "retrieval_policy": dataset.lock["retrieval_policy"],
            "rag_config_sha256": dataset.lock["rag_config_sha256"]}


def require_validation_report(path, dataset):
    if dataset.split != "test": return
    if path is None: raise DatasetBlocked(["Run exact locked validation split before test; provide --validation-report"])
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    identity = evaluation_identity(dataset)
    if (report.get("dataset_identity") != identity or report.get("split") not in {"val", "validation"}
            or report.get("coverage_complete") is not True or report.get("status") not in {"completed", "completed_with_errors", "fixture_completed"}):
        raise ValueError("Validation report does not match this exact locked evaluation")
