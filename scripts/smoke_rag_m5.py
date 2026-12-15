"""M5 fixture: real E5/FAISS, authored QA/transcript edits, no actual audio or ASR."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from voicerag.rag.config import ROOT
from voicerag.rag.diagnostics import run_directory


def build_fixture(out):
    from hashlib import sha256
    import yaml
    from voicerag.rag.config import load_settings
    from voicerag.rag.embeddings import E5Encoder
    from voicerag.rag.eval_data import INPUTS
    from voicerag.rag.index import canonical_hash, file_hash, write_index
    from voicerag.rag.m1_fixture import load_fixture

    base_path = ROOT / "tests/fixtures/rag_m1/fixture.json"
    scenario_path = ROOT / "tests/fixtures/rag_m5/scenario.json"
    base = load_fixture(base_path)
    scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
    corpus_id = "pilot_tv3_m5_fixture_v1"
    corpus_hash = canonical_hash({"base": file_hash(base_path), "scenario": file_hash(scenario_path)})
    metadata = list(base["chunks"])
    for i, text in enumerate(scenario["distractors"], 1):
        metadata.append({"chunk_id": f"m5_distractor_{i:02}", "doc_id": f"m5_synthetic_note_{i:02}",
                         "page_start": 1, "page_end": 1, "text": text,
                         "source_hash": sha256(text.encode("utf-8")).hexdigest()})
    rows = [{**r, "row": i} for i, r in enumerate(sorted(metadata, key=lambda r: r["chunk_id"]))]
    settings = load_settings()
    encoder = E5Encoder(settings)
    index_dir = out / "index"
    manifest = write_index(index_dir, rows, encoder.encode_passages([r["text"] for r in rows]), identity=encoder.identity,
                           corpus_manifest={"corpus_id": corpus_id, "corpus_hash": corpus_hash,
                               "status": "synthetic_fixture_only", "scope": "pilot", "stats": {"chunks": len(rows)},
                               "files": {"fixture.json": file_hash(base_path), "scenario.json": file_hash(scenario_path)},
                               "processing": {"provenance": "authored JSON sources, no lecture or recorded speech"}},
                           build_config={"synthetic_M5_fixture": True, "threads": settings.threads})
    questions = [{"question_id": q["question_id"], "question_text": q["question_text"], "answer_reference": "Synthetic reference, unused by retrieval-only scoring" if q["answerable"] else "",
                  "gold_chunk_ids": q["gold_chunk_ids"], "answerable": q["answerable"],
                  "expected_action": "answer" if q["answerable"] else "abstain",
                  "category": "synthetic_answerable" if q["answerable"] else "synthetic_unanswerable",
                  "split": "validation", "source_version": corpus_id} for q in base["questions"]]
    by_id = {q["question_id"]: q for q in questions}
    audio, asr = [], []
    selection = {"model_id": scenario["asr_model_id"], "checkpoint_version": scenario["checkpoint_version"],
                 "decoding_parameters": {"source": "scripted_edits_not_speech_recognition"}}
    for item in scenario["audio"]:
        a = {"audio_id": item["audio_id"], "question_id": item["question_id"], "condition": item["condition"],
             "split": "validation", "source_audio_id": "",
             "recording_provenance": "synthetic_metadata_only_no_audio_recording"}
        audio.append(a)
        if not item.get("omit_asr"):
            asr.append({**a, **selection, "status": item.get("status", "ok"), "elapsed_ms": None,
                        "transcript": by_id[a["question_id"]]["question_text"] if item.get("use_clean_text") else item["transcript"]})
    data = out / "data"
    for relative in INPUTS.values(): (data / relative).parent.mkdir(parents=True, exist_ok=True)
    def jsonl(path, rows): path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    def csv_rows(path, rows, fields):
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    jsonl(data / INPUTS["questions"], questions)
    jsonl(data / INPUTS["asr"], asr)
    csv_rows(data / INPUTS["splits"], [{"question_id": q["question_id"], "split": q["split"]} for q in questions], ["question_id", "split"])
    csv_rows(data / INPUTS["audio"], audio, list(audio[0]))
    lock = {"schema_version": 1, "scope": "fixture", "status": "synthetic_fixture_only",
            "corpus_id": corpus_id, "corpus_hash": corpus_hash, "index_id": manifest["index_id"],
            "asr_selection": selection, "expected_split_counts": {"validation": len(questions)},
            "input_sha256": {name: file_hash(data / relative) for name, relative in INPUTS.items()}}
    config = yaml.safe_load((ROOT / "configs/rag.yaml").read_text(encoding="utf-8"))
    config.update(corpus_id=corpus_id, corpus_hash=corpus_hash, index_dir=str(index_dir), corpus_dir=str(data))
    (out / "rag.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    lock["rag_config_sha256"] = file_hash(out / "rag.yaml")
    lock["retrieval_policy"] = {"search_k": 10, "min_score": config["min_score"], "threshold_validation_id": config["threshold_validation_id"]}
    (data / "retrieval").mkdir()
    (data / "retrieval/evaluation_lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    (out / "fixture_setup.json").write_text(json.dumps({"scope": "synthetic_fixture_only", "model_load_ms": encoder.load_ms,
        "index_id": manifest["index_id"], "chunks": len(rows), "questions": len(questions), "audio_metadata_rows": len(audio),
        "scripted_asr_rows": len(asr), "asr_model_id": selection["model_id"], "real_audio_or_asr": False}, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--build-worker", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.build_worker:
        build_fixture(a.out.resolve())
        return 0
    out = a.out.resolve() if a.out else run_directory(ROOT / "artifacts/runs/tv3-m5", "fixture-smoke")
    if a.out: out.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "USE_TORCH": "1", "PYTHONIOENCODING": "utf-8"}
    commands = [("build", [sys.executable, str(Path(__file__).resolve()), "--build-worker", "--out", str(out)]),
                ("evaluation", [sys.executable, str(ROOT / "scripts/benchmark_retrieval.py"), "evaluate", "--scope", "fixture",
                 "--config", str(out / "rag.yaml"), "--data-dir", str(out / "data"), "--split", "validation",
                 "--asr-model", "synthetic_asr_fixture_v1", "--out", str(out / "evaluation")])]
    for name, command in commands:
        try:
            result = subprocess.run(command, cwd=ROOT, env=env, encoding="utf-8", capture_output=True, timeout=240)
            (out / (name + ".stdout.log")).write_text(result.stdout, encoding="utf-8")
            (out / (name + ".stderr.log")).write_text(result.stderr, encoding="utf-8")
            if result.returncode:
                print(json.dumps({"status": "failed", "stage": name, "exit": result.returncode, "out": str(out)}))
                return 1
        except subprocess.TimeoutExpired as exc:
            def decode(v): return v.decode("utf-8", "replace") if isinstance(v, bytes) else v or ""
            (out / (name + ".stdout.log")).write_text(decode(exc.stdout), encoding="utf-8")
            (out / (name + ".stderr.log")).write_text(decode(exc.stderr), encoding="utf-8")
            print(json.dumps({"status": "timeout", "stage": name, "out": str(out), "m5_complete": False}))
            return 124
    report = json.loads((out / "evaluation/report.json").read_text(encoding="utf-8"))
    print(json.dumps({"status": report["status"], "m5_complete": report["m5_complete"], "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
