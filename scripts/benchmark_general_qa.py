"""Paired Step 2 prompt pilot and manual score aggregation; no ASR/RAG/test split."""
import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import shutil
import statistics
from time import perf_counter

from voicerag.common.errors import VoiceRAGError
from voicerag.llm.backend import LLMConfig, LocalLLMBackend
from voicerag.llm.general import answer_general
from voicerag.llm.prompts import PROMPTS

ROOT = Path(__file__).resolve().parents[1]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def latency_summary(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    lat = sorted(r["elapsed_ms"] for r in ok)
    rates = [1000*r["completion_tokens"]/r["elapsed_ms"] for r in ok
             if isinstance(r["completion_tokens"], int) and r["elapsed_ms"] > 0]
    return {"attempts": len(rows), "success": len(ok), "errors": len(rows)-len(ok),
            "length_stops": sum(r["finish_reason"] == "length" for r in ok),
            "p50_ms_success_only": statistics.median(lat) if lat else None,
            "p95_ms_success_only": lat[math.ceil(.95*len(lat))-1] if lat else None,
            "mean_effective_tokens_s": statistics.mean(rates) if rates else None,
            "mean_prompt_tokens": statistics.mean(p) if (p := [r["prompt_tokens"] for r in ok if isinstance(r["prompt_tokens"], int)]) else None}


def run(backend, cases, out, repeats, device, order_seed=2025):
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "cases.json", cases)
    dump(out / "effective_config.json", asdict(backend.config))
    for name, prompt in PROMPTS.items():
        (out / f"{name}.txt").write_text(prompt, encoding="utf-8")
    dump(out / "run_manifest.json", {"device_label": device, "repeats": repeats,
         "order_seed": order_seed, "profiles": list(PROMPTS), "warmups": 2,
         "note": "Development pilot; operator device label, fixed generation config; no accuracy claim until review."})
    for name in PROMPTS:
        answer_general("Xin chào", backend, name)
    rng = random.Random(order_seed)
    rows = []
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for repeat in range(1, repeats+1):
            for case in cases:
                profiles = list(PROMPTS)
                rng.shuffle(profiles)
                for profile in profiles:
                    row = dict(question_id=case["id"], group=case["group"], repeat=repeat,
                               profile=profile, question=case["question"], status="error",
                               answer="", prompt_tokens=None, completion_tokens=None,
                               finish_reason=None, error=None)
                    t = perf_counter()
                    try:
                        r = answer_general(case["question"], backend, profile)
                        row.update(status="ok", answer=r.text, elapsed_ms=r.elapsed_ms,
                                   prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                                   finish_reason=r.finish_reason)
                    except (VoiceRAGError, ValueError) as exc:
                        row.update(elapsed_ms=(perf_counter()-t)*1000, error=str(exc))
                    rows.append(row)
                    f.write(json.dumps(row, ensure_ascii=False)+"\n"); f.flush()
                    print(case["id"], repeat, profile, row["status"], round(row["elapsed_ms"], 2), flush=True)
    # Randomized review order, separate key. Reviewer should not inspect predictions or key.
    shuffled = rows.copy(); rng.shuffle(shuffled)
    criteria = {c["id"]: c["criteria"] for c in cases}
    key = {}
    fields = ["review_id", "question_id", "question", "criteria", "answer", "status", "finish_reason", "accuracy_0_2", "voice_0_1", "notes"]
    with (out / "review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for i, r in enumerate(shuffled, 1):
            rid = f"R{i:04d}"
            key[rid] = {k: r[k] for k in ("question_id", "group", "repeat", "profile", "status")}
            failed = r["status"] != "ok"
            writer.writerow(dict(review_id=rid, question_id=r["question_id"], question=r["question"],
                                 criteria=criteria[r["question_id"]], answer=r["answer"], status=r["status"],
                                 finish_reason=r["finish_reason"], accuracy_0_2=0 if failed else "",
                                 voice_0_1=0 if failed else "", notes="technical error" if failed else ""))
    dump(out / "review_key.json", key)
    summary = {name: latency_summary([r for r in rows if r["profile"] == name]) for name in PROMPTS}
    dump(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return int(any(r["status"] != "ok" for r in rows))


def score(out):
    key = json.loads((out / "review_key.json").read_text(encoding="utf-8"))
    with (out / "review.csv").open(encoding="utf-8-sig", newline="") as f:
        review = list(csv.DictReader(f))
    if len(review) != len(key) or {r["review_id"] for r in review} != set(key):
        raise ValueError("Missing, duplicate or unexpected review IDs")
    values = []
    for r in review:
        k = key[r["review_id"]]
        if r["question_id"] != k["question_id"]:
            raise ValueError(f"Question ID changed: {r['review_id']}")
        if r["accuracy_0_2"] not in {"0", "1", "2"} or r["voice_0_1"] not in {"0", "1"}:
            raise ValueError(f"Incomplete/invalid score: {r['review_id']}")
        a, v = int(r["accuracy_0_2"]), int(r["voice_0_1"])
        if k["status"] != "ok" and (a or v):
            raise ValueError("Technical failures must score zero")
        values.append(dict(k, accuracy=a, voice=v))
    result = {}
    for group in ("all", "core", "challenge"):
        result[group] = {}
        for profile in PROMPTS:
            rs = [r for r in values if r["profile"] == profile and (group == "all" or r["group"] == group)]
            if rs:
                n = len(rs)
                result[group][profile] = {"n_attempts": n, "n_questions": len({r["question_id"] for r in rs}),
                      "full_correct_rate": sum(r["accuracy"] == 2 for r in rs)/n,
                      "normalized_accuracy": sum(r["accuracy"] for r in rs)/(2*n),
                      "voice_pass_rate": sum(r["voice"] for r in rs)/n}
    dump(out / "quality_summary.json", result)
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "gpu"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--config", type=Path, default=ROOT / "configs/llm.yaml")
    p.add_argument("--score", action="store_true", help="Aggregate completed manual review.csv; no inference")
    args = p.parse_args()
    if args.score:
        score(args.out); return 0
    if args.device is None or args.repeats < 1:
        p.error("Inference requires --device and positive --repeats")
    cases = json.loads((ROOT / "evaluation/qa/general_pilot_v1.json").read_text(encoding="utf-8"))
    rc = run(LocalLLMBackend(LLMConfig.from_yaml(args.config)), cases, args.out, args.repeats, args.device)
    shutil.copyfile(args.config, args.out / "config.yaml")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
