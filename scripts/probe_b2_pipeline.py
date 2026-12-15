"""Private TV6 B2 boundary probe; scripted fixtures never certify real TV4 repair."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def worker(a):
    import asyncio
    from dataclasses import replace
    from functools import partial
    from hashlib import sha256
    import voicerag.rag
    voicerag.rag.__path__ = [str(a.root / "src/voicerag/rag")]
    from voicerag.agent.cancel import CancelToken
    from voicerag.agent.orchestrator import Pipeline, Turn
    from voicerag.agent.services import load_services
    from voicerag.common.schemas import PreparedQuery
    from voicerag.llm.backend import GenerationResult, LLMConfig
    from voicerag.llm.service import prepare_query, respond_prepared
    from voicerag.rag.config import load_settings
    from voicerag.rag.service import RAGService
    report = {"m6_complete": False, "real_b2_executed": False, "mode": a.mode,
              "tv6_snapshot_revision": "b1fdfef641b3109b96af7b196c82bd7104dad613", "traces": []}
    report["owner_sha256"] = {name: sha256((a.tv6_root / "src/voicerag" / name).read_bytes()).hexdigest()
        for name in ("llm/query_repair.py", "agent/services.py", "agent/orchestrator.py")}
    if a.mode == "real":
        try:
            selected = load_services("real", llm_config=a.tv6_root / "configs/llm.yaml")
            report["real_factory_has_repair"] = selected.repair_query is not None
            report["blockers"] = (["TV4 repair and TV6 real wiring not delivered"] if selected.repair_query is None
                                  else ["Handoff present; real locked validation/ASR and semantic audit still required; not executed by this readiness probe"])
        except ImportError as exc:
            report["blockers"] = ["Owner runtime dependency missing: " + type(exc).__name__, "Real B2 handoff/inference not verified"]
        report["status"] = "B2_BLOCKED"
        (a.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return 2
    runtime = RAGService(load_settings(a.root / "configs/rag.yaml"))
    report["readiness"] = runtime.readiness()
    calls, repair_inputs, prompts = [], [], []

    class Backend:
        config = LLMConfig()
        def count_prompt_tokens(self, messages, cancel_token=None): return len(messages) * 10
        def generate(self, messages, cancel_token=None):
            data = json.loads(messages[-1]["content"]); prompts.append(data)
            return GenerationResult(json.dumps({"action": "answer", "answer": "Đây là phản hồi scripted chỉ để kiểm tra adapter.",
                                      "citations": [data["EVIDENCE"][0]["id"]]}), 0, len(messages) * 10, 10, "stop")

    def repair(transcript, history, confidence):
        repair_inputs.append({"transcript": transcript, "history_n": len(history), "confidence": confidence})
        if transcript == "CNN?":
            return PreparedQuery("fixture tries to replace transcript", "", "clarify", "clarify")
        return PreparedQuery("fixture tries to replace transcript", "Dropout regularization giảm overfitting như thế nào?", "document", "answer")

    def retrieve(query, k):
        found = runtime.retrieve(query, k)
        calls.append({"query": query, "top_k": k, "chunk_ids": [p.chunk_id for p in found]})
        return found

    demo = load_services("mock")
    selected = replace(demo, retrieve=retrieve, prepare_query=prepare_query,
                       respond_prepared=partial(respond_prepared, backend=Backend()), repair_query=repair)

    async def check():
        pipeline = Pipeline(selected, 60, 5)
        try:
            original = "Đờ rốp ao có tác dụng gì?"
            turn = await pipeline.answer(Turn(transcript=original, confidence=0.4), [], CancelToken(), evaluation="B2")
            assert calls[-1]["query"] == turn.query and turn.query != original
            assert prompts[-1]["question"] == original and turn.transcript == original
            assert repair_inputs == [{"transcript": original, "history_n": 0, "confidence": 0.4}]
            assert turn.answer.citations and all(p.chunk_id in calls[-1]["chunk_ids"] for p in turn.answer.citations)
            report["traces"].append({"case": "changed_query_original_transcript", "status": "passed", "transcript": original,
                "repaired_query": turn.query, "retrieval": calls[-1], "llm_question": prompts[-1]["question"], "timings": turn.timings})
            before = len(calls), len(prompts)
            clarified = await pipeline.answer(Turn(transcript="CNN?"), [], CancelToken(), evaluation="B2")
            assert clarified.answer.action == "clarify" and (len(calls), len(prompts)) == before
            report["traces"].append({"case": "clarify_skips_retrieval", "status": "passed", "timings": clarified.timings})
        finally:
            pipeline.close(); pipeline.worker.shutdown(wait=True)
        missing = Pipeline(replace(selected, repair_query=None), 60, 5)
        try:
            before_missing = len(calls), len(prompts), len(repair_inputs)
            try: await missing.answer(Turn(transcript="raw transcript"), [], CancelToken(), evaluation="B2")
            except ValueError:
                assert (len(calls), len(prompts), len(repair_inputs)) == before_missing
                report["traces"].append({"case": "missing_repair_no_fallback", "status": "passed"})
            else: raise AssertionError("Missing B2 repair must not silently become B1/mock")
        finally:
            missing.close(); missing.worker.shutdown(wait=True)
    asyncio.run(check())
    report.update(status="scripted_boundary_passed", components={"RAG": "real E5/FAISS", "TV6": "actual Pipeline/Services",
                  "TV4": "actual responder/prompt/parser", "repair": "scripted fixture, not demo.prepare_query", "LLM": "scripted backend"})
    (a.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    p.add_argument("--root", type=Path, default=root)
    p.add_argument("--tv6-root", type=Path, default=root / "runtime/tv3-m1/integration-baseline/VoiceRAG-Agent-feature-tv6-integration")
    p.add_argument("--mode", choices=("fixture", "real"), required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        import faulthandler
        faulthandler.enable()
        return worker(a)
    from voicerag.rag.diagnostics import run_directory
    out = a.out.resolve() if a.out else run_directory(root / "artifacts/runs/tv3-m6", "pipeline-" + a.mode)
    if a.out: out.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "PYTHONPATH": str(a.tv6_root.resolve() / "src"), "USE_TORCH": "1", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--mode", a.mode,
               "--root", str(root), "--tv6-root", str(a.tv6_root.resolve()), "--out", str(out)]
    try:
        result = subprocess.run(command, cwd=root, env=env, text=True, encoding="utf-8", capture_output=True, timeout=180)
        (out / "stdout.log").write_text(result.stdout, encoding="utf-8")
        (out / "stderr.log").write_text(result.stderr, encoding="utf-8")
        code = result.returncode
    except subprocess.TimeoutExpired as exc:
        def decode(v): return v.decode("utf-8", "replace") if isinstance(v, bytes) else v or ""
        (out / "stdout.log").write_text(decode(exc.stdout), encoding="utf-8")
        (out / "stderr.log").write_text(decode(exc.stderr), encoding="utf-8")
        code = 124
    if code not in (0, 2) or not (out / "report.json").is_file():
        (out / "report.json").write_text(json.dumps({"status": "failed", "m6_complete": False, "worker_exit": code}), encoding="utf-8")
    print(json.dumps({"mode": a.mode, "exit": code, "report": str(out / "report.json")}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
