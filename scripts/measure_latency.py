"""Measure end-to-end stage latency without a browser and export E2E_latency.csv.

The script starts the app in-process, sends each WAV through the voice
WebSocket exactly as the browser does, acknowledges playback at once and sends
the text questions through the chat API. Playback time is therefore close to
zero; real listening time is measured only in the browser.

Example (pilot with TV2 Whisper, llama-server already running):

    python scripts/measure_latency.py --mode pilot --asr real \
        --llm-url http://127.0.0.1:18080 --wav runtime/mock_voice.wav --repeat 5 \
        --out artifacts/runs/latency-pilot-asr
"""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from voicerag.agent.services import ASR_BACKENDS, MODES
from voicerag.api.main import Settings, create_app
from voicerag.evaluation import read_rows

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_latency import export

DEFAULT_TEXT = ("Xin chào, hãy tự giới thiệu trong một câu.", "Theo tài liệu, overfitting là gì?")


def read_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2 or source.getframerate() != 16_000:
            raise ValueError(f"{path}: expected mono 16 kHz PCM16 WAV")
        return source.readframes(source.getnframes())


def voice_turn(socket, conversation_id: str, pcm: bytes, limit_s: float) -> dict:
    socket.send_json({"type": "start", "conversation_id": conversation_id, "sample_rate": 16_000})
    for offset in range(0, len(pcm), 32_000):
        socket.send_bytes(pcm[offset:offset + 32_000])
    socket.send_json({"type": "end_input"})
    deadline = time.monotonic() + limit_s
    while time.monotonic() < deadline:
        event = socket.receive_json()
        if event["type"] == "audio_chunk":
            socket.send_json({"type": "playback_ack", **{k: event[k] for k in
                                                          ("response_id", "segment_id", "sequence")}})
        if event["type"] == "audio_end":
            # Drain the final IDLE state so the next turn starts cleanly.
            socket.receive_json()
            return event
    raise TimeoutError("voice turn did not finish")


def wait_for_asr(client, limit_s: float):
    deadline = time.monotonic() + limit_s
    while time.monotonic() < deadline:
        asr = client.get("/api/health").json()["asr"]
        if asr["state"] in {"ready", "failed"}:
            return asr
        time.sleep(0.5)
    raise TimeoutError("ASR warm-up did not finish")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, default="mock")
    parser.add_argument("--asr", choices=ASR_BACKENDS, default="mock")
    parser.add_argument("--asr-config", type=Path, default=Path("configs/asr_small.yaml"))
    parser.add_argument("--llm-url")
    parser.add_argument("--llm-config", type=Path, default=Path("configs/llm.yaml"))
    parser.add_argument("--wav", type=Path, nargs="*", default=[])
    parser.add_argument("--text", nargs="*", default=list(DEFAULT_TEXT))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60, help="per-stage timeout in seconds")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists")
    try:
        audio = [(path, read_pcm(path)) for path in args.wav]
    except (OSError, ValueError, wave.Error) as exc:
        parser.error(str(exc))

    work = args.out.with_name(args.out.name + ".work")
    work.mkdir(parents=True, exist_ok=False)
    log = work / "turns.jsonl"
    asr = "real" if args.mode == "real" else args.asr
    settings = Settings(args.mode, work / "chat.sqlite3", log, args.timeout, llm_config=args.llm_config,
                        llm_url=args.llm_url, asr=asr, asr_config=args.asr_config)
    with TestClient(create_app(settings)) as client:
        status = wait_for_asr(client, 900)
        print("ASR:", json.dumps(status, ensure_ascii=False))
        with client.websocket_connect("/ws/voice/latency") as socket:
            for _ in range(args.repeat):
                for path, pcm in audio:
                    cid = client.post("/api/conversations").json()["id"]
                    end = voice_turn(socket, cid, pcm, args.timeout * 6 + 60)
                    print(f"voice {path.name}: {end['status']} {end['stage_timings_ms']}")
                for question in args.text:
                    cid = client.post("/api/conversations").json()["id"]
                    res = client.post("/api/chat", json={"conversation_id": cid, "text": question})
                    print(f"text {question!r}: HTTP {res.status_code}")
    rows = [r for r in read_rows(log) if r["mode"] == args.mode]
    if not rows:
        parser.error("no turns were logged")
    export(rows, args.out, args.mode)
    (args.out / "run.json").write_text(json.dumps({
        "mode": args.mode, "asr": asr, "asr_config": str(args.asr_config), "asr_status": status,
        "wav": [str(p) for p in args.wav], "text": args.text, "repeat": args.repeat,
        "note": "playback acknowledged immediately; playback_ms is not listening time",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(rows)} turns | {args.out}")


if __name__ == "__main__":
    main()
