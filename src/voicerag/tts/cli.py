"""Command-line entry points for standalone development and team handoff."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .errors import TTSError


def _json(data: dict, *, error: bool = False) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2), file=sys.stderr if error else sys.stdout)


def _engine_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model-dir", type=Path, default=None, help="Mặc định models/tts hoặc TTS_MODEL_DIR"
    )


def _speech_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--length-scale", type=float, default=1.0, help="0.5–2.0; lớn hơn = chậm hơn"
    )
    parser.add_argument("--no-normalize", action="store_true", help="Giữ text gốc để làm baseline")


def build_parser() -> argparse.ArgumentParser:
    """Tạo bộ đọc tham số dòng lệnh cho các lệnh download-voice/normalize/synthesize/benchmark/serve/cleanup."""
    parser = argparse.ArgumentParser(description="VoiceRAG-Agent — module TTS tiếng Việt local")
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download-voice", help="Tải voice cố định và xác minh SHA-256")
    download.add_argument("--model-dir", type=Path, default=Path("models/tts"))
    normal = sub.add_parser("normalize", help="Xem text sẽ được đọc; không cần model")
    normal.add_argument("--text", required=True)
    synthesis = sub.add_parser("synthesize", help="Text → WAV; kết quả JSON")
    _engine_args(synthesis)
    _speech_args(synthesis)
    source = synthesis.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file", type=Path, help="File UTF-8")
    synthesis.add_argument("--output-dir", type=Path, default=None)
    synthesis.add_argument("--request-id", default=None)
    evaluation = sub.add_parser(
        "benchmark", help="Chạy tập câu cố định; CSV + JSON + listening sheet"
    )
    _engine_args(evaluation)
    _speech_args(evaluation)
    evaluation.add_argument("--cases", type=Path, default=Path("data/tts/reference_scripts.csv"))
    evaluation.add_argument("--output-dir", type=Path, default=Path("artifacts/runs/tts-dev"))
    evaluation.add_argument("--audio-dir", type=Path, default=None)
    evaluation.add_argument("--repeats", type=int, default=1)
    evaluation.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    serve = sub.add_parser("serve", help="API và trang demo local (cần extra api)")
    _engine_args(serve)
    serve.add_argument("--output-dir", type=Path, default=None)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    cleanup = sub.add_parser("cleanup", help="Dọn WAV UUID cũ; không xóa đệ quy")
    cleanup.add_argument("--output-dir", type=Path, default=None)
    cleanup.add_argument("--older-than-hours", type=float, default=24)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Chạy một lệnh CLI; in kết quả JSON và trả mã thoát 0 (thành công) hoặc 1 (lỗi)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "download-voice":
            from .voices import download_voice

            _json(download_voice(args.model_dir))
        elif args.command == "normalize":
            from .normalize import normalize_text, split_text

            text = normalize_text(args.text)
            _json({"normalized_text": text, "chunks": split_text(text)})
        else:
            from .service import create_default_service

            model_dir = getattr(args, "model_dir", None)
            output_dir = (
                getattr(args, "audio_dir", None) if args.command == "benchmark" else args.output_dir
            )
            service = create_default_service(model_dir=model_dir, output_dir=output_dir)
            if args.command == "synthesize":
                text = (
                    args.text
                    if args.text is not None
                    else args.text_file.read_text(encoding="utf-8-sig")
                )
                result = service.synthesize(
                    text,
                    request_id=args.request_id,
                    length_scale=args.length_scale,
                    normalize=not args.no_normalize,
                )
                _json(result.to_dict())
            elif args.command == "benchmark":
                from .evaluation import benchmark

                summary = benchmark(
                    service,
                    args.cases,
                    args.output_dir,
                    repeats=args.repeats,
                    length_scale=args.length_scale,
                    normalize=not args.no_normalize,
                    split=None if args.split == "all" else args.split,
                )
                _json(summary)
                if summary.get("fail", 0) or not summary.get("n", 0):
                    return 1
            elif args.command == "serve":
                try:
                    import uvicorn

                    from .api import create_app
                except ImportError as exc:
                    raise TTSError(
                        "ENGINE_UNAVAILABLE", "Cài API: pip install -e .[tts-api]"
                    ) from exc
                uvicorn.run(create_app(service), host=args.host, port=args.port)
            elif args.command == "cleanup":
                _json({"deleted_files": service.cleanup(older_than_hours=args.older_than_hours)})
    except TTSError as exc:
        _json(exc.to_dict(), error=True)
        return 1
    except (OSError, ValueError, TypeError) as exc:
        _json({"status": "error", "error_code": "INVALID_INPUT", "message": str(exc)}, error=True)
        return 1
    return 0
