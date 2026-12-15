"""Transcribe one mono 16 kHz PCM16 WAV and print a UTF-8 JSON result."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from voicerag.asr.service import ASRService
from voicerag.asr.transcribe import read_wav
from voicerag.asr.whisper_backend import ASRConfig
from voicerag.common.errors import VoiceRAGError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="Input WAV file")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/asr.yaml")
    parser.add_argument("--language", help="Override the language in the ASR configuration")
    args = parser.parse_args()

    try:
        segment = read_wav(args.wav)
        config = ASRConfig.from_yaml(args.config)
        result = ASRService(config).transcribe(segment, args.language)
    except VoiceRAGError as error:
        parser.exit(1, f"{error.code.value}: {error}\n")
    except (OSError, TypeError, ValueError) as error:
        parser.exit(1, f"ASR failed: {error}\n")

    payload = json.dumps(asdict(result), ensure_ascii=False, indent=2)
    sys.stdout.buffer.write((payload + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
