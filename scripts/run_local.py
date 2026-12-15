"""Run the local app with mock, TV4/TV5 pilot, or fully real module selection."""
import argparse
from pathlib import Path

import uvicorn
import yaml

from voicerag.agent.services import ASR_BACKENDS, MODES
from voicerag.api.main import Settings, create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--config", type=Path, default=Path("configs/app.yaml"))
    parser.add_argument("--port", type=int)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--llm-config", type=Path, default=Path("configs/llm.yaml"))
    parser.add_argument("--llm-url", help="Override the local llama-server URL")
    parser.add_argument("--asr", choices=ASR_BACKENDS,
                        help="mock: fixed transcript; real: TV2 Whisper (needs the asr extra)")
    parser.add_argument("--asr-config", type=Path, help="TV2 ASR YAML (default from app.yaml)")
    parser.add_argument("--legacy-policy", action="store_true", help="Use the original routing policy for reproducibility")
    parser.add_argument("--quality-policy", action="store_true", help="Opt in to P4.2 QA policy")
    args = parser.parse_args()
    if args.legacy_policy and args.quality_policy:
        parser.error("Choose only one policy")
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        mode = args.mode or config.get("mode", "mock")
        if mode not in MODES:
            raise ValueError("mode must be mock, pilot or real")
        timeout = float(config["stage_timeout_s"] if mode == "mock" else config["model_stage_timeout_s"])
        top_k = int(config["top_k"])
        port = args.port if args.port is not None else int(config["port"])
        if timeout <= 0 or top_k <= 0 or not 1 <= port <= 65535:
            raise ValueError("stage timeout and top_k must be positive; port must be 1–65535")
        prefix = f"{mode}_" if mode != "real" else ""
        settings = Settings(
            mode=mode, db=args.db or Path(config[prefix + "chat_db"]),
            log=args.log or Path(config[prefix + "turn_log"]),
            timeout=timeout, top_k=top_k, voice_id=str(config.get("voice_id") or ""),
            llm_config=args.llm_config, llm_url=args.llm_url,
            asr="real" if mode == "real" else (args.asr or config.get("asr", "mock")),
            asr_config=args.asr_config or Path(config.get("asr_config", "configs/asr_small.yaml")),
            documents=bool(config.get("documents", True)),
            vad=str(config.get("vad", "energy")),
            application_policy=mode == "real" and not args.legacy_policy,
            quality_policy=args.quality_policy,
        )
        if settings.asr not in ASR_BACKENDS:
            raise ValueError("asr must be mock or real")
    except (OSError, KeyError, ValueError, TypeError, AttributeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    uvicorn.run(create_app(settings), host=config["host"], port=port, ws_max_size=1_000_000)


if __name__ == "__main__":
    main()
