"""Run the local app. Mock mode is the default until module handover."""
import argparse
from pathlib import Path

import uvicorn
import yaml

from voicerag.api.main import Settings, create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "real"))
    parser.add_argument("--config", type=Path, default=Path("configs/app.yaml"))
    parser.add_argument("--port", type=int)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        mode = args.mode or config.get("mode", "mock")
        if mode not in {"mock", "real"}:
            raise ValueError("mode must be mock or real")
        timeout, top_k = float(config["stage_timeout_s"]), int(config["top_k"])
        port = args.port if args.port is not None else int(config["port"])
        if timeout <= 0 or top_k <= 0 or not 1 <= port <= 65535:
            raise ValueError("stage_timeout_s and top_k must be positive; port must be 1–65535")
        db_path = config["mock_chat_db"] if mode == "mock" else config["chat_db"]
        log_path = config["mock_turn_log"] if mode == "mock" else config["turn_log"]
        settings = Settings(mode, args.db or Path(db_path), args.log or Path(log_path),
                            timeout, top_k, str(config.get("voice_id") or "default"))
    except (OSError, KeyError, ValueError, TypeError, AttributeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    uvicorn.run(create_app(settings), host=config["host"], port=port, ws_max_size=1_000_000)


if __name__ == "__main__":
    main()
