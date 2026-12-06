from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "audio.yaml"


def load_audio_config(path: Path = CONFIG_PATH) -> dict:
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid audio configuration")

    expected = {
        "model": "silero-vad",
        "device": "cpu",
        "sample_rate": 16000,
        "channels": 1,
        "format": "pcm16",
    }

    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Unsupported audio configuration: {key}")

    return config
