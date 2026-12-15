import pytest
import yaml

from voicerag.audio import service
from voicerag.audio.config import load_audio_config


def test_audio_config(tmp_path):
    config = load_audio_config()

    assert config["sample_rate"] == 16000
    assert config["channels"] == 1

    config["sample_rate"] = 48000
    path = tmp_path / "audio.yaml"
    path.write_text(yaml.safe_dump(config))

    with pytest.raises(ValueError):
        load_audio_config(path)


def test_service_uses_config(monkeypatch, tmp_path):
    class FakeVAD:
        def probability(self, pcm):
            return 0.9

        def reset(self):
            pass

    config = load_audio_config()
    config["speech_threshold"] = 0.95

    path = tmp_path / "audio.yaml"
    path.write_text(yaml.safe_dump(config))

    monkeypatch.setattr(service, "SileroVAD", FakeVAD)
    monkeypatch.setattr(
        service,
        "load_audio_config",
        lambda: load_audio_config(path),
    )

    try:
        for _ in range(20):
            assert service.feed(
                bytes(1024), 16000, "config-test"
            ) == []
    finally:
        service.reset_session("config-test")
