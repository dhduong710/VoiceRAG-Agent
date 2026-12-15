"""Explicit, checksum-verified download of one reproducible Vietnamese voice.

Synthesis never downloads files automatically. Keep attribution/model card next
to the voice; do not put the 63 MB model binary in the Git repository.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .errors import TTSError

VOICE_ID = "vi_VN-vais1000-medium"
VOICE_REVISION = "v1.0.0"
VOICE_MODEL_SHA256 = "ec7c89e2c85f4d1edc24b6120c18aaf1bda614f06b511567eb9c7c0de15e2dab"
VOICE_CONFIG_SHA256 = "fafb9da1354ed4b77c31af228ed41fb41cd825c14cffa105454b25e6ae751ee0"
VOICE_BASE_URL = (
    f"https://huggingface.co/rhasspy/piper-voices/resolve/{VOICE_REVISION}/vi/vi_VN/vais1000/medium"
)


def sha256_file(path: Path) -> str:
    """Tính SHA-256 của file để xác minh model tải về đúng bản chính thức."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, target: Path, *, expected_sha256: str | None = None) -> None:
    if target.is_file():
        if expected_sha256 is None or sha256_file(target) == expected_sha256:
            return
        raise TTSError("MODEL_CHECKSUM_MISMATCH", f"File đã có sai checksum: {target}")
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as tmp:
            temp_path = Path(tmp.name)
            request = Request(url, headers={"User-Agent": "VoiceRAG-Agent-TTS/0.1"})
            with urlopen(request, timeout=60) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    tmp.write(chunk)
        if expected_sha256 and sha256_file(temp_path) != expected_sha256:
            raise TTSError("MODEL_CHECKSUM_MISMATCH", "Model tải về không khớp SHA-256 chính thức.")
        os.replace(temp_path, target)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise TTSError("DOWNLOAD_FAILED", f"Không tải được voice: {exc}") from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def download_voice(model_dir: Path) -> dict:
    """Tải voice tiếng Việt cố định, kiểm tra SHA-256 và ghi ``voice_manifest.json``."""
    model_dir = Path(model_dir).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    model = model_dir / f"{VOICE_ID}.onnx"
    config = model_dir / f"{VOICE_ID}.onnx.json"
    card = model_dir / "MODEL_CARD"
    _fetch(
        f"{VOICE_BASE_URL}/{model.name}?download=true", model, expected_sha256=VOICE_MODEL_SHA256
    )
    _fetch(f"{VOICE_BASE_URL}/{config.name}", config, expected_sha256=VOICE_CONFIG_SHA256)
    _fetch(f"{VOICE_BASE_URL}/MODEL_CARD", card)
    try:
        info = json.loads(config.read_text(encoding="utf-8"))
        if info["audio"]["sample_rate"] != 22050:
            raise ValueError("Unexpected voice sample rate")
        if info["espeak"]["voice"] != "vi":
            raise ValueError("Unexpected voice language")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise TTSError(
            "INVALID_VOICE_CONFIG", "Config voice không đúng định dạng tiếng Việt dự kiến."
        ) from exc
    manifest = {
        "voice_id": VOICE_ID,
        "revision": VOICE_REVISION,
        "source": VOICE_BASE_URL,
        "model_path": str(model),
        "config_path": str(config),
        "sample_rate_hz": 22050,
        "sha256": sha256_file(model),
        "config_sha256": sha256_file(config),
        "model_card": str(card),
        "dataset_license": "CC BY 4.0 (see MODEL_CARD)",
    }
    (model_dir / "voice_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
