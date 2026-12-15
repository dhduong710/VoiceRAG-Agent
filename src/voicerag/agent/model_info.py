"""Names of the models behind the running app, for the UI badge and /api/health.

Only reads configuration files and constants; it never loads a model.
"""
from pathlib import Path

import yaml

PIPER_VOICE = "Piper vi_VN-vais1000"
RETRIEVER = "multilingual-e5-small + FAISS"


def _llm_name(llm_config) -> str | None:
    try:
        data = yaml.safe_load(Path(llm_config).read_text(encoding="utf-8"))
        name = data["model"]
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return None
    quantization = data.get("quantization")
    return f"{name} {quantization}" if quantization else str(name)


def _asr_config_model(asr) -> str:
    """Model name from the ASR config, available before the model has loaded."""
    path = getattr(asr, "config_path", None)
    try:
        return Path(str(yaml.safe_load(Path(path).read_text(encoding="utf-8"))["model"])).name if path else ""
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return ""


def describe_models(mode: str, llm_config, asr=None, rag=None) -> list[dict]:
    """Return ``[{"role", "name"}]`` for the components that run for real in this mode."""
    models = []
    if asr is not None:
        model = Path(str(asr.status().get("model") or "")).name or _asr_config_model(asr)
        models.append({"role": "Nhận dạng giọng nói", "name": f"Whisper {model}".strip()})
    if mode in {"pilot", "real"}:
        llm = _llm_name(llm_config)
        if llm:
            models.append({"role": "Mô hình ngôn ngữ", "name": llm})
        models.append({"role": "Giọng đọc", "name": PIPER_VOICE})
    if rag is not None:
        models.append({"role": "Truy xuất tài liệu", "name": RETRIEVER})
    return models
