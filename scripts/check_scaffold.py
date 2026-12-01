"""Check module layout without loading models or private data."""
from pathlib import Path
import importlib

root = Path(__file__).resolve().parents[1]
for name in ("audio", "asr", "rag", "llm", "tts"):
    importlib.import_module(f"voicerag.{name}.service")
    assert (root / "configs" / f"{name}.yaml").is_file(), name
for name in ("common", "agent", "storage", "api", "ui"):
    importlib.import_module(f"voicerag.{name}")
print("PASS: W1 scaffold imports and module configs (not model inference).")
