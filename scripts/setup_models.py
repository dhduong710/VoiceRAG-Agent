"""Download the pinned model files the app needs (TV6).

    python scripts/setup_models.py            # LLM GGUF, Whisper and Piper voice
    python scripts/setup_models.py --only llm

Files go to the paths the configs already name, so no config changes are needed:
models/llm/ for the GGUF, the Hugging Face cache for Whisper, models/tts/ for Piper.
Model files are never committed. Needs huggingface_hub, faster-whisper and piper
(``pip install -e ".[asr,tts]" huggingface_hub``).
"""
import argparse
from pathlib import Path

import yaml

LLM_REPO = "ggml-org/Qwen3-1.7B-GGUF"
LLM_REVISION = "daeb8e2d528a760970442092f6bf1e55c3b659eb"  # pinned in docs/handover/tv6.md


def llm(config=Path("configs/llm.yaml")):
    from huggingface_hub import hf_hub_download

    target = Path(yaml.safe_load(config.read_text(encoding="utf-8"))["model_path"])
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(LLM_REPO, target.name, revision=LLM_REVISION,
                                local_dir=target.parent))


def asr(config=Path("configs/asr_small.yaml")):
    from faster_whisper import download_model

    options = yaml.safe_load(config.read_text(encoding="utf-8"))
    return Path(download_model(options["model"], revision=options.get("revision")))


def tts(model_dir=Path("models/tts")):
    from voicerag.tts.voices import download_voice

    return Path(download_voice(model_dir)["model_path"])


STEPS = {"llm": llm, "asr": asr, "tts": tts}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=STEPS, action="append",
                        help="Download only this model (repeatable)")
    for name in parser.parse_args().only or STEPS:
        print(f"{name}: {STEPS[name]()}", flush=True)


if __name__ == "__main__":
    main()
