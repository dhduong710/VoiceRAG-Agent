"""Upload the app to a Hugging Face Docker Space (TV6).

    pip install huggingface_hub
    hf auth login                       # token with write access
    python scripts/deploy_space.py <user>/voicerag-agent [--public]

Uploads only Git-tracked files the image needs, from the current checkout, plus
deploy/space/Dockerfile and deploy/space/README.md as the Space's root files.
Local models, .venv and runtime data are never uploaded. The Space builds the
image itself and downloads the pinned models while building (about 15 minutes).
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_PATHS = ("pyproject.toml", "src/", "configs/", "scripts/", "deploy/space/start.sh")
SPACE_FILES = {"deploy/space/Dockerfile": "Dockerfile", "deploy/space/README.md": "README.md"}


def tracked_files():
    names = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True,
                           capture_output=True).stdout.decode("utf-8").split("\0")
    return [n for n in names if n and n.startswith(APP_PATHS) and "__pycache__" not in n]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("space", help="Space id, for example teddy/voicerag-agent")
    parser.add_argument("--public", action="store_true",
                        help="Create the Space as public (default private)")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="docker",
                    private=not args.public, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        files = {name: name for name in tracked_files()} | SPACE_FILES
        for source, target in files.items():
            path = Path(tmp, target)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / source, path)
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=False,
                                capture_output=True, text=True).stdout.strip()
        api.upload_folder(folder_path=tmp, repo_id=args.space, repo_type="space",
                          commit_message=f"Deploy {commit or 'local checkout'}",
                          delete_patterns=["src/**", "configs/**", "scripts/**", "deploy/**"])
    print(f"Uploaded {len(files)} files. Build log and app: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
