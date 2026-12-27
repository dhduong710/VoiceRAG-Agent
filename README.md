# VoiceRAG

VoiceRAG is a Vietnamese study assistant that runs on your computer. Ask a question by text or voice, expand a citation to check the lecture passage and page number, then follow up in the same conversation. All models run locally.

[Hướng dẫn chạy bằng tiếng Việt](docs/RUN_VI.md) · [Experiment results](results/README.md) · [Report](report/VoiceRAG-Report.pdf) · [LaTeX](report/VoiceRAG-LaTeX.zip) · [Slides](presentation/VoiceRAG-Presentation.pdf) · [PowerPoint](presentation/VoiceRAG-Presentation.pptx) · [Speaker notes](presentation/VoiceRAG-Speaker-Notes-VI.pdf)

## Demo

https://github.com/user-attachments/assets/9d2e69a2-e080-4c49-a9c2-a0fa93b89013

[Download MP4](docs/assets/VoiceRAG-v4-1080p-duet.mp4?raw=true) · 1 min 19 sec · 1080p · Vietnamese audio and subtitles

In the demo, a student plans a 30-minute review session, looks up *overfitting* in the lecture notes and asks **“Nói đơn giản hơn một chút được không?”** (“Could you put that more simply?”). The video uses the `quality-gpu` profile, a synthetic microphone input and a male voice-over for the assistant’s reply.

![VoiceRAG answering a Vietnamese question about overfitting with a citation to page 9 of the first lecture.](docs/assets/voicerag.png)

## Quick start

Try the web interface on **Ubuntu 22.04 or WSL2 with Python 3.10**, Git and `python3-venv`. The `mock` profile uses sample answers and prerecorded audio. It requires no GPU, model downloads or lecture files.

```bash
git clone https://github.com/dhduong710/VoiceRAG-Agent.git
cd VoiceRAG-Agent
bash scripts/team_release/setup.sh mock
bash scripts/team_release/run.sh mock
```

Open [localhost:8000](http://127.0.0.1:8000) and type **“Overfitting là gì?”**. Expand the citation below the answer to see the sample passage. To try voice mode, select the microphone and allow browser access. In this profile, every spoken question produces the same sample transcript. Press `Ctrl+C` in the terminal to stop the server.

## How it works

- **General questions** go directly to the local language model. For example, ask *“Mình còn 30 phút để ôn thi. Chia thời gian thế nào cho hợp lý?”*
- **Document questions** trigger a search over the lecture index. VoiceRAG retrieves up to five passages using multilingual E5 and FAISS, then uses them to answer with expandable citations. If it cannot find supporting material, it can say so.
- **Voice conversations** use Silero VAD to detect when you finish speaking, faster-whisper to transcribe Vietnamese and Piper to read the answer. You can stop playback manually or wait for the microphone to resume listening.
- **Conversation history** is shared between text and voice. You can switch input methods, reopen a chat, rename it or delete it.

## Running the models locally

| Profile | Speech recognition | Language model | Hardware |
| --- | --- | --- | --- |
| `quality-gpu` | Whisper large-v3-turbo with course terminology | Qwen3-4B-Instruct-2507 | NVIDIA GPU with CUDA |
| `lightweight` | Whisper small | Qwen3-1.7B | CPU |
| `mock` | Fixed transcript | Sample answers | CPU |

**The lecture index is included.** Both inference profiles install and verify the [660-passage FAISS index](experiments/lecture-index.zip) built from [11 lecture PDFs](materials/). Setup downloads the selected model weights. No separate index transfer or re-embedding step is needed.

<details>
<summary><strong>Set up a CPU or GPU profile</strong></summary>

Allow about 15 GB of free disk space and 16 GB of RAM. The GPU profile also needs a compatible NVIDIA driver, CUDA toolkit and cuDNN. The demo ran on an RTX 3060 with 6 GB of VRAM. Memory use depends on the workload.

From the repository root, install the build tools, select a profile and download its models. The setup script creates a virtual environment in `.venv`.

```bash
sudo apt update
sudo apt install -y python3-dev python3-venv build-essential cmake libcurl4-openssl-dev ffmpeg
profile=quality-gpu   # Use lightweight for CPU inference
bash scripts/team_release/setup.sh "$profile" --install-deps
```

Set `LLAMA_SERVER` to the path of a compatible `llama-server` executable, or build the llama.cpp revision used for the demo. Run these commands in the same shell so the profile selection carries over.

```bash
backend=cpu
if [ "$profile" = quality-gpu ]; then backend=cuda; fi
bash scripts/team_release/build_llama.sh "$backend" ee4671584cbb7da8a281e7ee846c61083fb63f58
export LLAMA_SERVER="$HOME/tools/voicerag-team-llama.cpp/build-team-$backend/bin/llama-server"
```

Start VoiceRAG and wait for speech recognition and retrieval to report ready on the [health endpoint](http://127.0.0.1:8000/api/health).

```bash
bash scripts/team_release/run.sh "$profile"
```

The launcher starts the web app on port `8000` and llama.cpp on port `8080`. Both bind to `127.0.0.1`. Press `Ctrl+C` to stop both processes.

</details>

On a machine already configured for the demo, start the app with a single command.

```bash
bash scripts/team_release/run.sh quality-gpu
```

## Evaluation

The [voice evaluation](docs/quality_upgrade/P5.md) compared two configurations on Vietnamese lecture questions. It measured transcription, retrieval and answer quality. The evaluation excluded speech detection and playback.

| Metric | Whisper small + Qwen3-1.7B | Whisper Turbo with hotwords + Qwen3-4B |
| --- | ---: | ---: |
| Word error rate ↓ | 39.14% | 18.64% |
| Hit@5 with forced retrieval ↑ | 32.64% | 67.36% |
| Strict answer correctness ↑ | 1.79% | 38.10% |

The evaluation used two speakers, clean recordings and synthetic noise. Each answerable question had one annotated passage. The model and routing policy changed together, so these results describe the full configurations. Check the cited passage before relying on an answer.

For the final configuration, forced retrieval found the annotated passage in **97 of 144** answerable speech cases. The router skipped search in **65 of those 97** cases. This gap explains why better transcripts alone did not guarantee grounded answers. Strict correctness uses 168 cases, including general questions.

Browse [P1–P5 results and predictions](results/README.md) or [rerun the P5 evaluation](docs/quality_upgrade/P5.md). After installing either model profile, the following commands reproduce the report diagnostics and the six CPU adapter trials.

```bash
.venv/bin/python report/analysis.py
bash scripts/team_release/train_adapter.sh
```

## Local data

Each profile stores its SQLite history, transcripts and runtime logs under `runtime/team/<profile>/`. Keep that directory private. The app is designed for local use and does not provide authentication. See [data handling](data/README.md) for details.

## Development

The [FastAPI application](src/voicerag/api/), [browser interface](src/voicerag/ui/) and [conversation logic](src/voicerag/agent/) live under `src/voicerag/`. Model and retrieval settings live in [configs/](configs/).

With the model profile dependencies installed, run the unit and integration tests from the repository root.

```bash
.venv/bin/python -m pip install -r requirements-release-test.txt
.venv/bin/python -m pytest -q tests/unit tests/integration
```

VoiceRAG was developed for **IT3320E · Introduction to Deep Learning** at Hanoi University of Science and Technology (HUST).
