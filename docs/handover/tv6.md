# TV6 — Integration

Scope: shared schemas, SQLite, WebSocket, CI, E2E, split/experiment protocol.
Source: src/voicerag/common, agent, storage, api, ui, evaluation.py; scripts/; tests/integration/, tests/browser/.

## Current demo

Follow the setup in [README](../../README.md) and start `python scripts/run_local.py`.
Text and voice use one SQLite conversation history. Text replies are saved when
generation finishes. Voice saves the transcript, then saves only the assistant
segments acknowledged after playback. An interrupted turn retains earlier
acknowledged segments and marks that assistant message as interrupted. Neither
microphone recordings nor playback audio are written to disk at runtime.

| Case | Expected behavior |
|---|---|
| Ask “Overfitting là gì?” | Shows the mock source and page |
| Ask “Cái đó là gì?” afterward | Uses the first question from this conversation |
| Ask “Bài giảng nói gì về học phí?” | Abstains when retrieval has no evidence |
| Record speech and send | Fixed mock transcript, answer, sample playback |
| Record silence and send | Offers to record again |
| Deny microphone access | Explains how to retry |
| Interrupt during playback | Keeps only segments already acknowledged |
| Submit `demo:timeout` in text mock mode | Reports a stage timeout |

The Ogg replies are synthetic readings of fixed demo text (Windows Microsoft An
voice), with no team recordings or course content. The app uses one background
model worker; a cancelled native model call frees it only when the call returns.

## Pilot with the TV4 and TV5 releases

TV4 `4b04759` (Qwen3-1.7B Q4_K_M) and TV5 `3cebd12` (Piper, Vietnamese
`vi_VN-vais1000-medium`) are included in the TV6 integration branch. Start
`llama-server` separately with the model and context settings in
[TV4's handover](tv4.md). On Windows, the verified CPU pilot used the official
[llama.cpp b12864 release](https://github.com/ggml-org/llama.cpp/releases/tag/b12864)
on port 18080. The [pinned GGUF](https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/blob/daeb8e2d528a760970442092f6bf1e55c3b659eb/Qwen3-1.7B-Q4_K_M.gguf)
was checked against TV4's recorded SHA-256. The pilot used Piper 1.8.0. TV5's
download command checks its model and config hashes.

```bash
python -m pip install -e ".[tts]"
python -m voicerag.tts download-voice
llama-server -m models/llm/Qwen3-1.7B-Q4_K_M.gguf --alias qwen3-1.7b --host 127.0.0.1 --port 18080 -c 4096 -np 1 -ngl 0 --jinja
```

In a separate terminal in the repository root:

```bash
python scripts/run_local.py --mode pilot --llm-url http://127.0.0.1:18080
```

Try “Xin chào, hãy tự giới thiệu trong một câu.” for General, “CNN là gì?”
in a new conversation for Clarify, “Theo tài liệu, overfitting là gì?” for a
Document answer with sample evidence, and “Theo tài liệu, học phí học kỳ này
là bao nhiêu?” for an empty-evidence abstention. By default voice input still
uses the energy gate and mock ASR, so detected speech generates a fixed
transcript (real ASR and Silero VAD are described below). Retrieval uses
an example passage. The LLM then answers and Piper creates audio from the answer
text at runtime. The pilot uses separate storage and cannot be selected for
the real evaluation. Pilot retrieval stays a fixture; real retrieval is
described in the next section.

## Real retrieval from TV3

`feature/tv3-rag` is merged into the TV6 branch. `--mode real` calls TV3's public
`rag.service.retrieve` through `agent/rag_adapter.py`, which also warms the E5
model and the FAISS index on a background thread (`check_ready`) so the first
document question does not pay the load time. `/api/health` reports
`rag.state` (`loading`, `ready`, `failed`, plus `rows` and `warmup_ms`);
pilot and mock modes report `{"backend": "fixture"}`. A missing or incompatible
index fails the retrieve stage with `MODEL_UNAVAILABLE` and saves no answer.

Setup: `pip install -r requirements-rag.txt` (CPU PyTorch first, see the
[TV3 handover](tv3.md)), build the index from the private lecture corpus, and
set `VOICERAG_RAG_CONFIG` to an absolute config path if it is not
`configs/rag.yaml`. The corpus and index are not in Git. With no calibrated
cutoff (`min_score: null`) an out-of-corpus question still returns nearest
neighbours, so abstention depends on the LLM. `llm.yaml` has `timeout_s: 120`
while `model_stage_timeout_s` is 60; the pipeline timeout wins.

## Real ASR from TV2

TV2 `10c5213` (faster-whisper) is merged into the TV6 branch. Mock and pilot
voice can use it instead of the fixed transcript:

```bash
python -m pip install -e ".[asr]"
python scripts/run_local.py --mode pilot --asr real --llm-url http://127.0.0.1:18080
```

`configs/app.yaml` sets `asr` (mock/real) and `asr_config`; the default is
`configs/asr_small.yaml`, the `small` beam 5 model TV2 locked on FLEURS. Real
mode always uses TV2 ASR.

- Whisper loads on a background thread at start-up and decodes one second of
  silence. `/api/health` reports `asr.state` (`loading`, `ready`, `failed`) and
  the UI shows “Đang nạp mô hình nhận dạng giọng nói…” until it is ready. Text
  chat works meanwhile. The first start may download the weights; set `HF_HOME`.
- Recognition runs on the pipeline worker thread, outside the event loop. The
  UI shows “Đang nhận diện lời nói…” during the ASR stage.
- `BAD_AUDIO`, `NO_SPEECH` and `MODEL_UNAVAILABLE` from TV2 reach the UI with
  Vietnamese messages (`agent/asr_adapter.py`); any other ASR exception becomes
  `MODEL_UNAVAILABLE`. Nothing is saved for a failed ASR turn.
- In mock and pilot mode the default `vad: energy` feeds ASR through a TV6
  energy gate (`agent/speech_gate.py`). It keeps the whole utterance from the
  first to the last voiced frame with a 200 ms margin, ends after 800 ms of
  silence and ignores bursts under 100 ms. Set `vad: silero` in
  `configs/app.yaml` to use TV1 Silero VAD instead (needs torch and
  `requirements-audio.txt`). Real mode always uses Silero.
- On the benchmark Windows CPU TV2 measured 6.7 s p50 and 9.9 s p95 for ASR,
  so `model_stage_timeout_s: 60` leaves room for the first call.

## Measuring latency without a browser

`scripts/measure_latency.py` starts the app in-process, sends WAV files
(mono 16 kHz PCM16) through the voice WebSocket and text questions through the
chat API, then writes `E2E_latency.csv`, `latency_summary.csv` (total and
per-stage p50/p95, failed turns included) and `run.json`:

```bash
python scripts/measure_latency.py --mode pilot --asr real --llm-url http://127.0.0.1:18080 \
    --wav path/to/question.wav --repeat 5 --out artifacts/runs/latency-pilot-asr
```

No WAV file is tracked; use your own recording.

Playback is acknowledged immediately, so `playback_ms` is not listening time.
Use the browser and `export_latency.py` for timings that include playback.

## End-to-end tests

`tests/integration/test_e2e_scenarios.py` runs the app with the ASR adapter and
a fake TV2 service: noisy transcripts, TTS failure and recovery, multi-turn
voice then text, silence and short clicks, the three ASR error codes, warm-up
success and failure, and the latency export. `tests/browser/test_microphone.py`
checks refused permission, a missing microphone and the loading status in
Chromium. It is skipped unless Playwright is installed (`pip install playwright`
and `python -m playwright install chromium`, or set `VOICERAG_CHROMIUM`).

## Reproducing the evaluation

Run a synthetic smoke test:

```bash
python scripts/run_experiment.py --mode mock
```

This writes `predictions.jsonl`, `scores.csv`, `summary.csv` and `manifest.json`
to a new directory under `artifacts/runs/`. Mock scores check the harness,
pairing and metrics and should not be reported as model performance.

For a real run, add the files in the layout in [data/README.md](../../data/README.md).
QA needs `source_version` matching `configs/experiment.yaml`. The split map needs
`question_id,split` for every QA question. The audio manifest needs
`audio_id,question_id,condition` and `source_audio_id` for augmented audio.
Each ASR row needs `audio_id,model_id,transcript`; `confidence_proxy` and
`elapsed_ms` are optional. Share an empty transcript as an explicit failed
ASR case.

```bash
python scripts/validate_data.py --asr-model MODEL_ID
python scripts/run_experiment.py --mode real --baselines B0 B1 --asr-model MODEL_ID
```

The real CLI expects the TV3 and TV4 service functions with the model and index
configuration fixed. TV2 supplies precomputed outputs for the chosen model.
Real B2 requires an explicit ASR-aware repair service and is gated until TV4
hands it over.
For every recording, B0 uses the matched reference question, B1 uses the
recorded ASR transcript and B2 calls query preparation before retrieval. B1
and B2 give the same transcript to answer generation. All three use the same
document route and top-k retrieval. A clarification or abstention by B2 is
recorded as such. Aggregates are weighted by recording and grouped by condition.
Retrieval and answer scores are reported only for answerable cases; correct
abstention is reported separately. Exact match, token F1 and citation ID match
should be supplemented with manual grounding review. Failed module calls or
empty ASR transcripts remain in the results and give a nonzero exit. Experiment
timings cover retrieval/QA, with recorded ASR timing in a separate column.

Export text and voice timings after running the app in the browser:

```bash
python scripts/export_latency.py --mode mock --log runtime/mock_turns.jsonl --out artifacts/runs/mock-latency
```

This exports `E2E_latency.csv` and `latency_summary.csv`. Use `--mode pilot` with
`runtime/pilot_turns.jsonl` for pilot timings or `--mode real` with
`runtime/turns.jsonl` for real timings. Voice timing starts after sending a recording
and includes completed playback or the point of failure/interruption. The log
excludes chat text and audio.

## Public demo on Hugging Face Spaces

`deploy/space/` holds a Docker Space for the free CPU tier (2 vCPU, 16 GB RAM).
The image builds `llama-server` from the llama.cpp sources vendored in the pinned
`llama-cpp-python` release, installs the app with `.[asr,tts]`, and downloads the
pinned Qwen3 GGUF, Whisper small and Piper voice with `scripts/setup_models.py`
while building, so restarts do not download them again. `start.sh` starts
`llama-server` on 127.0.0.1:8080 (the address in `configs/llm.yaml`), then the app on
port 7860 with `configs/space.yaml`: pilot pipeline, TV2 Whisper, TV4 Qwen3, TV5 Piper.

The image does not install torch, so the energy gate stands in for Silero VAD.
The private lecture corpus and its index cannot be shipped in a public image, so
`documents: false` makes document questions return a notice instead of the
fixture lecture passage. General questions reach the LLM. To serve real document
answers, switch `configs/space.yaml` to `mode: real`, drop `documents: false`,
add the Silero and `requirements-rag.txt` dependencies and a private index
volume to the Dockerfile, and deploy again.

Deploy from a clean checkout of `feature/tv6-integration`:

```powershell
pip install huggingface_hub
hf auth login                                   # token with write access
python scripts/deploy_space.py <hf-user>/voicerag-agent --public
```

The script uploads only the Git-tracked files the image needs, with
`deploy/space/Dockerfile` and `deploy/space/README.md` as the Space's root files.
The first build takes about 15 minutes; the build log is on the Space page.
Chat history on the Space lives in the container and resets on every restart.

## Demo on a VM (Oracle Cloud Always Free)

Free alternative: an Oracle Cloud Always Free Ampere VM (4 OCPU, 24 GB). `deploy/vm/compose.yaml` builds the
same image with `-DGGML_NATIVE=ON` (ARM kernels) and puts Caddy in front for
automatic https on `<public-ip>.sslip.io`; browsers allow the microphone only on
https. On the VM, from a copy of this branch:

```bash
bash deploy/vm/setup.sh          # installs Docker, opens 80/443, builds and starts
```

The Oracle security list of the VM's subnet must allow TCP 80 and 443 from
0.0.0.0/0. Run the same command again to redeploy after pulling new code. Chat
history is kept in a Docker volume and survives restarts.

## Hands-free voice mode

One tap on the mic opens voice mode and the browser streams the microphone as
16 kHz PCM16 (`mic-stream.js`, an AudioWorklet) to `/ws/voice/{session}` with
`{"type": "start", "live": true}`. The server feeds 20 ms frames to the selected VAD
(`vad: silero` for TV1, otherwise the energy gate; real mode always uses Silero). When the VAD closes an
utterance the turn runs by itself, so the transcript appears as soon as Whisper
finishes and before the answer is generated. The connection ignores the microphone
while an answer is processed or played, then listens again. The pause button mutes
sending, the stop button cancels the current answer, `{"type": "stop"}` ends the session.
Push-to-talk (`start` without `live`, then `end_input`) is still accepted.
Not done yet: barge-in (talking over the answer; TV1's `audio/barge_in.py` is not
connected to the app), which needs echo handling on speakers,
and partial transcripts while speaking, which need streaming ASR.

## Handover checklist

- [ ] TV1–TV5 commit, configuration, versions and sample payloads verified
- [ ] Real setup and model/index download documented after handover
- [ ] Text, voice and failure scenarios verified with real modules
- [ ] Frozen split, corpus, ASR and B0–B2 results reviewed
- [ ] Real latency, human grounding review and known limitations added to report
