# TV1 - Audio Processing and VAD

## 1. Module Overview

- Owner: TV1
- Branch: feature/tv1-audio
- Model: Silero VAD 6.2.0
- Backend: PyTorch CPU
- Language priority: Vietnamese

Implemented components:

- PCM16 audio capture adapter
- Audio normalization and clipping detection
- Streaming PCM buffering
- Silero voice activity detection
- Speech endpoint detection and pre-roll
- Barge-in detection
- Session-based audio processing
- Audio dataset preparation and noise augmentation
- Unit tests and pilot benchmarks

## 2. Setup

Run from the repository root.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements-audio.txt
    python -m pip install -e .

FFmpeg is required for converting external recordings.

    sudo apt install -y ffmpeg

Silero VAD uses pretrained weights provided by the
installed package. No additional training is required.

## 3. Public API

Public entry point:

    voicerag.audio.service

Functions:

    feed(pcm_frame, sample_rate, session_id) -> list[VADEvent]
    set_playback(session_id, is_playing) -> None
    reset_session(session_id) -> None

Input format:

- Raw PCM16 little-endian
- Mono
- Sample rate: 16000 Hz
- Recommended frame duration: 20 ms
- Recommended frame size: 640 bytes
- Internal VAD window: 512 samples

Output events:

- speech_start
- speech_end
- barge_in

The speech_end event contains a SpeechSegment with:

- pcm16
- sr_hz
- start_ms
- end_ms

Example:

    from voicerag.audio.service import feed, reset_session

    events = feed(bytes(640), 16000, "demo")
    # Expected output for silence: []
    reset_session("demo")

Error handling:

- BAD_AUDIO: Invalid audio format or input
- MODEL_UNAVAILABLE: Failed model initialization

## 4. Configuration

Configuration file: configs/audio.yaml

| Parameter | Value |
|---|---:|
| Sample rate | 16000 Hz |
| Channels | 1 |
| Speech threshold | 0.5 |
| Minimum speech duration | 128 ms |
| Pre-roll | 250 ms |
| Silence timeout | 600 ms |
| Tail padding | 128 ms |
| Maximum segment duration | 32000 ms |
| Barge-in threshold | 0.5 |
| Minimum barge-in speech | 300 ms |

Timing parameters are quantized according to the
32 ms internal VAD window.

## 5. Dataset Preparation

Pilot dataset:

- 20 original Vietnamese recordings
- 20 recordings with synthetic white noise at 20 dB
- 20 recordings with synthetic white noise at 10 dB
- 2 non-speech control samples
- Total: 62 WAV files

All recordings use PCM16 mono at 16000 Hz.

Noise augmentation uses deterministic random seeds.
SNR is calculated over the complete recording.

Preparation command:

    python scripts/prepare_audio.py

Pilot data paths:

- runtime/tv1-pilot/raw/
- runtime/tv1-pilot/clean/
- runtime/tv1-pilot/augmented/
- runtime/tv1-pilot/controls/
- runtime/tv1-pilot/audio_manifest.csv
- runtime/tv1-pilot/ground_truth.csv

Pilot data is separate from the official QA dataset.
Audio recordings and private runtime data are excluded
from the repository.

## 6. Testing

Unit tests:

    python -m pytest -q

Recorded result: 29 passed.

Real audio smoke test:

    python scripts/smoke_audio.py

Requires runtime/tv1-smoke/input.wav.

VAD benchmark:

    python scripts/benchmark_vad.py

Barge-in benchmark:

    python scripts/benchmark_barge_in.py

Both benchmarks require the local pilot dataset and
manually annotated speech boundaries.

## 7. VAD Benchmark Results

| Metric | Clean | Noise 20 dB | Noise 10 dB |
|---|---:|---:|---:|
| Samples | 20 | 20 | 20 |
| Detected | 20 | 20 | 20 |
| Detection rate | 100% | 100% | 100% |
| False trigger files | 0 | 0 | 0 |
| Fragmented files | 0 | 0 | 0 |
| Incomplete files | 0 | 0 | 0 |
| Maximum start clipping (ms) | 0 | 0 | 0 |
| Maximum end clipping (ms) | 0 | 0 | 0 |
| Endpoint latency p50 (ms) | 670 | 670 | 690 |
| Endpoint latency p95 (ms) | 716.5 | 715.5 | 734.5 |
| Real-time factor p50 | 0.006 | 0.006 | 0.006 |

Neither non-speech control sample caused a false trigger.

Endpoint latency is measured on the audio timeline.
It does not include microphone, network or UI latency.

Results apply only to the current pilot dataset.

## 8. Barge-in Benchmark Results

| Metric | Result |
|---|---:|
| Successful interruptions | 10/10 |
| Interruption success rate | 100% |
| Non-speech false triggers | 0/10 |
| Detection latency p50 | 345 ms |
| Detection latency p95 | 535 ms |
| Preserved speech segments | 10/10 |
| Simulated playback false triggers | 10/10 |

Playback leakage was simulated using speech recordings
scaled to 20% of their original amplitude.

Detection latency measures speech onset to the
barge-in event, not actual playback termination.

## 9. Evaluation Artifacts

- evaluation/vad/vad_eval.csv
- evaluation/vad/vad_summary.csv
- evaluation/vad/config.json
- evaluation/vad/barge_in_eval.csv
- evaluation/vad/barge_in_summary.csv

## 10. Integration Notes

TV2:

- Receive SpeechSegment from speech_end events.
- Pass PCM16 audio to the ASR service.

TV6:

- Send PCM16 mono audio at 16000 Hz.
- Maintain a unique session ID.
- Call set_playback(session_id, True) when playback starts.
- Call set_playback(session_id, False) when playback stops.
- Handle barge_in events by cancelling the active response
  and stopping playback.
- Preserve the current speech buffer during interruption.
- Call reset_session when the voice session ends or
  its audio state must be discarded.
- Do not reset the session immediately after barge-in.
- Run model inference outside the asynchronous event loop.

## 11. Known Limitations

- VAD does not perform noise suppression.
- VAD cannot distinguish user speech from playback speech.
- Simulated playback leakage caused false interruptions
  in all 10 evaluated cases.
- Browser echo cancellation and real microphone/playback
  integration still require validation.
- Automatic barge-in should remain disabled until the
  integration acceptance criteria are satisfied.
- Manual interruption remains the fallback.
- Pilot results do not establish generalization to
  unseen speakers or natural acoustic environments.

## 12. Pending Tasks

- Record the official QA dataset after TV4 freezes it.
- Preserve the official question-level data splits.
- Generate official noisy audio and audio manifest.
- Deliver the audio dataset to TV2.
- Integrate the audio service with TV6.
- Evaluate real microphone and playback interruption.
- Complete final evaluation on the official dataset.

Reviewer: Pending team review.

## 13. Reproducibility Information

- Python: 3.12.14
- Platform: Linux-6.6.114.1-microsoft-standard-WSL2-x86_64-with-glibc2.43
- numpy: 2.5.5
- scipy: 1.18.1
- torch: 2.15.0+cpu
- torchaudio: 2.11.1+cpu
- silero-vad: 6.2.0
- PyYAML: 6.0.2
- pytest: 8.3.5
- Implementation commit: 53ca9dbaf55cb08d7d30f5494d3b6cf9ba36b37d
- CPU: Intel(R) Core(TM) i7-14650HX
