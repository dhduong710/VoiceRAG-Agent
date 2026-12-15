# Step 11C — Final verification

The application uses a neutral, Claude-inspired layout with original VoiceRAG branding.
The same composer moves into the empty state and back to the bottom of the chat.
No research configurations or results are modified. The application profile is
`configs/asr_small_interactive_cuda.yaml` on the tested RTX 3060; CPU remains a manual fallback.
The application is a turn-based voice assistant with manual interruption, not full-duplex.

## Verification on WSL

Install Node.js 22 (development only) and Playwright with Chromium. Keep the working
CPU torch/torchaudio pair; do not reinstall all model requirements just to run tests.
Stop the app server before the real smoke test, keep the original llama-server running.

```bash
mkdir -p artifacts/runs/step11c_verify
set -o pipefail
node --version | tee artifacts/runs/step11c_verify/node.txt
python -m pip check | tee artifacts/runs/step11c_verify/pip_check.txt
python -m pytest -q -rs tests/unit tests/integration 2>&1 | tee artifacts/runs/step11c_verify/pytest.log
python -m pytest -q -rs tests/browser 2>&1 | tee artifacts/runs/step11c_verify/browser.log
python scripts/check_scaffold.py | tee artifacts/runs/step11c_verify/scaffold.log
```

Check both pytest exit statuses and skip reasons. Missing Node/browser is not a frontend pass.
Real smoke test uses a new output directory (no overwrite) and validation WAV, not test data:

```bash
python -u runtime/tv4_human_tools/run_real_e2e_smoke.py \
  --asr-config configs/asr_small_interactive_cuda.yaml \
  --llm-url http://127.0.0.1:8080 \
  --wav runtime/tv4_human/validation/raw/Q149_S001_clean.wav \
  --out artifacts/runs/step11c_real_smoke
```

Manual browser acceptance: both themes, Vietnamese text, centered home composer,
first send moves composer to bottom, new chat moves it back, citation labels,
follow-up, microphone permission, hands-free end-of-utterance and playback,
manual interruption/recovery, text/voice persistence after refresh, narrow viewport.
Note actual outcomes and failures. Do not mark unperformed checks as passed.
Keep QA/audio, DB, logs, models, private runtime bundles and lecture files outside Git.
The experimental method and internal evidence limits remain unchanged.

## Browser microphone verification (fix)

Install the full Chromium browser (`python -m playwright install chromium`), not
only the headless shell. Browser tests use full Chromium in headless mode;
`VOICERAG_CHROMIUM` can select an explicitly installed Linux Chromium executable.
The native denial test sets a denied permission using CDP. The successful native
capture test uses a generated tone/silence WAV and the real getUserMedia +
AudioWorklet path. Automatic permission acceptance is restricted to that test.
The WAV is a test signal for mock VAD, not human speech or a research sample.
A separate injected NotSupportedError test verifies the localized error message.
Browser launch failures are not counted as a pass. If capture still fails, collect
`pytest -vv -s tests/browser/test_microphone.py` output; the browser console logs
the failing microphone initialization stage, exception name, and message.
Do not infer a physical microphone or semantic accuracy pass from these mock tests.
