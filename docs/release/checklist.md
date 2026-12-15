# Release acceptance checklist

## Local verification

Run from the repository root, with the existing working virtual environment and Node.js available. Do not reinstall dependencies merely to repeat a test.

```bash
mkdir -p artifacts/runs/step12_release
set -o pipefail
python -m pip check | tee artifacts/runs/step12_release/pip_check.txt
python scripts/check_scaffold.py | tee artifacts/runs/step12_release/scaffold.log
python -m pytest -q -rs tests/unit tests/integration 2>&1 | tee artifacts/runs/step12_release/pytest.log
python -m pytest -q -rs tests/browser 2>&1 | tee artifacts/runs/step12_release/browser.log
```

Expected: no failures/errors, optional snapshot skips explained. Three new audit tests supplement the previous 497 passes; exact counts depend on the checkout. Deprecation warnings are documented, not suppressed. If failures occur, stop before release.

Use the already verified CUDA real E2E smoke evidence unless model or runtime code has changed. For a fresh real smoke, stop the application server, leave the verified llama-server running, use a new output directory:

```bash
timeout 1200s python -u scripts/research_replay/run_real_e2e_smoke.py \
    --asr-config configs/asr_small_interactive_cuda.yaml \
    --llm-url http://127.0.0.1:8080 \
    --wav runtime/tv4_human/validation/raw/Q149_S001_clean.wav \
    --out artifacts/runs/step12_release_real_smoke
```

On a real browser with microphone permission, manually verify the home composer moves to chat, Vietnamese characters, greeting, general/document QA with source labels, follow-up, microphone capture, automatic end-of-turn and playback, listening again, manual interruption, and saved history after refresh. Note actual observations; fake-microphone tests do not replace this.

## Git safety and handover

- Save private bundles/results and original code/checksum receipts outside Git. Do not delete them during cleanup. Preserve the exact historical benchmark environment if replaying; the final app policy differs.
- Inspect `git status --short`, stage only reviewed source/config/docs/tests. Never use `git add -f` for private material. Inspect `git diff --cached --stat` and `git diff --cached`.
- `python scripts/audit_release.py` checks Git-index paths, extensions, modes, sizes and whitespace. It does not scan file contents, Git history, secrets or licenses. Manually check staged text for private data and confirm authorization for existing public fixtures/assets. Review `git log --all --name-only` for accidental historical inclusion separately. If private content was already committed, do not push until it is handled.
- Commit and push the feature branch only after tests and review. Open a PR; do not force-push or merge to main without team agreement. Tag after the release commit is accepted.
- Share the authorized TV3 corpus/index and optional research dataset/receipts separately through a private channel. Distribute no personal recordings without consent.
