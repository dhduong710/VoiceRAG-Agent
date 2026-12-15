# TV5 — TTS

Scope: Vietnamese speech, segment mapping, cancellation, latency/RTF.
Source: src/voicerag/tts; evaluation/tts/.

## Handover checklist
- [x] Owner / commit / model revision — TV5 (anhKhoai05); Piper 1.8.0, voice
  `vi_VN-vais1000-medium` revision `v1.0.0` (SHA-256 in `models/manifest.json`).
- [x] Setup, dependencies, model/data download — `docs/tts/README.md`,
  `requirements-tts.lock.txt`, `python -m voicerag.tts download-voice`.
- [ ] Standalone run, sample I/O and unit tests — CLI/API/demo documented in
  `docs/tts/README.md`; TV5 unit tests are kept by the owner and not yet in this repo.
- [x] API, errors, device/config assumptions — `docs/tts/INTEGRATION.md`, `configs/tts.yaml`;
  team contract `voicerag.tts.service.synthesize` yields one `AudioChunk` (WAV) per sentence.
- [x] Dataset/artifact paths, metrics and benchmark command — `docs/tts/VALIDATION.md`,
  `scripts/benchmark_tts.py`; `data/tts/reference_scripts.csv` is shared outside Git.
- [ ] Limitations, integration notes, reviewer — limitations in `docs/tts/README.md`;
  reviewer not assigned yet.
