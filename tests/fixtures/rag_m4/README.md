# M4 integration scenarios

Eleven original development scenarios, not approved QA/gold or a data split.
The harness runs the same groups first with the isolated M1 synthetic index,
then with all 660 lecture candidate chunks. It adds empty-index and clarify
contract probes. Do not turn these questions into a cutoff calibration set.

`service-test` uses real E5/FAISS, owner TV4 routing/response policy and owner
TV6 API, WebSocket and SQLite, with scripted LLM/ASR and synthetic VAD/TTS.
In particular, scripted abstention on O01/O02 proves wiring only. RAG continues
to return uncalibrated nearest neighbors. This mode can never complete M4.

`real` is blocked unless dependencies, local ASR/Piper models, local llama.cpp
health and audio input files are available. No automatic download or fallback.
Audio names: V01.wav, V02.wav, G02.wav, F01-follow.wav, F01-anchor.wav, C01.wav.
Use PCM16 mono 16 kHz, 0–30 seconds (nonempty). Questions for F01: follow-up
“Nó có ưu điểm gì?”; anchor: the T02 question. C01 uses its catalog question.
Model inference is real in that mode, but protocol playback ACK is simulated;
it does not certify physical microphone/speaker or browser playback.

All detailed traces, question/transcript/history, generated text and SQLite files
remain gitignored. Raw answer citations are audited before TV6 filters them.
