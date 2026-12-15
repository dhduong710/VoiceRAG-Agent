# P5.4 QA replay recovery

No application, prompt, model, dataset, or retrieval changes. Use the exact same Git HEAD,
config files, locked audio and ASR run as the original QA runs. Keep original output
directories intact. The new script checks provenance and observation identities, reuses
all successful original results unchanged, and only regenerates failed unique queries.
It checkpoints each success atomically and stops at the first technical exception.
Run sequentially, never two processes targeting the same output. Default batch size
60 new unique queries. Continue with the same command after restoring llama-server.
Do not modify or exclude individual queries after failures. If a failure persists,
return error diagnostics and server logs rather than changing the protocol.
The final summary is emitted only when all rows are technically successful.
Mock validation using original observation identities: 17b 134 new calls / 612 rows;
4b 36 new calls / 246 rows; original successful rows unchanged. This is not a
real-model inference test. Recovered outputs must be separately identified in reporting.
