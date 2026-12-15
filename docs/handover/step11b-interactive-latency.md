# Step 11B — Interactive deployment pilot

Minimal editorial theme, warm neutrals with a restrained red accent. No course label in homepage or identity; citations and course-aware routing unchanged. Voice meter uses the same live level input, with simple bars instead of an animated orb. No changes to frozen research methods, data, or evaluation configs.

Run the CPU and CUDA profiles in separate processes with the same GPU-offloaded llama-server alive. Stop the web app and other workloads first. The CPU profile uses configs/asr_small.yaml; CUDA uses configs/asr_small_interactive_cuda.yaml. Both keep model revision, language and beam size; compute precision differs. The runner measures from end_input, uses whole recordings (not live endpointing), and immediately ACKs playback. Excluded warmup, six fixed validation WAVs x two repetitions per profile, new conversations, interrupt and recovery checks. No QA correctness evaluation. GPU memory is sampled about every 0.5s, so it can miss transient peaks. Model alias is checked but server file identity requires the operator to keep the same server running. No automatic CPU fallback in the app. No automatic barge-in or incremental TTS streaming is added in this step.

```bash
python -u scripts/benchmark_interactive_latency.py run --profile cpu --out artifacts/runs/step11b_cpu
python -u scripts/benchmark_interactive_latency.py run --profile cuda --out artifacts/runs/step11b_cuda
python scripts/benchmark_interactive_latency.py compare --cpu artifacts/runs/step11b_cpu --cuda artifacts/runs/step11b_cuda --out artifacts/runs/step11b_comparison.json
```

CUDA is a candidate only when both runs complete all checks, median first audio improves >=10%, nearest-rank p95 does not increase, corpus WER increases <=5 percentage points, and observed GPU headroom is >=512 MiB with at least three memory samples and initial used memory >=512 MiB (a coarse guard, not proof of concurrent model residency). Small sample and sequential run order limit conclusions. Keep CPU default if a gate fails; inspect output if either run errors. Actual browser interaction and full regression suite remain release gates.
