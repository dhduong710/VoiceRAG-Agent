#!/usr/bin/env bash
# Re-run the six CPU adapter trials with the original paired validation inputs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
.venv/bin/python scripts/team_release/restore_experiments.py
exec .venv/bin/python scripts/quality_upgrade/adapter_validation.py \
  --questions runtime/tv4_step6c/reviewer_private/questions_candidate.jsonl \
  --audio runtime/tv4_human/validation/asr_manifest.csv \
  --primary artifacts/runs/quality_p1_asr/turbo_hotwords/asr_outputs.jsonl \
  --config configs/rag.yaml --prior results/quality_p2_2_repair \
  --out "${1:-artifacts/runs/adapter_replay}"
