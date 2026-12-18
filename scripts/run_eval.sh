#!/usr/bin/env bash
# Closed-loop PushT quality check: 96 start states x 3 seeds = 288 episodes per policy.
set -euo pipefail
cd "$(dirname "$0")/../lewm"
mkdir -p ../runs
python evaluate.py --device cuda --set eval96 \
  --policies baseline optimized_cuda fp32_best_latency --output ../runs/eval96.json
