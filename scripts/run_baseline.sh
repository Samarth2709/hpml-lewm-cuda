#!/usr/bin/env bash
# Strict-FP32 baselines on one NVIDIA L4: the eager planner and the compiled planner.
set -euo pipefail
cd "$(dirname "$0")/../lewm"
mkdir -p ../runs
python benchmark.py --device cuda --seed 47 --scenes 12 20 --repeats 10 --warmups 2 \
  --configs baseline baseline_compiled --output ../runs/baseline.json
