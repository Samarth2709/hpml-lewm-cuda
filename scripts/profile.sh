#!/usr/bin/env bash
# Nsight Systems traces of three requests of the compiled baseline and of the final latency configuration (I45).
set -euo pipefail
cd "$(dirname "$0")/../lewm"
OUT=../runs/profile
mkdir -p "$OUT"
for config in baseline_compiled fp32_best_latency; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
    --trace=cuda,nvtx,osrt --cuda-graph-trace=node --force-overwrite=true -o "$OUT/$config" \
    python profile_request.py --device cuda --mode nsys --configs "$config" --nsys-requests 3 --output-dir "$OUT"
  nsys stats --report cuda_gpu_kern_sum --format csv --output "$OUT/$config" "$OUT/$config.nsys-rep"
done
