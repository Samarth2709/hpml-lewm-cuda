#!/usr/bin/env bash
# Optimized planners against the compiled baseline, interleaved in one process (same commands as the report runs).
set -euo pipefail
cd "$(dirname "$0")/../lewm"
mkdir -p ../runs

# One request, strict FP32: same search, prefix tree, and the final latency configuration (I45).
python benchmark.py --device cuda --seed 47 --scenes 12 20 --repeats 10 --warmups 2 \
  --configs baseline baseline_compiled optimized_cuda optimized_tree_cuda fp32_best_latency \
  --skip-failed-configs --output ../runs/latency.json

# Batch of 8 requests, strict FP32: the final throughput configuration (T29).
python throughput.py --device cuda --scenes 12 --batch-sizes 8 --repeats 10 --warmups 2 \
  --configs baseline_compiled_batched optimized_tree_cuda_cond_merge_lt fp32_best_throughput \
  --reference optimized_tree_cuda_cond_merge_lt --check-roots-single --sustained-seconds 5 \
  --output ../runs/throughput.json

# One request, safe BF16: the 30-round BF16 tree and the same tree with hoisted conditioning and merged windows.
python bench_precision_cuda.py --device cuda:0 --mode bench --scene 12 --seed 47 --warmups 3 --repeats 25 \
  --configs optimized_tree_bf16_safe optimized_tree_bf16_safe_hoist_merge --out ../runs/bf16.json
