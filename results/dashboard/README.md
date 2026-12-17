# PushT on NVIDIA L4

## Direct comparison on one L4, December 16

![Warm request speedups over compiled FP32, scene 12](matched_l4.png)

We timed all four planners together at [6420bf9](https://github.com/jiviny/hpml-lewm-cuda/commit/6420bf9). Each scene used seed 47, three warm-ups and 30 shuffled sets. The compiled flat search is the timing baseline. The public tree is the FP32 planner from [main at 98d2512](https://github.com/Samarth2709/hpml-lewm-cuda/commit/98d2512).

On scene 12, FP32 replay ran **1.30×** as fast as the public tree. BF16 replay ran **2.66×** as fast. The first requests took 135.8, 206.3 and 213.2 seconds for the public tree, FP32 replay and BF16 replay, respectively.

The latest PushT evaluation paired 96 starts with three seeds each. Both FP32 trees solved the same 196 trials. BF16 replay solved 200, gaining 15 and losing 11 against the public tree. Relative to eager FP32 (198), its 95% interval was −4.51 to +5.56 percentage points, above the −7.5 point limit.

[Warm medians, p95 times, paired 95% intervals and first calls](matched_l4.csv) for scenes 12, 6 and 20 include the additional eager control.

```bash
python experiments.py benchmark --device cuda --scenes 12 6 20 --seed 47 --warmups 3 --repeats 30 \
    --configs baseline baseline_compiled optimized_tree_cuda optimized_tree_fp32_replay optimized_tree_bf16_safe_hoist_merge \
    --output runs/comparison/benchmark.json
python experiments.py evaluate --device cuda --set eval96 \
    --policies optimized_tree_cuda optimized_tree_fp32_replay optimized_tree_bf16_safe_hoist_merge \
    --output runs/comparison/eval96.json
```

## Separate FP32 comparison, December 16

We tested [public main at 98d2512](https://github.com/Samarth2709/hpml-lewm-cuda/commit/98d2512) with PyTorch 2.8.0 and CUDA 12.8. TF32 was off.
Each request used 300 candidates and 30 rounds. Each scene used seed 47, three warm-ups
and 30 paired timings in shuffled order. The table shows warm medians and speedup over
the public tree with paired 95% bootstrap intervals.

| Scene | Compiled FP32 | Public tree | Replay | Tree / replay |
|---|---:|---:|---:|---:|
| 12 | 900.91 ms | 153.13 ms | 118.26 ms | 1.295× [1.289, 1.301] |
| 6 | 893.00 ms | 151.77 ms | 117.14 ms | 1.296× [1.292, 1.302] |
| 20 | 899.69 ms | 152.99 ms | 118.07 ms | 1.296× [1.290, 1.300] |

Replay won all 90 pairs. A second 30-pair run on scene 12 measured 1.298×.
The first call on scene 12 took 74.9 s with replay and 33.0 s with the public tree.
Both trees succeeded on the same 196 of 288 PushT trials.
On task 82, seed 43, replay first succeeded at step 48 instead of 50. All other first-success
steps matched. Median position and angle errors agreed to four decimal places.

Eager FP32 scored 198/288 in a separate L4 run. Replay’s paired difference was
−0.69 points (95% interval −5.90 to +4.17), within the 7.5-point margin.
[Reproduce the comparison](../../README.md#optional-tree-replay).

## Mixed precision, December 14

PyTorch 2.8.0, CUDA 12.8, one request, 300 candidates and 30 rounds.
Scene 12, seed 47, three warm-ups and 20 interleaved timings per planner.

| Planner | Median (ms) | p95 (ms) | vs compiled | Successes / 288 |
|---|---:|---:|---:|---:|
| Eager FP32 | 924.57 | 935.41 | 0.95× | 198 |
| Compiled FP32 | 877.42 | 890.45 | 1.00× | — |
| FP32 tree | 150.92 | 153.10 | 5.81× | 196 |
| BF16 tree | 65.67 | 68.58 | 13.36× | 200 |
| BF16 with conditioning reuse and merged projections | 55.50 | 58.56 | 15.81× | 206 |

Across scenes 12, 6 and 20, the combined planner ran 2.64–2.72× faster than the FP32 tree and 1.17–1.19× faster than the BF16 tree. Both BF16 planners replay the encoder. The combined planner took 70.9 s on its first call versus 24.7 s for the FP32 tree. Its warm median corresponds to 18.0 sequential requests/s.

On 96 episodes with three seeds each, the combined planner gained 35 successes and lost 27 against eager FP32. The paired 95% interval was −2.78 to +8.33 percentage points, above the −7.5 point lower limit. A second L4 instance scored 202/288. We evaluated the compiled baseline for timing only.

During the first December 14 job, including setup and tests, Cloud Monitoring sampled peaks of 100% GPU utilization and 1.28 GiB GPU memory.
