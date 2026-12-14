# PushT on NVIDIA L4

December 14, 2026. PyTorch 2.8.0, CUDA 12.8, one request, 300 candidates and 30 rounds.
Scene 12, seed 47, three warm-ups and 20 interleaved timings per planner. [Run the comparison](../../README.md#optional-bf16-comparison).

| Planner | Median (ms) | p95 (ms) | vs compiled | Successes / 288 |
|---|---:|---:|---:|---:|
| Eager FP32 | 924.57 | 935.41 | 0.95× | 198 |
| Compiled FP32 | 877.42 | 890.45 | 1.00× | — |
| FP32 tree | 150.92 | 153.10 | 5.81× | 196 |
| BF16 tree | 65.67 | 68.58 | 13.36× | 200 |
| BF16 with conditioning reuse and merged projections | 55.50 | 58.56 | 15.81× | 206 |

Across scenes 12, 6 and 20, the combined planner ran 2.64–2.72× faster than the FP32 tree and 1.17–1.19× faster than the BF16 tree. Both BF16 planners replay the encoder. The combined planner took 70.9 s on its first call versus 24.7 s for the FP32 tree. Its warm median corresponds to 18.0 sequential requests/s.

On 96 episodes with three seeds each, the combined planner gained 35 successes and lost 27 against eager FP32. The paired 95% interval was −2.78 to +8.33 percentage points, above the −7.5 point lower limit. A second L4 instance scored 202/288. We evaluated the compiled baseline for timing only.

Across the first job, including setup and tests, Cloud Monitoring sampled peaks of 100% GPU utilization and 1.28 GiB GPU memory.
