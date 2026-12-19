# All planners in one run on one NVIDIA L4

These are the notes for the December 16 comparison. The [dashboard](README.md) has all other results.

One process timed the planners together on one L4 with the short planner in the repository root. Each scene used seed 47, 3 warm-up calls and 30 timed calls per planner in shuffled order. The software was PyTorch 2.8.0 with CUDA 12.8, FP32 with TF32 off.

![Speedup over the compiled FP32 baseline, scene 12](matched_l4.png)

| Scene 12 | Median | 95th percentile | Against compiled baseline | Against search tree | First call |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compiled baseline, FP32 | 877.76 ms | 891.28 ms | 1.00× | 0.17× | 88.0 s |
| Search tree, FP32 | 149.69 ms | 152.49 ms | 5.86× | 1.00× | 135.8 s |
| Search tree with shared work, FP32 | 115.32 ms | 117.09 ms | 7.61× | 1.30× | 206.3 s |
| Search tree with shared work, BF16 | 56.34 ms | 58.37 ms | 15.58× | 2.66× | 213.2 s |

- The 95% interval for the BF16 speedup over the compiled baseline is 15.30× to 15.73×.
- On scenes 6 and 20 the BF16 speedup is 15.43× and 15.47×. [`matched_l4.csv`](matched_l4.csv) has all three scenes and the eager baseline.
- The first call includes compilation and graph capture. It is one measurement and is not part of the median.
- The BF16 planner needs 77 s more than the search tree on its first call and saves 93 ms on each later call. It is ahead after about 830 calls.

## Task success

Each planner ran 288 PushT episodes (96 start positions, 3 seeds each).

| Planner | Successes | Against eager baseline (95% interval) |
| --- | ---: | --- |
| Eager baseline, FP32 | 198 | |
| Search tree, FP32 | 196 | |
| Search tree with shared work, FP32 | 196 | −5.90 to +4.17 points |
| Search tree with shared work, BF16 | 200 | −4.51 to +5.56 points |

- Both intervals stay above the −7.5 point limit that we set before the test.
- The two FP32 trees solved the same 196 episodes.
- The BF16 planner gained 15 episodes and lost 11 against the FP32 search tree.

## Check the numbers

Run `python scripts/verify_report.py` from the repository root with NumPy installed. It reads [`measurements.zip`](measurements.zip).

- `matched.json` has the 450 timings (5 planners, 3 scenes, 30 timed calls) and GPU snapshots from before and after the run.
- `quality.json` and `eager.json` have the outcome of each episode. The eager baseline ran in a separate job.
- `nvtx.csv` is an earlier Nsight Systems profile of the compiled baseline. The search used 846.4 ms of 861.0 ms per call.

## Separate L4 runs in the report

[`supplemental_l4.zip`](supplemental_l4.zip) contains timing samples, planner order, settings and GPU snapshots from development builds based on `98d2512`. These runs used their own controls.

- December 14, `bf16-a` and `bf16-b`. The BF16 variant solved 206 and 202 of 288 trials on two L4s. The archive includes the paired outcomes. Run B also timed the same search with and without encoder replay.
- December 16, `fp32` and `fp32-repeat`. Replay reduced median latency by 22.8% on each of three scenes. A separate process repeated scene 12.

## Run it on a GPU

```bash
python experiments.py benchmark --device cuda --scenes 12 6 20 --seed 47 --warmups 3 --repeats 30 \
    --configs baseline baseline_compiled optimized_tree_cuda optimized_tree_fp32_replay optimized_tree_bf16_safe_hoist_merge \
    --output runs/comparison/benchmark.json
python experiments.py evaluate --device cuda --set eval96 \
    --policies baseline optimized_tree_cuda optimized_tree_fp32_replay optimized_tree_bf16_safe_hoist_merge \
    --output runs/comparison/eval96.json
```

We measured at commit [6420bf9](../../../../commit/6420bf9).
