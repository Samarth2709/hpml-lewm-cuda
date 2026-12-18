# Independent L4 re-runs (11 December 2026)

We re-ran the main results on two fresh NVIDIA L4 machines, called N and I in the data files. This checks that the speedups hold on hardware we did not tune on.

## Strict FP32 results

| Planner | Time per call | Task successes (of 288) |
| --- | ---: | ---: |
| Compiled baseline (flat search) | 901.1 ms | 198 |
| Same search on our CUDA path | 354.1 ms | 198, every outcome matched |
| Fastest tree planner | 93.1 ms | 196 |

- At batch 8, all eight plans matched single calls on both L4s.
- At batch 16, two plans differed from single calls by more than the tolerance.

## BF16 planner

We applied two of the FP32 changes to the BF16 planner: conditioning computed once (I01) and merged window matrix multiplies (I04). Both planners use 30 rounds.

| L4 | Scene 12 median, before and after | Successes of 288, before and after |
| --- | --- | --- |
| N | 65.9 ms to 56.7 ms | 198 to 205 |
| I | 65.2 ms to 56.4 ms | 199 to 200 |

- Median and p95 latency dropped on all three test scenes on both machines.
- Both runs passed the quality check: no more than 7.5 points below the BF16 planner it replaced. Some single episodes changed outcome.
- The first call took 1.9 to 67.4 s longer with the change, because there is more to compile.
- All six scene comparisons with intervals: [bf16_two_launches.json](bf16_two_launches.json)

## Verify

From the repository root, with NumPy installed:

```bash
python scripts/verify_tuning_results.py
python tools/audit_fresh_l4.py
```

Both scripts read [measurements.zip](measurements.zip) directly. It holds the 21 original JSON files used by the report tables and the dashboard. The strict baseline for machine N is in [eval96_final.json](../aws_tuning/2026-12-02_quality_288_episodes/eval96_final.json).

## Related results

- Intel Arc BF16 work: [graph replay](../bf16_graph_2026_12_13/) and [fused kernels](../bf16_xpu_fused_2026_12_13/)
