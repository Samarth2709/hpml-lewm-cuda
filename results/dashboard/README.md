# TreeCEM results dashboard

**Live dashboard:** [https://samarth2709.github.io/treecem/](https://samarth2709.github.io/treecem/)

Open [`index.html`](index.html) in a browser for the full page. The same numbers are below.
Rebuild it with `python src/build_dashboard.py` from the repository root.

| Result | Detail |
| --- | --- |
| 9.7× faster | One call: 901 ms to 93 ms |
| 12.1× more calls/s | Batch of 8: 1.12 to 13.55 calls per second |
| 12× less energy | 62.9 J to 5.2 J per call |
| 196 vs 198 | Task successes out of 288, final vs baseline |

## 1. Run setup

Every run uses these settings.

| Setting | Value |
| --- | --- |
| Model | Pretrained LeWorldModel for PushT (quentinll/lewm-pusht), weights unchanged |
| Task | Plan robot pushing actions from two images (current view and goal) |
| Search | Cross-entropy method, 300 plans per round, 30 rounds, 5 steps ahead, keep best 30 |
| Test set | 96 fixed start states, 3 seeds each, 288 episodes |
| GPU | NVIDIA L4 24 GB, 72 W power limit |
| Software | PyTorch 2.8.0, CUDA 12.8, Python 3.11 |
| Precision | FP32 with TF32 off, unless a row says BF16 |
| Baseline | Original planner compiled with torch.compile, FP32, 901 ms per call. All speedups use it. The eager (not compiled) planner, about 925 ms, is the reference only in the precision tests. |
| Timing | Whole call: images to GPU, full search, plan back to CPU. Warm-up calls first, then the median. |

## 2. Runs

Each row is one configuration measured on the same L4. The tag column marks baseline and optimized runs. Speedup compares each row with the baseline of the same kind. Timed calls are in shuffled order after the warm-up calls. The search tree changes which plans the planner tries, so the task success section checks those versions.

| Run | Tag | Precision | Workload | Scenes | Warm-up calls | Timed calls | Result (median) | Speedup | 95% interval of speedup | Same plans as baseline | Name in code | Data |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Compiled baseline | baseline | FP32 | One call | 12, 20 | 2 | 20 | 901.1 ms | 1.0× |  | yes | `baseline_compiled` | [raw data](../../results/independent_2026_12_11/measurements.zip) |
| Cached + CUDA Graph | optimized | FP32 | One call | 12, 20 | 2 | 20 | 354.1 ms | 2.5× | 2.52× to 2.56× | yes | `optimized_cuda` | [raw data](../../results/independent_2026_12_11/measurements.zip) |
| Search tree | optimized | FP32 | One call | 12, 20 | 2 | 20 | 154.8 ms | 5.8× | 5.78× to 5.85× | no | `optimized_tree_cuda` | [raw data](../../results/independent_2026_12_11/measurements.zip) |
| Final, one call | optimized | FP32 | One call | 12, 20 | 2 | 20 | 93.1 ms | 9.7× | 9.34× to 9.78× | no | `fp32_best_latency` | [raw data](../../results/independent_2026_12_11/measurements.zip) |
| Compiled baseline, batch | baseline | FP32 | Batch of 8 | 12 | 2 | 8 | 1.12 calls/s | 1.0× |  | yes | `baseline_compiled_batched` | [raw data](../../results/independent_2026_12_11/measurements.zip) |
| Final, batch | optimized | FP32 | Batch of 8 | 12 | 2 | 8 | 13.55 calls/s | 12.1× | 12.07× to 12.15× | no | `fp32_best_throughput` | [raw data](../../results/independent_2026_12_11/measurements.zip) |
| BF16 search tree | baseline | BF16 | One call | 12 | 3 | 25 | 65.9 ms | 1.0× |  | no | `optimized_tree_bf16_safe` | [raw data](../../results/independent_2026_12_11/measurements.zip) |
| BF16 search tree, optimized | optimized | BF16 | One call | 12 | 3 | 25 | 56.7 ms | 1.16× | 1.16× to 1.17× | no | `optimized_tree_bf16_safe_hoist_merge` | [raw data](../../results/independent_2026_12_11/measurements.zip) |

## 3. All planners in one run (Dec 16)

One process timed these planners together on one L4 on December 16 (scene 12, 30 shuffled sets). It uses the short planner in the repository root. The <a href="matched_l4.md">notes</a> have the commands, the other two scenes and the task results.

| Planner | Median | 95th percentile | Against compiled baseline | Against search tree | First call | Name in code |
| --- | --- | --- | --- | --- | --- | --- |
| Eager baseline | 911.8 ms | 929.1 ms | 0.96× | 0.16× | 1 s | `baseline` |
| Compiled baseline | 877.8 ms | 891.3 ms | 1.00× | 0.17× | 88 s | `baseline_compiled` |
| Search tree | 149.7 ms | 152.5 ms | 5.86× | 1.00× | 136 s | `optimized_tree_cuda` |
| Search tree with shared work, FP32 | 115.3 ms | 117.1 ms | 7.61× | 1.30× | 206 s | `optimized_tree_fp32_replay` |
| BF16 search tree, optimized | 56.3 ms | 58.4 ms | 15.58× | 2.66× | 213 s | `optimized_tree_bf16_safe_hoist_merge` |

## 4. Latency of one planning call

Lower is better. The final version is 9.7× faster than the compiled baseline.

![Latency of one planning call](latency.svg)

## 5. Latency after each change

This project only speeds up inference, so there are no training or validation curves. This chart shows the same idea for our work: latency after each change we kept, measured again on one L4. Each row includes the changes above it.

![Latency after each change](steps.svg)

| Step | Median | 95th percentile |
| --- | --- | --- |
| Search tree | 153.2 ms | 154.6 ms |
| + shared conditioning | 135.7 ms | 137.4 ms |
| + graphed image encoder | 127.6 ms | 129.2 ms |
| + merged window products | 118.0 ms | 119.1 ms |
| + tuned matrix kernels | 97.8 ms | 100.2 ms |
| + 27 MB of weights pinned in L2 | 93.0 ms | 94.6 ms |

## 6. Where the GPU time goes

From Nsight Systems traces of one planning call. In the baseline, one attention kernel took 60% of the time because every round recomputed the same early steps for all 300 plans. The search tree removed that repeated work. The rest is thousands of small matrix multiplies, which became the target of the later changes.

![Where the GPU time goes](profile.svg)

| Version | GPU time per call | Kernels per call | Average kernel | GPU idle | Data |
| --- | --- | --- | --- | --- | --- |
| Compiled baseline | 846.4 ms | 6,047 | 67.3 µs | 0.4% | [raw data](../../results/profiles/before_baseline_and_tree/bottleneck_table.json) |
| Search tree | 132.7 ms | 5,480 | 7.6 µs | 2.3% | [raw data](../../results/profiles/before_baseline_and_tree/bottleneck_table.json) |
| Final, one call | 83.3 ms | 3,706 | 10.9 µs | 1.3% | [raw data](../../results/profiles/after_final_latency/bottleneck_table.json) |

## 7. Top five kernels

The five kernels with the most GPU time in one planning call, before and after, from the Nsight Systems kernel summary. Before, one attention kernel (fmha) took 60% of the time. After, the time is spread over many small matrix multiplies, including our own narrow kernels.

| Version | Kernel | Runs per planning call | Average time | Total per call | Share of GPU time |
| --- | --- | --- | --- | --- | --- |
| Compiled baseline | `fmha_cutlassF_f32_aligned_64x64_rf_sm80` | 924 | 549.4 µs | 507.6 ms | 60% |
| Compiled baseline | `ampere_sgemm_128x32_tn` | 2,072 | 59.1 µs | 122.5 ms | 14% |
| Compiled baseline | `ampere_sgemm_64x64_tn` | 1,650 | 53.8 µs | 88.7 ms | 10% |
| Compiled baseline | `ampere_sgemm_128x64_tn` | 750 | 93.5 µs | 70.1 ms | 8% |
| Compiled baseline | `ampere_sgemm_32x128_tn` | 390 | 23.5 µs | 9.2 ms | 1% |
| Final, one call | `ampere_sgemm_128x64_tn` | 522 | 36.3 µs | 19.0 ms | 23% |
| Final, one call | `ampere_sgemm_64x64_tn` | 390 | 28.9 µs | 11.3 ms | 14% |
| Final, one call | `narrow_linear_async_kernel (our kernel)` | 660 | 11.2 µs | 7.4 ms | 9% |
| Final, one call | `ampere_sgemm_128x128_tn` | 90 | 62.2 µs | 5.6 ms | 7% |
| Final, one call | `narrow_linear_kernel (our kernel)` | 540 | 9.3 µs | 5.0 ms | 6% |

## 8. Roofline

From Nsight Compute on one round of the search tree (548 kernels). The line shows the most the L4 can do: 300 GB/s from memory and 30.3 TFLOP/s in FP32. Every kernel type reaches only about half of the memory limit and a small part of the compute limit. The kernels are short (about 9 µs) and fill only about a quarter of the GPU, so fixed costs per kernel hold them back. This is why the later changes tuned each small matrix multiply and kept weights in L2. Nsight Compute times each kernel alone, so treat the rates as approximate. We have no such counters for the final version.

![Roofline](roofline.svg)

| Kernel type | Kernels | TFLOP/s | DRAM GB/s | FLOPs per byte | SM busy | Occupancy |
| --- | --- | --- | --- | --- | --- | --- |
| Norm | 113 | 0.17 | 139 | 1.2 | 8% | 24% |
| Elementwise | 151 | 0.41 | 155 | 2.6 | 9% | 30% |
| Matrix multiply | 282 | 4.78 | 134 | 35.7 | 32% | 27% |
| Whole round | 548 | 3.60 | 137 | 26.2 | 25% | 27% |

## 9. Throughput by batch size

Higher is better. We ran batches of 8 and 16 planning calls at once. Batch size is in brackets.

![Throughput by batch size](sweep.svg)

## 10. GPU system metrics

Measured with nvidia-smi about ten times a second while each version ran nonstop with batches of 8. The chart shows GPU utilization and board power over time in the December 2 run (<a href="../../results/aws_tuning/2026-12-02_step_T29_final_throughput">raw samples</a>). The GPU is fully busy at about the same power in both cases. The optimized version does about 12 times more work in that time, so energy per call drops. The table has the averages from the December 11 run.

![GPU system metrics](system.svg)

| Metric | Compiled baseline, batch | Final, batch |
| --- | --- | --- |
| Calls per second | 1.11 | 13.60 |
| GPU utilization (mean) | 96% | 99% |
| GPU memory, peak allocated | 531 MiB | 505 MiB |
| Board power (mean) | 70 W | 71 W |
| Energy per call | 62.9 J | 5.2 J |

## 11. Task success

Speed only counts if the robot still solves the task. Each version ran the same 288 PushT episodes. We set the rule before testing: the 95% interval of the difference must stay above -7.5 points. Letters name separate L4 machines, as in the report.

| Version | L4 | Baseline successes | Optimized successes | Difference (points) | 95% interval | Within margin |
| --- | --- | --- | --- | --- | --- | --- |
| Cached + CUDA Graph | B | 198 (Eager baseline) | 198 | +0.0 | +0.0 to +0.0 | yes |
| Final, one call | B | 198 (Eager baseline) | 196 | -0.7 | -5.9 to +4.2 | yes |
| Final, one call | D | 198 (Eager baseline) | 196 | -0.7 | -5.9 to +4.2 | yes |
| Final, batch of 16 | D | 198 (Eager baseline) | 196 | -0.7 | -5.9 to +4.2 | yes |
| BF16 search tree, optimized | N | 198 (BF16 search tree) | 205 | +2.4 | -0.7 to +5.9 | yes |
| BF16 search tree, optimized | I | 199 (BF16 search tree) | 200 | +0.3 | -2.8 to +3.5 | yes |

## 12. Speed and task success together

Lower precision and fewer search rounds make a call faster, but the robot may solve fewer episodes. Each point is one version. Further left is faster. Higher is better. Filled points kept task success within the margin (the 95% interval of the change stays above -7.5 points). Hollow points failed it. Points are from L4 E, except the final FP32 version, which is from L4 B. TF32, FP16 and 20 rounds lost too many episodes. BF16 with 30 rounds kept task success. The table timings come from a separate one-scene run, so they differ a little from the runs table.

![Speed and task success together](tradeoff.svg)

| Version | Rounds | Median latency | Successes on L4 A | Successes on L4 E |
| --- | --- | --- | --- | --- |
| Eager baseline | 30 | 924.8 ms | 198/288 reference | 198/288 reference |
| Search tree, FP32 | 30 | 143.9 ms | not tested | not tested |
| Search tree, TF32 | 30 | 93.9 ms | not tested | 190/288 fail |
| Search tree, FP16 | 30 | 65.5 ms | 193/288 fail | 192/288 fail |
| BF16 search tree | 30 | 70.2 ms | not tested | 200/288 pass |
| BF16 search tree, 20 rounds | 20 | 48.9 ms | 198/288 pass | 193/288 fail |

## 13. Other hardware

Smaller checks that the main ideas carry over to other GPUs. These use one scene and are not part of the headline results.

| GPU | Precision | Before | Time | After | Time | Speedup | Data |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NVIDIA RTX 3060 | FP32 | Eager baseline | 1,687 ms | Search tree with CUDA Graph | 273 ms | 6.2× | [raw data](../../results/other_gpus/rtx3060/bench_rtx3060_cuda.json) |
| Apple M3 Pro | FP32 | Eager baseline | 1,608 ms | Search tree | 500 ms | 3.2× | [raw data](../../results/other_gpus/m3_pro/bench_m3pro_mps.json) |
| Intel Arc 140V | BF16 | BF16 search tree, optimized | 2,422 ms | Same, whole call replayed as one graph | 474 ms | 5.1× | [raw data](../../results/bf16_graph_2026_12_13/arc_summary.json) |

## 14. Optimization history

Every change we tried on the NVIDIA L4, counted from [`docs/optimization-history.md`](../../docs/optimization-history.md), which has the full table. I steps speed up one planning call. T steps speed up batches of calls. Outcome comes from the first word of the Kept? column.

| Track | Tried | Kept | Not kept | Other |
| --- | --- | --- | --- | --- |
| Latency (I steps) | 61 | 17 | 42 | 2 |
| Throughput (T steps) | 31 | 12 | 18 | 1 |
| All | 92 | 29 | 60 | 3 |

## 15. FPGA predictor RTL study (simulated and synthesized)

A side study: the LeWorldModel predictor written as Verilog for the AMD Virtex UltraScale+ HBM VU47P (AWS F2). Version 1 is a flat engine. Version 2 splits the multiply lanes from a small elementwise unit, uses the shared-prefix search tree, keeps 8-bit weights on chip and can pack two candidates into one DSP48E2. Even the fastest projection (0.328 s per search at 300 MHz) is 3.5× slower than one 94 ms FP32 planning call on the L4.

> **Honest claim boundary.** Cycle counts and arithmetic were checked bit for bit and cycle for cycle against the reference model in Verilator simulation. LUT, DSP48E2, flip-flop and block RAM counts come from Yosys 0.71 `synth_xilinx -family xcup` synthesis for Xilinx UltraScale+ (the v1 column is from the earlier Yosys 0.33 run). There was no Vivado place and route, no timing analysis, no bitstream and no run on a physical FPGA board. The 250 and 300 MHz clocks are assumptions. The energy figures count operations with 45 nm per-operation costs (Horowitz, ISSCC 2014). They are not measurements and cannot be compared with the measured L4 energy.

| Metric | v1 flat (L=16, W=10) | v2 W8A16 (L=16, EW=2) | v2 W8A9 dual MAC (L=16, EW=2) | v2 W8A9 dual MAC (L=64, EW=4) |
| --- | --- | --- | --- | --- |
| Marginal LUTs per candidate | 16,204 | 3,990 (4.06× fewer than v1) | 4,488.5 (3.61× fewer than v1) | 13,518.5 (at 4× the lanes of v1) |
| Marginal DSP48E2 per candidate | 53 | 24 (2.21× fewer than v1) | 16 (3.31× fewer than v1) | 42 (at 4× the lanes of v1) |
| Candidates per pass on the VU47P (88% shell) | 70 (LUTs allow 70, DSPs 149) | 287 (LUTs allow 287, DSPs 330, memory 324) | 254 (LUTs allow 255, DSPs 496, memory 324) | 84 (LUTs allow 84, DSPs 189, memory 324) |
| MACs per 30-round search | 1.513 T (flat: 300 plans × 30 rounds × 5 steps) | 247.8 B (shared-prefix tree 30/30/60/60/300, 6.1× fewer) | 247.8 B (shared-prefix tree 30/30/60/60/300, 6.1× fewer) | 247.8 B (shared-prefix tree 30/30/60/60/300, 6.1× fewer) |
| Weight storage | 117.1 Mbit (streamed from external memory) | 93.6 Mbit (on-chip UltraRAM) | 93.6 Mbit (on-chip UltraRAM) | 93.6 Mbit (on-chip UltraRAM) |
| Projected search time at 250 MHz (assumed clock) | 2.45 s | 1.178 s (2.08× faster than v1) | 1.161 s (2.11× faster than v1) | 0.394 s (6.22× faster than v1) |
| Projected search time at 300 MHz (assumed clock) | 2.04 s (21.6× slower than the 94 ms L4 FP32 call) | 0.982 s (10.4× slower than the 94 ms L4 FP32 call) | 0.968 s (10.3× slower than the 94 ms L4 FP32 call) | 0.328 s (3.5× slower than the 94 ms L4 FP32 call) |
| Horowitz energy estimate per search | 120.6 J (92.6% from the weight stream in DRAM) | 0.584 J (206× less than v1) | 0.361 J (334× less than v1) | 0.361 J (334× less than v1) |
| Simulation checks | 60 of 60 regression runs (43 of 43 mutants caught) | 15 of 15 regression cases (18 of 18 mutants caught, shared v2 suite) | 15 of 15 regression cases (18 of 18 mutants caught, shared v2 suite) | 15 of 15 regression cases (18 of 18 mutants caught, shared v2 suite) |

The energy JSON records one value for the W8A9 dual-MAC design, so the table shows it for both lane counts, as the experiment README does.

Details: [v1 README](../../experiments/fpga_2026_11_14/README.md) and [v2 README](../../experiments/fpga_2026_12_v2/README.md). Data: [step6_f2_synth_only_L16W10.json](../../experiments/fpga_2026_11_14/results/step6_f2_synth_only_L16W10.json), [step1_kernel.json](../../experiments/fpga_2026_11_14/results/step1_kernel.json), [step3_f2_budget_W10.json](../../experiments/fpga_2026_11_14/results/step3_f2_budget_W10.json), [step8_energy_L16W10.json](../../experiments/fpga_2026_11_14/results/step8_energy_L16W10.json), [step5_regression_W10.json](../../experiments/fpga_2026_11_14/results/step5_regression_W10.json), [step5_mutation.json](../../experiments/fpga_2026_11_14/results/step5_mutation.json), [step6_f2_synth_v2.json](../../experiments/fpga_2026_12_v2/results/step6_f2_synth_v2.json), [step1_kernel_v2.json](../../experiments/fpga_2026_12_v2/results/step1_kernel_v2.json), [step3_f2_budget_v2.json](../../experiments/fpga_2026_12_v2/results/step3_f2_budget_v2.json), [step8_energy_v2.json](../../experiments/fpga_2026_12_v2/results/step8_energy_v2.json), [step5_regression_v2.json](../../experiments/fpga_2026_12_v2/results/step5_regression_v2.json), [step5_mutation_v2.json](../../experiments/fpga_2026_12_v2/results/step5_mutation_v2.json).
