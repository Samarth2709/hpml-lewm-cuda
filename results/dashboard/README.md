# TreeCEM results

HPML Fall 2026, Team 25. Faster robot planning with a learned world model on one NVIDIA L4. [Open the live page](https://samarth2709.github.io/treecem/) · [Technical blog post](https://samarthkumbla.com/worldmodel).

December 16 comparison on scene 12: BF16 replay took 56.34 ms, 15.58× faster than compiled FP32 in the same run. [Timings and task success](matched_l4.md)

## Results

|  | Baseline | TreeCEM | Change |
| --- | --- | --- | --- |
| Latency, one call | 901 ms | 93 ms | 9.7× faster |
| Throughput, batch of 8 | 1.12 calls/s | 13.55 calls/s | 12.1× more |
| Energy per call, batch of 8 | 62.9 J | 5.2 J | 12× less |
| Episodes solved, of 288 | 198 | 196 | -0.7 points |

## Setup

| Setting | Value |
| --- | --- |
| Model | Pretrained LeWorldModel for PushT. We did not change the weights. |
| Search | CEM: 300 plans, 5 steps, 30 rounds. Keep the best 30 plans. |
| Hardware | One NVIDIA L4, 24 GB |
| Software | PyTorch 2.8, CUDA 12.8 |
| Baseline | Original planner with `torch.compile`, FP32 |
| Timing | Median of the timed calls, after 2 or 3 warm-up calls |

## Runs

The speedup compares each run with the first run of its group: one call, batch of 8, or BF16.

| Run | Tag | Name in code | Precision | Workload | Timed calls | Median | Speedup | 95% interval | Same plans as baseline | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | baseline | `baseline_compiled` | FP32 | 1 call | 20 | 901.1 ms | 1.0× |  | yes | [data](../../results/independent_2026_12_11/measurements.zip) |
| Attention fixes + CUDA Graph | optimized | `optimized_cuda` | FP32 | 1 call | 20 | 354.1 ms | 2.5× | 2.52 to 2.56 | yes | [data](../../results/independent_2026_12_11/measurements.zip) |
| Search tree | optimized | `optimized_tree_cuda` | FP32 | 1 call | 20 | 154.8 ms | 5.8× | 5.78 to 5.85 | no | [data](../../results/independent_2026_12_11/measurements.zip) |
| Final | optimized | `fp32_best_latency` | FP32 | 1 call | 20 | 93.1 ms | 9.7× | 9.34 to 9.78 | no | [data](../../results/independent_2026_12_11/measurements.zip) |
| Baseline | baseline | `baseline_compiled_batched` | FP32 | Batch of 8 | 8 | 1.12 calls/s | 1.0× |  | yes | [data](../../results/independent_2026_12_11/measurements.zip) |
| Final | optimized | `fp32_best_throughput` | FP32 | Batch of 8 | 8 | 13.55 calls/s | 12.1× | 12.07 to 12.15 | no | [data](../../results/independent_2026_12_11/measurements.zip) |
| Search tree | baseline | `optimized_tree_bf16_safe` | BF16 | 1 call | 25 | 65.9 ms | 1.0× |  | no | [data](../../results/independent_2026_12_11/measurements.zip) |
| Final BF16 | optimized | `optimized_tree_bf16_safe_hoist_merge` | BF16 | 1 call | 25 | 56.7 ms | 1.16× | 1.16 to 1.17 | no | [data](../../results/independent_2026_12_11/measurements.zip) |

## Latency

Each bar includes the changes before it. The shared work and custom kernel bars come from a separate run on the same type of GPU.

![Latency chart](latency.svg)

## Profile

We used Nsight Systems. One attention kernel took 60% of the baseline GPU time. In the final planner, matrix multiplies take 87%.

![Profile chart](profile.svg)

| Version | GPU time | Kernels per call | GPU idle | Source |
| --- | --- | --- | --- | --- |
| Baseline | 846 ms | 12,094 | 0.4% | [data](../../results/profiles/before_baseline_and_tree/bottleneck_table.json) |
| Search tree | 133 ms | 16,441 | 2.3% | [data](../../results/profiles/before_baseline_and_tree/bottleneck_table.json) |
| Final | 83 ms | 7,411 | 1.3% | [data](../../results/profiles/after_final_latency/bottleneck_table.json) |

| Version | Top five kernels | Runs per call | Average time | Total | Share of GPU time |
| --- | --- | --- | --- | --- | --- |
| Baseline | `fmha_cutlassF_f32_aligned_64x64_rf_sm80` | 924 | 549 µs | 507.6 ms | 60% |
| Baseline | `ampere_sgemm_128x32_tn` | 2,072 | 59 µs | 122.5 ms | 14% |
| Baseline | `ampere_sgemm_64x64_tn` | 1,650 | 54 µs | 88.7 ms | 10% |
| Baseline | `ampere_sgemm_128x64_tn` | 750 | 93 µs | 70.1 ms | 8% |
| Baseline | `ampere_sgemm_32x128_tn` | 390 | 23 µs | 9.2 ms | 1% |
| Final | `ampere_sgemm_128x64_tn` | 522 | 36 µs | 19.0 ms | 23% |
| Final | `ampere_sgemm_64x64_tn` | 390 | 29 µs | 11.3 ms | 14% |
| Final | `narrow_linear_async_kernel` (our kernel) | 660 | 11 µs | 7.4 ms | 9% |
| Final | `ampere_sgemm_128x128_tn` | 90 | 62 µs | 5.6 ms | 7% |
| Final | `narrow_linear_kernel` (our kernel) | 540 | 9 µs | 5.0 ms | 6% |

## Roofline

We used Nsight Compute on the search tree. The kernels are too small to fill the GPU. Matrix multiplies reach 16% of peak compute.

![Roofline chart](roofline.svg)

## Throughput and energy

GPU utilization and power are almost the same for the two planners. TreeCEM completes about 12 times more calls in that time.

![Throughput and energy chart](throughput.svg)

![Throughput and energy chart](system.svg)

| Batch of 8 | Baseline | TreeCEM |
| --- | --- | --- |
| GPU utilization (mean) | 96% | 99% |
| GPU memory (peak) | 531 MiB | 505 MiB |
| Board power (mean) | 70 W | 71 W |

## Task success

Each version ran the same 288 PushT episodes. To pass, the 95% interval of the difference must stay above -7.5 points. We set this limit before the test.

| Version | Reference solved | Version solved | Difference (points) | 95% interval | Pass |
| --- | --- | --- | --- | --- | --- |
| Attention fixes + CUDA Graph | 198 | 198 | +0.0 | +0.0 to +0.0 | yes |
| Final, one call | 198 | 196 | -0.7 | -5.9 to +4.2 | yes |
| Final, batch of 16 | 198 | 196 | -0.7 | -5.9 to +4.2 | yes |
| Final BF16, first L4 (against the BF16 search tree) | 198 | 205 | +2.4 | -0.7 to +5.9 | yes |
| Final BF16, second L4 (against the BF16 search tree) | 199 | 200 | +0.3 | -2.8 to +3.5 | yes |

## Lower precision

Episodes solved, of 288, on two L4 machines. The FP32 baseline solved 198.

| Version | Latency | First L4 | Second L4 |
| --- | --- | --- | --- |
| Search tree, TF32 | 94 ms | not tested | 190, fail |
| Search tree, FP16 | 65 ms | 193, fail | 192, fail |
| BF16 search tree | 70 ms | not tested | 200, pass |
| BF16 search tree, 20 rounds | 49 ms | 198, pass | 193, fail |

## Optimization history

Result is the speed against the best version at that time. I steps are for one call. T steps are for batches. This page shows the changes we kept and 15 examples that we did not keep. The <a href="../../docs/optimization-history.md">full list</a> has every change.

| Step | Kept | Result |
| --- | --- | --- |
| I01 | Compute action conditioning once per unique action block, as one matrix multiply per round | 1.12x |
| I02 | Batch, compile and CUDA-graph the image encoder | 1.04x |
| I04 | Merge parent and child rows into one matrix multiply per layer at depth 4 | 1.09x |
| I08 | Pick the fastest cuBLASLt algorithm for each matrix shape | 1.01x |
| I16 | Triton short attention that reads K and V in parts, with no concatenation | 1.05x |
| I17 | Write the merged attention output in place and feed strided rows to cuBLASLt | 1.01x |
| I18 | Search every cuBLASLt algorithm and setting, not only the default list | 1.01x |
| I20 | Skip the Q projection and attention at depth 0 (one key, so the output equals V) | 1.01x |
| I21 | One flat `index_select` per window step | 1.004x |
| I26 | Tuned cuBLASLt partial sums over K slices, summed inside the next kernel | 1.03x |
| I27 | Custom kernels for each small shape (64 rows or fewer), with fused exact GELU | 1.02x |
| I28 | Per-side partial sums inside the depth-4 merged step, plus I24 and I25 | 1.02x |
| I30 | Custom kernels up to 192 rows; tuned encoder linear layers | 1.01x |
| I32 | One merged 420-row residual stream through depth 4 | 1.01x |
| I35 | Pipelined versions of the custom kernels with `cp.async` (3-4 stages) | 1.01x |
| I42 | Tune the slowest matrix multiplies inside a full round | 1.003x |
| I45 | Pin the first-used depth-0 weights (27 MiB) in L2 | 1.04x |
| T05+T02 | Use I16 and I17 in batched mode, with T02 groups | 1.13x at batch 8, 1.15x at batch 16 |
| T08 | Save the cuBLASLt choices to a file and reuse them | Tooling |
| T09 | Add CUTLASS kernels as candidates | 1.02-1.03x |
| T11 | Share depth-3 slot rows across the batch | 1.02-1.03x |
| T13 | Stack T09, T11 and I20-I22 | 1.03x at batch 8, 1.06x at batch 16 (13.2-13.3 calls/s) |
| T14 | One config for every batch size, with the graphed encoder | 1.04x at batch 1, 1.00x at batch 4-16 |
| T16 | Use I26 and I27 in batched mode | 1.06x at batch 1, 1.00x at batch 8 and 16 |
| T17 | Add I24, I25, I28, I30 and I32 | 1.03x at batch 1, 1.00x at batch 8, 1.01x at batch 16 |
| T19 | Add I35 pipelined kernels and I38 window-ahead | 1.04x at batch 1, 1.00x at batch 16 |
| T24 | Pin the 27 MiB only for batch size 1 | 1.04x at batch 1, 1.00x at batch 8 and 16 |
| T27 | Stop grouping depth 3; group only depth 4 | 1.01x at batch 8, 1.03x at batch 16 |
| T29 | Run depth 4 in groups of 2 instead of 4 | 1.01x at batch 8 and 16 |

| Step | Not kept | Result | Reason |
| --- | --- | --- | --- |
| I03 | Fused Triton MLP kernel in FP32 | 0.68x | Slower than cuBLAS |
| I07 | One persistent CUDA kernel for depths 0 to 2 | 0.88x | Slower |
| I11 | New tree shape `late3` (30/30/30/60/300 nodes per depth) | 1.07x | Failed the 288-episode task check (5.2 points fewer successes) |
| I12 | Pin packed weights in L2 | 0.97x | L2 hit rate was already 93% |
| I13 | Run the 450-row conditioning on a second stream, next to depth 0 | 0.99x | Slower |
| I15 | Other tree shapes (l50b3, l60, l30x75, mix3) | 0.76-0.94x | All slower |
| I23 | Batched FP32 matrix multiply over K slices with a fused sum | 0.79x | Slower |
| I29 | Fuse attention into the output projection kernel | 1.00x | Each block repeated the attention work |
| I31 | Custom kernels for every matrix multiply up to 480 rows | 0.97x | Wins in isolation did not hold in the full call |
| I34 | Prefetch depth-0 weights into L2 on a side stream | 0.98x | The extra traffic cost more |
| I50 | Compute conditioning in two groups | 0.98-0.99x | Slower |
| T06 | Split the batch across two CUDA streams | 0.94-1.00x | Slower |
| T07 | Pick cuBLASLt algorithms under sustained load | 0.96-0.98x | Slower |
| T20 | Other group sizes at batch 32 | 0.85-0.98x | Slower |
| T26 | Tell L2 to drop dead data instead of writing it back to DRAM | 0.95-0.99x; DRAM writes did not drop | Slower |
