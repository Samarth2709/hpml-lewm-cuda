# Bottleneck table

Results directory: `/home/ubuntu/HPML-final-project/results/20261201T105951Z-g6_xlarge-cuda`

Inputs found: `nsys_optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms_as_rt1_p27_cuda_api_sum.csv`, `nsys_optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms_as_rt1_p27_cuda_gpu_kern_sum.csv`, `nsys_optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms_as_rt1_p27_cuda_gpu_trace.csv`, `nsys_optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms_as_rt1_p27_nvtx_pushpop_trace.csv`, `nsys_optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms_as_rt1_p27_nvtx_sum.csv`

## B3 request stages (components mode)

_profile_components.json not found._

## Kernel categories (nsys GPU trace)

### optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms_as_rt1_p27 (2 requests, from nvtx request ranges; NVTX ranges: yes)

| Category | Kernels/request | GPU ms/request | % of GPU time | Mean kernel µs | Classification |
|---|---|---|---|---|---|
| gemm | 5278.0 | 72.371 | 86.9 | 13.71 | mixed/low-utilization |
| short_attention | 0.0 | 0.000 | 0.0 | — | — |
| topk_sort | 60.0 | 0.425 | 0.5 | 7.08 | mixed/low-utilization |
| reduction_norm | 958.0 | 5.161 | 6.2 | 5.39 | mixed/low-utilization |
| pointwise | 523.0 | 1.829 | 2.2 | 3.50 | mixed/low-utilization |
| copy_memset | 40.0 | 0.133 | 0.2 | 3.32 | sync/transfer-bound |
| other | 750.0 | 3.407 | 4.1 | 4.54 | mixed/low-utilization |

Amdahl: top category `gemm` = 86.9% of GPU time; ceiling 7.61x if it cost nothing.

## Graph-replay gaps (nsys)

| Config | Scope | Ranges | Span ms | Kernel sum ms | Busy ms | Idle ms | Idle % | Kernels | Mean gap µs | Gaps > 5 µs % |
|---|---|---|---|---|---|---|---|---|---|---|
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms_as_rt1_p27 | search_replay | 2 | 82.364 | 81.280 | 81.279 | 1.086 | 1.3 | 7411 | 0.15 | 0.0 |

## One CEM round split into stages (stages mode)

_profile_stages.json not found._

## Top-15 kernels by GPU time

### optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms_as_rt1_p27 (ncu metrics: no)

| # | Kernel | Category | Calls/req | ms/req | % | Mean µs | DRAM % | SM % | Occupancy % | L2 hit % | DRAM GB/s | FP32 TFLOP/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ampere_sgemm_128x64_tn | gemm | 522.0 | 18.966 | 22.8 | 36.33 | — | — | — | — | — | — |
| 2 | ampere_sgemm_64x64_tn | gemm | 390.0 | 11.276 | 13.6 | 28.91 | — | — | — | — | — | — |
| 3 | void <unnamed>::narrow_linear_async_kernel<(int)64, (int)64, (int)3... | gemm | 660.0 | 7.401 | 8.9 | 11.21 | — | — | — | — | — | — |
| 4 | ampere_sgemm_128x128_tn | gemm | 90.0 | 5.599 | 6.7 | 62.21 | — | — | — | — | — | — |
| 5 | void <unnamed>::narrow_linear_kernel<(int)32, (int)16, (int)64, (in... | gemm | 540.0 | 5.019 | 6.0 | 9.30 | — | — | — | — | — | — |
| 6 | void <unnamed>::narrow_linear_async_kernel<(int)32, (int)64, (int)3... | gemm | 780.0 | 4.943 | 5.9 | 6.34 | — | — | — | — | — | — |
| 7 | void <unnamed>::narrow_linear_kernel<(int)64, (int)64, (int)32, (in... | gemm | 150.0 | 3.418 | 4.1 | 22.78 | — | — | — | — | — | — |
| 8 | ampere_sgemm_64x32_sliced1x4_tn | gemm | 271.0 | 3.374 | 4.1 | 12.45 | — | — | — | — | — | — |
| 9 | void <unnamed>::narrow_linear_kernel<(int)64, (int)64, (int)16, (in... | gemm | 150.0 | 3.196 | 3.8 | 21.31 | — | — | — | — | — | — |
| 10 | void <unnamed>::narrow_linear_async_kernel<(int)64, (int)64, (int)1... | gemm | 150.0 | 1.743 | 2.1 | 11.62 | — | — | — | — | — | — |
| 11 | _split_attention_kernel | other | 390.0 | 1.523 | 1.8 | 3.91 | — | — | — | — | — | — |
| 12 | ampere_sgemm_32x32_sliced1x4_tn | gemm | 120.0 | 1.396 | 1.7 | 11.64 | — | — | — | — | — | — |
| 13 | void <unnamed>::narrow_linear_async_kernel<(int)64, (int)64, (int)3... | gemm | 210.0 | 1.154 | 1.4 | 5.50 | — | — | — | — | — | — |
| 14 | _merged_attention_kernel | other | 150.0 | 1.124 | 1.4 | 7.49 | — | — | — | — | — | — |
| 15 | triton_poi_fused_gelu_lt_linear_partials_64 | pointwise | 150.0 | 0.779 | 0.9 | 5.19 | — | — | — | — | — | — |

## Device state during the components run

_No device-state data._

## CPU during the components run

_No CPU data._

## Classification rules

A row lists every rule that matches; rows without evidence for a rule are not labeled by it.

- **power/clock-limited**: mean board power >= 68 W or nvidia-smi clock reasons show a power cap (0x4 SW power cap or 0x80 HW power brake). Device state is sampled over the whole components run, so this is applied only to rows with >= 10% of the time.
- **latency/launch-bound**: idle share of the graph-replay span > 25%, or mean kernel duration < 10 us with SM throughput < 40% (ncu).
- **memory-bandwidth-bound**: DRAM throughput >= 60% of peak (ncu, duration-weighted).
- **compute-bound**: SM throughput >= 60% of peak (ncu, duration-weighted). For stages-mode rows, achieved dense FP32 TFLOP/s >= 60% of the 30.3 TFLOPS peak is used as the proxy.
- **CPU/host-bound**: host-minus-GPU time > 20% of the stage host time.
- **sync/transfer-bound**: h2d / d2h request stages and the copy_memset kernel category (copies by definition).
- **mixed/low-utilization**: none of the above.
- Amdahl ceiling for the top component: 1 / (1 − share).

Kernel categories (case-insensitive name match, first match wins): copy_memset = memcpy/memset rows; short_attention = `_short_attention_kernel`; gemm = gemm, sgemm, xmma, cutlass, cublas, triton_tem, narrow_linear; topk_sort = topk, sort, radix, bitonic; reduction_norm = triton_per, triton_red, layer_norm, softmax, reduce_kernel; pointwise = triton_poi, elementwise, vectorized; everything else = other.
