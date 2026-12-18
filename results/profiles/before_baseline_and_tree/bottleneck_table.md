# Bottleneck table

Results directory: `/home/ubuntu/HPML-final-project/results/20261128T081044Z-g6_xlarge-cuda`

Inputs found: `profile_components.json`, `nsys_baseline_compiled_cuda_api_sum.csv`, `nsys_baseline_compiled_cuda_gpu_kern_sum.csv`, `nsys_baseline_compiled_cuda_gpu_trace.csv`, `nsys_baseline_compiled_nvtx_pushpop_trace.csv`, `nsys_baseline_compiled_nvtx_sum.csv`, `nsys_optimized_tree_cuda_cuda_api_sum.csv`, `nsys_optimized_tree_cuda_cuda_gpu_kern_sum.csv`, `nsys_optimized_tree_cuda_cuda_gpu_trace.csv`, `nsys_optimized_tree_cuda_nvtx_pushpop_trace.csv`, `nsys_optimized_tree_cuda_nvtx_sum.csv`, `ncu_optimized_tree_cuda_raw.csv`

## B3 request stages (components mode)

Every stage synchronizes inside its range, so host minus GPU estimates host overhead; the instrumented total is slightly above an uninstrumented request.

### optimized_tree_cuda (cold start 113251.5 ms)

| Stage | GPU median ms | % of total | Host median ms | Host − GPU ms | Classification |
|---|---|---|---|---|---|
| h2d | 0.227 | 0.2 | 0.242 | 0.014 | sync/transfer-bound |
| encode_obs | 4.735 | 3.2 | 4.754 | 0.018 | mixed/low-utilization |
| encode_goal | 4.457 | 3.0 | 4.474 | 0.017 | mixed/low-utilization |
| stage_inputs | 0.038 | 0.0 | 0.051 | 0.012 | CPU/host-bound |
| noise | 0.265 | 0.2 | 0.280 | 0.013 | mixed/low-utilization |
| search_replay | 136.503 | 93.1 | 136.516 | 0.011 | power/clock-limited, latency/launch-bound |
| d2h | 0.091 | 0.1 | 0.105 | 0.014 | sync/transfer-bound |
| total | 146.567 | 100.0 | 146.583 | 0.009 | — |

Amdahl: top component `search_replay` = 93.1% of the request; removing it entirely caps the speedup at 14.56x.

### optimized_cuda (cold start 92392.8 ms)

| Stage | GPU median ms | % of total | Host median ms | Host − GPU ms | Classification |
|---|---|---|---|---|---|
| h2d | 0.221 | 0.1 | 0.234 | 0.014 | sync/transfer-bound |
| encode_obs | 4.768 | 1.4 | 4.786 | 0.019 | mixed/low-utilization |
| encode_goal | 4.483 | 1.3 | 4.500 | 0.018 | mixed/low-utilization |
| stage_inputs | 0.039 | 0.0 | 0.051 | 0.013 | CPU/host-bound |
| noise | 0.271 | 0.1 | 0.284 | 0.014 | mixed/low-utilization |
| search_replay | 326.846 | 96.9 | 326.858 | 0.012 | power/clock-limited |
| d2h | 0.097 | 0.0 | 0.112 | 0.016 | sync/transfer-bound |
| total | 337.286 | 100.0 | 337.294 | 0.008 | — |

Amdahl: top component `search_replay` = 96.9% of the request; removing it entirely caps the speedup at 32.31x.

### baseline_compiled (cold start 68301.9 ms)

| Stage | GPU median ms | % of total | Host median ms | Host − GPU ms | Classification |
|---|---|---|---|---|---|
| h2d | 0.219 | 0.0 | 0.232 | 0.013 | sync/transfer-bound |
| encode_obs | 4.616 | 0.5 | 4.634 | 0.018 | mixed/low-utilization |
| encode_goal | 4.443 | 0.5 | 4.461 | 0.018 | mixed/low-utilization |
| search | 852.525 | 98.9 | 852.546 | 0.023 | power/clock-limited |
| total | 861.958 | 100.0 | 861.966 | 0.008 | — |

Amdahl: top component `search` = 98.9% of the request; removing it entirely caps the speedup at 91.37x.

Per-round graph replay: median 28.353 ms x 30 rounds; sum per request median 850.148 ms.

## Kernel categories (nsys GPU trace)

### baseline_compiled (2 requests, from nvtx request ranges; NVTX ranges: yes)

| Category | Kernels/request | GPU ms/request | % of GPU time | Mean kernel µs | Classification |
|---|---|---|---|---|---|
| gemm | 8214.0 | 817.303 | 96.6 | 99.50 | power/clock-limited |
| short_attention | 0.0 | 0.000 | 0.0 | — | — |
| topk_sort | 60.0 | 0.480 | 0.1 | 7.99 | mixed/low-utilization |
| reduction_norm | 2091.0 | 13.774 | 1.6 | 6.59 | mixed/low-utilization |
| pointwise | 2153.0 | 14.192 | 1.7 | 6.59 | mixed/low-utilization |
| copy_memset | 429.0 | 0.611 | 0.1 | 1.42 | sync/transfer-bound |
| other | 4.0 | 0.012 | 0.0 | 2.98 | mixed/low-utilization |

Amdahl: top category `gemm` = 96.6% of GPU time; ceiling 29.12x if it cost nothing.

### optimized_tree_cuda (3 requests, from nvtx request ranges; NVTX ranges: yes)

| Category | Kernels/request | GPU ms/request | % of GPU time | Mean kernel µs | Classification |
|---|---|---|---|---|---|
| gemm | 8784.0 | 110.097 | 82.9 | 12.53 | power/clock-limited |
| short_attention | 0.0 | 0.000 | 0.0 | — | — |
| topk_sort | 60.0 | 0.400 | 0.3 | 6.67 | latency/launch-bound |
| reduction_norm | 3441.0 | 10.017 | 7.5 | 2.91 | latency/launch-bound |
| pointwise | 4580.0 | 11.461 | 8.6 | 2.50 | latency/launch-bound |
| copy_memset | 554.0 | 0.629 | 0.5 | 1.14 | sync/transfer-bound |
| other | 34.0 | 0.134 | 0.1 | 3.95 | latency/launch-bound |

Amdahl: top category `gemm` = 82.9% of GPU time; ceiling 5.86x if it cost nothing.

## Graph-replay gaps (nsys)

| Config | Scope | Ranges | Span ms | Kernel sum ms | Busy ms | Idle ms | Idle % | Kernels | Mean gap µs | Gaps > 5 µs % |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_compiled | search | 2 | 846.194 | 842.969 | 842.969 | 3.225 | 0.4 | 12094 | 0.26 | 0.1 |
| optimized_tree_cuda | search_replay | 3 | 132.407 | 129.296 | 129.296 | 3.111 | 2.3 | 16441 | 0.18 | 0.0 |

## One CEM round split into stages (stages mode)

_profile_stages.json not found._

## Top-15 kernels by GPU time

### baseline_compiled (ncu metrics: no)

| # | Kernel | Category | Calls/req | ms/req | % | Mean µs | DRAM % | SM % | Occupancy % | L2 hit % | DRAM GB/s | FP32 TFLOP/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | fmha_cutlassF_f32_aligned_64x64_rf_sm80(PyTorchMemEffAttention::Att... | gemm | 924.0 | 507.638 | 60.0 | 549.39 | — | — | — | — | — | — |
| 2 | ampere_sgemm_128x32_tn | gemm | 2072.0 | 122.471 | 14.5 | 59.11 | — | — | — | — | — | — |
| 3 | ampere_sgemm_64x64_tn | gemm | 1650.0 | 88.722 | 10.5 | 53.77 | — | — | — | — | — | — |
| 4 | ampere_sgemm_128x64_tn | gemm | 750.0 | 70.116 | 8.3 | 93.49 | — | — | — | — | — | — |
| 5 | ampere_sgemm_32x128_tn | gemm | 390.0 | 9.159 | 1.1 | 23.49 | — | — | — | — | — | — |
| 6 | void cublasLt::splitKreduce_kernel<(int)32, (int)16, int, float, fl... | gemm | 1770.0 | 8.835 | 1.0 | 4.99 | — | — | — | — | — | — |
| 7 | ampere_sgemm_64x32_sliced1x4_tn | gemm | 330.0 | 7.775 | 0.9 | 23.56 | — | — | — | — | — | — |
| 8 | triton_poi_fused_gelu_29 | pointwise | 540.0 | 6.339 | 0.7 | 11.74 | — | — | — | — | — | — |
| 9 | triton_per_fused_add_mul_native_layer_norm_31 | reduction_norm | 450.0 | 4.068 | 0.5 | 9.04 | — | — | — | — | — | — |
| 10 | triton_per_fused_add_mul_native_layer_norm_30 | reduction_norm | 450.0 | 3.655 | 0.4 | 8.12 | — | — | — | — | — | — |
| 11 | triton_poi_fused_gelu_17 | pointwise | 180.0 | 1.563 | 0.2 | 8.68 | — | — | — | — | — | — |
| 12 | triton_poi_fused__native_batch_norm_legit_no_training_addmm_gelu_37 | pointwise | 90.0 | 1.287 | 0.2 | 14.30 | — | — | — | — | — | — |
| 13 | ampere_sgemm_32x32_sliced1x4_tn | gemm | 30.0 | 1.257 | 0.1 | 41.89 | — | — | — | — | — | — |
| 14 | triton_per_fused_add_mul_native_layer_norm_19 | reduction_norm | 150.0 | 0.967 | 0.1 | 6.45 | — | — | — | — | — | — |
| 15 | triton_poi_fused_gelu_5 | pointwise | 180.0 | 0.920 | 0.1 | 5.11 | — | — | — | — | — | — |

### optimized_tree_cuda (ncu metrics: yes)

| # | Kernel | Category | Calls/req | ms/req | % | Mean µs | DRAM % | SM % | Occupancy % | L2 hit % | DRAM GB/s | FP32 TFLOP/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ampere_sgemm_128x32_tn | gemm | 1292.0 | 33.772 | 25.6 | 26.14 | 31.4 | 47.7 | 38.8 | 96.9 | 93.9 | 7.19 |
| 2 | ampere_sgemm_32x32_sliced1x4_tn | gemm | 2640.0 | 32.451 | 24.6 | 12.29 | 51.8 | 21.4 | 13.8 | 64.7 | 154.6 | 2.79 |
| 3 | ampere_sgemm_32x128_tn | gemm | 870.0 | 16.102 | 12.2 | 18.51 | 41.1 | 44.5 | 29.4 | 95.7 | 122.9 | 6.84 |
| 4 | ampere_sgemm_64x32_sliced1x4_tn | gemm | 900.0 | 11.637 | 8.8 | 12.93 | 46.9 | 27.5 | 18.1 | 71.0 | 139.9 | 4.37 |
| 5 | ampere_sgemm_64x64_tn | gemm | 300.0 | 7.547 | 5.7 | 25.16 | 52.0 | 40.7 | 15.5 | 95.4 | 155.6 | 8.45 |
| 6 | void cublasLt::splitKreduce_kernel<(int)32, (int)16, int, float, fl... | gemm | 2340.0 | 5.721 | 4.3 | 2.44 | 59.8 | 3.7 | 40.6 | 16.1 | 178.0 | 0.04 |
| 7 | triton_per_fused_mul_sum_74 | reduction_norm | 180.0 | 1.209 | 0.9 | 6.72 | — | — | — | — | — | — |
| 8 | fmha_cutlassF_f32_aligned_64x64_rf_sm80(PyTorchMemEffAttention::Att... | gemm | 24.0 | 1.121 | 0.8 | 46.70 | — | — | — | — | — | — |
| 9 | triton_poi_fused_mul_75 | pointwise | 180.0 | 1.064 | 0.8 | 5.91 | — | — | — | — | — | — |
| 10 | triton_poi_fused_gelu_80 | pointwise | 180.0 | 0.808 | 0.6 | 4.49 | 61.6 | 11.0 | 45.4 | 60.6 | 183.3 | 0.85 |
| 11 | triton_per_fused_add_mul_native_layer_norm_9 | reduction_norm | 300.0 | 0.771 | 0.6 | 2.57 | 15.0 | 0.8 | 2.1 | 67.8 | 44.4 | 0.06 |
| 12 | triton_poi_fused_gelu_8 | pointwise | 360.0 | 0.666 | 0.5 | 1.85 | 28.9 | 4.7 | 8.2 | 68.2 | 85.4 | 0.39 |
| 13 | triton_poi_fused_sum_76 | pointwise | 180.0 | 0.663 | 0.5 | 3.68 | — | — | — | — | — | — |
| 14 | triton_per_fused_add_mul_native_layer_norm_10 | reduction_norm | 300.0 | 0.644 | 0.5 | 2.15 | 14.3 | 1.3 | 4.1 | 59.3 | 42.2 | 0.06 |
| 15 | void cublasLt::splitKreduce_kernel<(int)32, (int)16, int, float, fl... | gemm | 240.0 | 0.638 | 0.5 | 2.66 | 59.8 | 3.7 | 40.6 | 16.1 | 178.0 | 0.04 |

## ncu round summary (duration-weighted)

| Config | Kernels | Sum µs | DRAM % | SM % | Occupancy % | L2 hit % | DRAM GB/s | FP32 TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| optimized_tree_cuda | 548 | 5201.7 | 46.0 | 25.5 | 26.9 | 69.3 | 137.3 | 3.60 |

## Device state during the components run

| Field | Mean | Min | Max |
|---|---|---|---|
| utilization.gpu | 98.8 | 93.0 | 100.0 |
| utilization.memory | 19.1 | 14.0 | 32.0 |
| clocks.sm | 1401.6 | 1140.0 | 1815.0 |
| clocks.mem | 6251.0 | 6251.0 | 6251.0 |
| power.draw | 71.2 | 68.7 | 74.0 |
| temperature.gpu | 58.2 | 51.0 | 62.0 |

Samples: 403; power-cap samples (0x4 or 0x80): 403.
Clock event reasons: `0x0000000000000004` x403 (sw_power_cap).

## CPU during the components run

Process CPU time / wall time: 1.00 cores; per-core mean busy %: 100.0, 0.2, 0.2, 0.3; busiest core mean: 100.0%; samples: 402.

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

Kernel categories (case-insensitive name match, first match wins): copy_memset = memcpy/memset rows; short_attention = `_short_attention_kernel`; gemm = gemm, sgemm, xmma, cutlass, cublas, triton_tem; topk_sort = topk, sort, radix, bitonic; reduction_norm = triton_per, triton_red, layer_norm, softmax, reduce_kernel; pointwise = triton_poi, elementwise, vectorized; everything else = other.
