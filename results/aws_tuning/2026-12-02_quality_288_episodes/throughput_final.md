# Throughput (requests served together)

Throughput numbers: one batched request serves R independent planning requests together. The batch latency is the time of the whole batched request, not the latency of one planning request.

Configs: baseline_compiled_batched, optimized_tree_cuda_cond_merge_lt, optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1, optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4. Base scenes: [12, 6, 20], seed 47, 50 paired repeats per scene, 2 warm-ups.
Baseline: `baseline_compiled_batched`. Reference: `optimized_tree_cuda_cond_merge_lt`.

Inputs: request i of a batch with base scene s: scene (s + i) % 24, seed --seed + i (benchmark.batch_inputs). Timing boundary: one runner.request(pixels, goals, seeds) call: CPU images in, CPU plan out, device synchronized before and after (benchmark.time_batch_request).

vs_baseline / vs_reference: paired bootstrap ratio median(other config batch ms) / median(this config batch ms) at the same R. It equals req/s(this) / req/s(other): > 1 means more requests/s. p50 / p95 are batch latencies pooled over the base scenes; ms/request = p50 / R; req/s = R / p50. Roots diff = max |plan difference| over all roots vs the reference on the same inputs. Peak MiB = torch.cuda.max_memory_allocated after the first request (process-wide, max over scenes).

Roots diff vs single truth (R > 1 only) = max |plan difference| over all roots vs the single-request (R = 1) plan of `optimized_tree_cuda_cond_enc_merge_lt` on each root's own (scene, seed), computed at cold start (untimed). '(k roots over tol.)' counts roots above 1e-05; 'n/a' = tree layout differs from the truth's (not search-equivalent) or the truth plan failed.

### R = 8 (8 planning requests per batched request)

| Config | Batch p50 ms | p95 ms | ms/request | req/s | vs baseline_compiled_batched [95% CI] | vs optimized_tree_cuda_cond_merge_lt [95% CI] | Roots diff vs reference | Roots diff vs single truth | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_compiled_batched | 7194.0 | 7215.3 | 899.24 | 1.11 | 1.00x [1.00, 1.00] | 0.10x [0.10, 0.10] | 1.10e+01 | n/a | 634 |
| optimized_tree_cuda_cond_merge_lt | 722.2 | 742.4 | 90.27 | 11.08 | 9.96x [9.95, 10.00] | 1.00x [1.00, 1.00] | 0.00e+00 | 4.07e-02 (1 roots over tol.) | 634 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1 | 602.3 | 608.3 | 75.29 | 13.28 | 11.94x [11.93, 11.96] | 1.20x [1.19, 1.20] | 2.86e-06 | 4.07e-02 (1 roots over tol.) | 607 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4 | 596.1 | 600.8 | 74.51 | 13.42 | 12.07x [12.06, 12.08] | 1.21x [1.21, 1.21] | 9.54e-07 | 4.07e-02 (1 roots over tol.) | 780 |

Sustained back-to-back run (R = 8):

| Config | Sustained req/s | Mean W | Max W | Mean SM MHz | Mean GPU util % | J/request |
|---|---:|---:|---:|---:|---:|---:|
| baseline_compiled_batched | 1.11 | 70.6 | 73.7 | 1271 | 97.9 | 63.504 |
| optimized_tree_cuda_cond_merge_lt | 10.90 | 72.0 | 74.7 | 1015 | 98.3 | 6.606 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1 | 13.29 | 72.1 | 75.6 | 1190 | 97.6 | 5.425 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4 | 13.39 | 71.5 | 74.0 | 1186 | 97.1 | 5.338 |

### R = 16 (16 planning requests per batched request)

| Config | Batch p50 ms | p95 ms | ms/request | req/s | vs baseline_compiled_batched [95% CI] | vs optimized_tree_cuda_cond_merge_lt [95% CI] | Roots diff vs reference | Roots diff vs single truth | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_compiled_batched | 14844.1 | 14971.4 | 927.76 | 1.08 | 1.00x [1.00, 1.00] | 0.10x [0.10, 0.10] | 1.23e+01 | n/a | 1053 |
| optimized_tree_cuda_cond_merge_lt | 1508.8 | 1544.3 | 94.30 | 10.60 | 9.84x [9.73, 9.88] | 1.00x [1.00, 1.00] | 0.00e+00 | 4.07e-02 (2 roots over tol.) | 1216 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1 | 1203.9 | 1224.7 | 75.25 | 13.29 | 12.33x [12.30, 12.35] | 1.25x [1.25, 1.27] | 3.81e-06 | 4.07e-02 (2 roots over tol.) | 1244 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4 | 1176.3 | 1186.5 | 73.52 | 13.60 | 12.62x [12.60, 12.67] | 1.28x [1.28, 1.30] | 1.43e-06 | 4.07e-02 (2 roots over tol.) | 965 |

Sustained back-to-back run (R = 16):

| Config | Sustained req/s | Mean W | Max W | Mean SM MHz | Mean GPU util % | J/request |
|---|---:|---:|---:|---:|---:|---:|
| baseline_compiled_batched | 1.08 | 67.9 | 74.9 | 1242 | 98.3 | 63.090 |
| optimized_tree_cuda_cond_merge_lt | 10.37 | 70.4 | 72.7 | 976 | 97.4 | 6.791 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1 | 13.18 | 71.7 | 74.1 | 1131 | 97.7 | 5.438 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4 | 13.64 | 72.0 | 74.6 | 1122 | 100.0 | 5.279 |

