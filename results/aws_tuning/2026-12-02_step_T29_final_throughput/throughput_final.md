# Throughput (requests served together)

Throughput numbers: one batched request serves R independent planning requests together. The batch latency is the time of the whole batched request, not the latency of one planning request.

Configs: baseline_compiled_batched, optimized_tree_cuda_cond_merge_lt, optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4, optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4g2. Base scenes: [12, 6, 20], seed 47, 50 paired repeats per scene, 2 warm-ups.
Baseline: `baseline_compiled_batched`. Reference: `optimized_tree_cuda_cond_merge_lt`.

Inputs: request i of a batch with base scene s: scene (s + i) % 24, seed --seed + i (benchmark.batch_inputs). Timing boundary: one runner.request(pixels, goals, seeds) call: CPU images in, CPU plan out, device synchronized before and after (benchmark.time_batch_request).

vs_baseline / vs_reference: paired bootstrap ratio median(other config batch ms) / median(this config batch ms) at the same R. It equals req/s(this) / req/s(other): > 1 means more requests/s. p50 / p95 are batch latencies pooled over the base scenes; ms/request = p50 / R; req/s = R / p50. Roots diff = max |plan difference| over all roots vs the reference on the same inputs. Peak MiB = torch.cuda.max_memory_allocated after the first request (process-wide, max over scenes).

Roots diff vs single truth (R > 1 only) = max |plan difference| over all roots vs the single-request (R = 1) plan of `optimized_tree_cuda_cond_enc_merge_lt` on each root's own (scene, seed), computed at cold start (untimed). '(k roots over tol.)' counts roots above 1e-05; 'n/a' = tree layout differs from the truth's (not search-equivalent) or the truth plan failed.

### R = 8 (8 planning requests per batched request)

| Config | Batch p50 ms | p95 ms | ms/request | req/s | vs baseline_compiled_batched [95% CI] | vs optimized_tree_cuda_cond_merge_lt [95% CI] | Roots diff vs reference | Roots diff vs single truth | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_compiled_batched | 7162.3 | 7221.4 | 895.29 | 1.12 | 1.00x [1.00, 1.00] | 0.10x [0.10, 0.10] | 1.10e+01 | n/a | 640 |
| optimized_tree_cuda_cond_merge_lt | 711.9 | 735.6 | 88.98 | 11.24 | 10.06x [10.02, 10.10] | 1.00x [1.00, 1.00] | 0.00e+00 | 5.96e-07 | 640 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4 | 593.5 | 602.4 | 74.19 | 13.48 | 12.07x [12.05, 12.09] | 1.20x [1.19, 1.21] | 8.34e-07 | 8.34e-07 | 613 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4g2 | 584.8 | 591.8 | 73.10 | 13.68 | 12.25x [12.23, 12.27] | 1.22x [1.21, 1.22] | 5.96e-07 | 5.96e-07 | 785 |

Sustained back-to-back run (R = 8):

| Config | Sustained req/s | Mean W | Max W | Mean SM MHz | Mean GPU util % | J/request |
|---|---:|---:|---:|---:|---:|---:|
| baseline_compiled_batched | 1.11 | 70.7 | 74.0 | 1267 | 97.9 | 63.506 |
| optimized_tree_cuda_cond_merge_lt | 10.95 | 71.9 | 73.6 | 1023 | 98.0 | 6.566 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4 | 13.40 | 72.4 | 74.2 | 1181 | 100.0 | 5.400 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4g2 | 13.72 | 71.5 | 72.4 | 1227 | 97.1 | 5.209 |

### R = 16 (16 planning requests per batched request)

| Config | Batch p50 ms | p95 ms | ms/request | req/s | vs baseline_compiled_batched [95% CI] | vs optimized_tree_cuda_cond_merge_lt [95% CI] | Roots diff vs reference | Roots diff vs single truth | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_compiled_batched | 14680.5 | 14997.4 | 917.53 | 1.09 | 1.00x [1.00, 1.00] | 0.10x [0.10, 0.10] | 1.23e+01 | n/a | 1059 |
| optimized_tree_cuda_cond_merge_lt | 1479.2 | 1525.9 | 92.45 | 10.82 | 9.92x [9.89, 10.00] | 1.00x [1.00, 1.00] | 0.00e+00 | 1.22e-02 (1 roots over tol.) | 1222 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4 | 1163.1 | 1181.6 | 72.70 | 13.76 | 12.62x [12.58, 12.69] | 1.27x [1.27, 1.28] | 4.18e-02 | 4.18e-02 (2 roots over tol.) | 1250 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4g2 | 1142.4 | 1159.8 | 71.40 | 14.01 | 12.85x [12.82, 12.92] | 1.29x [1.29, 1.30] | 4.18e-02 | 4.18e-02 (2 roots over tol.) | 971 |

Sustained back-to-back run (R = 16):

| Config | Sustained req/s | Mean W | Max W | Mean SM MHz | Mean GPU util % | J/request |
|---|---:|---:|---:|---:|---:|---:|
| baseline_compiled_batched | 1.09 | 69.9 | 75.4 | 1250 | 98.1 | 64.042 |
| optimized_tree_cuda_cond_merge_lt | 10.53 | 70.7 | 74.5 | 983 | 97.3 | 6.714 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4 | 13.64 | 71.8 | 74.0 | 1135 | 98.2 | 5.267 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4g2 | 14.01 | 71.9 | 73.6 | 1174 | 97.6 | 5.131 |

