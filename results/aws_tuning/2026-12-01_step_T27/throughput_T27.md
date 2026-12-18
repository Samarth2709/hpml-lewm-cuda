# Throughput (requests served together)

Throughput numbers: one batched request serves R independent planning requests together. The batch latency is the time of the whole batched request, not the latency of one planning request.

Configs: baseline_compiled_batched, optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1, optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4. Base scenes: [12, 6, 20], seed 47, 50 paired repeats per scene, 2 warm-ups.
Baseline: `baseline_compiled_batched`. Reference: `optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1`.

Inputs: request i of a batch with base scene s: scene (s + i) % 24, seed --seed + i (benchmark.batch_inputs). Timing boundary: one runner.request(pixels, goals, seeds) call: CPU images in, CPU plan out, device synchronized before and after (benchmark.time_batch_request).

vs_baseline / vs_reference: paired bootstrap ratio median(other config batch ms) / median(this config batch ms) at the same R. It equals req/s(this) / req/s(other): > 1 means more requests/s. p50 / p95 are batch latencies pooled over the base scenes; ms/request = p50 / R; req/s = R / p50. Roots diff = max |plan difference| over all roots vs the reference on the same inputs. Peak MiB = torch.cuda.max_memory_allocated after the first request (process-wide, max over scenes).

Roots diff vs single truth (R > 1 only) = max |plan difference| over all roots vs the single-request (R = 1) plan of `optimized_tree_cuda_cond_enc_merge_lt` on each root's own (scene, seed), computed at cold start (untimed). '(k roots over tol.)' counts roots above 1e-05; 'n/a' = tree layout differs from the truth's (not search-equivalent) or the truth plan failed.

### R = 8 (8 planning requests per batched request)

| Config | Batch p50 ms | p95 ms | ms/request | req/s | vs baseline_compiled_batched [95% CI] | vs optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1 [95% CI] | Roots diff vs reference | Roots diff vs single truth | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_compiled_batched | 7104.1 | 7124.8 | 888.01 | 1.13 | 1.00x [1.00, 1.00] | 0.08x [0.08, 0.08] | 1.10e+01 | n/a | 616 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1 | 592.7 | 597.2 | 74.09 | 13.50 | 11.99x [11.97, 12.00] | 1.00x [1.00, 1.00] | 0.00e+00 | 8.34e-07 | 589 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4 | 586.0 | 590.3 | 73.25 | 13.65 | 12.12x [12.11, 12.13] | 1.01x [1.01, 1.01] | 7.15e-07 | 8.34e-07 | 757 |

### R = 16 (16 planning requests per batched request)

| Config | Batch p50 ms | p95 ms | ms/request | req/s | vs baseline_compiled_batched [95% CI] | vs optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1 [95% CI] | Roots diff vs reference | Roots diff vs single truth | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_compiled_batched | 14426.7 | 14746.3 | 901.67 | 1.11 | 1.00x [1.00, 1.00] | 0.08x [0.08, 0.08] | 1.23e+01 | n/a | 1052 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1 | 1183.3 | 1199.6 | 73.96 | 13.52 | 12.19x [12.18, 12.20] | 1.00x [1.00, 1.00] | 0.00e+00 | 9.54e-07 | 1215 |
| optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4 | 1145.9 | 1163.8 | 71.62 | 13.96 | 12.59x [12.58, 12.60] | 1.03x [1.03, 1.03] | 1.22e-02 | 1.22e-02 (1 roots over tol.) | 936 |

