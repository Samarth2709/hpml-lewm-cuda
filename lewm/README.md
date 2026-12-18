# Code map for `lewm/`

This folder holds the LeWorldModel PushT planner, our faster versions of it, and the tools that measure them.

The planner runs a CEM search with 300 plans, 30 rounds and horizon 5. On an NVIDIA L4, one call drops from 901 ms to 93 ms with `fp32_best_latency` (step I45). A batch of 8 calls goes from 1.12 to 13.55 calls per second with `fp32_best_throughput` (step T29). Code comments cite step IDs such as I08 or T02. [`docs/optimization-history.md`](../docs/optimization-history.md) lists every step and its result.

## Start here

Read these files in this order.

| # | File | What it does |
| --- | --- | --- |
| 1 | `model.py` | Loads the pretrained model and runs the original CEM planner. All other paths are checked against it. |
| 2 | `optimized.py` | Rewrites the predictor rollout with a K/V cache and the shared-prefix search tree. Weights and FP32 math stay the same. |
| 3 | `cuda_planner.py` | Compiles one CEM round and captures all 30 rounds in one CUDA graph. Config options go to its `WholeSearchCUDAGraph` class. |
| 4 | `fast_rollout.py` | Runs each tree depth through the GEMM, attention and fusion paths that the config options select. |
| 5 | `lt_gemm.py` | Times cuBLASLt algorithms for each GEMM shape and keeps the fastest (I08). |
| 6 | `narrow_gemm.py` | Holds our FP32 GEMM kernels for GEMMs with 30 to 480 rows, and the tuner that picks one per shape (I27). |
| 7 | `l2_policy.py`, `l2_resident.py` | Pin 27 MiB of depth-0 weights in L2 (I45). `l2_resident.py` packs the weights into one buffer for the L2 window. |
| 8 | `csrc/` | CUDA and C++ sources. The Python modules build them with `torch.utils.cpp_extension` on first use. |
| 9 | `benchmark.py` | Times single planning calls for a list of configs. It also defines every config name. |
| 10 | `throughput.py` | Times batched calls. One batched call serves R planning requests. |
| 11 | `evaluate.py` | Plays closed-loop PushT episodes in the simulator. `--set eval96` runs the 288-episode quality check. |
| 12 | `profile_request.py` | Profiles one config with CUDA events, Nsight Systems or Nsight Compute. It can also time each stage of one round. |
| 13 | `stats.py` | Computes bootstrap confidence intervals, paired speedups and the quality-check test. |

The final configs use `narrow_gemm.cu`, `lt_linear.cpp` and `l2_policy.cpp` from `csrc/`. `fp32_best_throughput` also uses `cutlass_simt.cu`.

## Other files

"Rejected" means the step did not go into a final config. Its code stays so that the result can be measured again.

| File | What it does | Status |
| --- | --- | --- |
| `choice_overrides.py` | Replaces some tuned GEMM choices with choices timed inside a full round. | Used by `fp32_best_latency` (I42) |
| `encoder_fast.py` | Runs a faster FP32 forward pass of the graphed image encoder. | Used by both final configs (I30) |
| `cuda_attention2.py` | Triton attention over 1 to 3 keys. It reads K and V in parts, so no copy is needed. | Used by both final configs (I16) |
| `cutlass_gemm.py` | Adds CUTLASS FP32 GEMM kernels as candidates for the `lt_gemm.py` tuner. | Used by `fp32_best_throughput` (T09) |
| `cuda_attention.py` | First Triton attention kernel for 1 to 3 keys. `cuda_attention2.py` replaced it. | Rejected (I09) |
| `fused_mlp.py` | Fused Triton kernel for the predictor MLP. | Rejected (I03, I05) |
| `inductor_knobs.py` | Lets Inductor try its Triton GEMM templates on the L4. | Rejected (I06) |
| `persistent_prefix.py` | One persistent CUDA kernel for the narrow prefix steps. Other modules still import its build helpers. | Rejected (I07) |
| `l2_prefetch.py` | Prefetches depth-0 weights into L2 on a side stream. | Rejected (I34) |
| `epilogue_gemm.py` | Fuses small leftover operations into single kernels. | Rejected (I40) |
| `cond_side.py` | Builds part of the conditioning table on a side stream. | Rejected (I53) |
| `l2_discard.py` | Drops dead data from L2 without a write-back to DRAM. | Rejected (T26) |
| `metal_attention.py` | Metal attention kernel for 1 to 3 keys. | Apple MPS only |
| `precision_track.py` | TF32, BF16 and FP16 planners, and planners that change the search. | Reduced-precision track |
| `bench_precision_cuda.py`, `bench_precision_mps.py` | Latency runs and the quality check for the reduced-precision planners. | Reduced-precision track |
| `bf16_replay.py`, `bf16_xpu_fused.py` | Graph replay for the BF16 planner, and fused Triton kernels for Intel XPU. | Reduced-precision track |
| `simulator/adapter.py` | Wraps the pinned PushT simulator so that it runs without a display. | Used by `evaluate.py` |
| `vendor/` | Upstream model code with its licenses. | Reference model |
| `assets/` | Model files, test scenes, episode starts and saved GEMM choices. | Data |

## How a config name reads

A config name is its parent's name plus one suffix for each change. `benchmark.py` does not parse names. It registers each full name in `CONFIGS` and `RUNNER_OPTIONS`, so only registered names work. Use the aliases in `CONFIG_ALIASES` (`benchmark.py:1388`) instead of the long names.

| Alias | Full name | Step |
| --- | --- | --- |
| `fp32_best_latency` | `optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms_as_rt1_p27` | I45 |
| `fp32_best_throughput` | `optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4g2` | T29 |

`benchmark.py`, `throughput.py`, `evaluate.py` and `profile_request.py` all accept the aliases. The table lists every part of the two names. The last column gives the line in `benchmark.py` where the suffix is defined. The "In" column shows which name has the suffix. L is `fp32_best_latency` and T is `fp32_best_throughput`.

| Suffix | What it turns on | Step | In | Line |
| --- | --- | --- | --- | --- |
| `optimized_tree_cuda` | Shared-prefix search tree and shared sliding window, with the whole search in one CUDA graph | I00 | L, T | 205 |
| `_cond` | Action conditioning once per unique action block (`hoist_conditioning`) | I01 | L, T | 916 |
| `_enc` | Batched, compiled and graphed image encoder (`graph_encoder`) | I02 | L, T | 916 |
| `_merge` | Parent and child GEMMs merged into one per layer at depth 4 (`merge_shared_window`) | I04 | L, T | 917 |
| `_lt` | cuBLASLt with a tuned algorithm for each GEMM shape (`gemm_impl='cublaslt'`) | I08 | L, T | 927 |
| `_tattn2` | Triton attention that reads K and V in parts (`attn_impl='triton_split'`) | I16 | L, T | 965 |
| `_nocopy` | Strided rows fed to cuBLASLt with no copy (`lt_nocopy`) | I17 | L, T | 968 |
| `_x` | Search over every cuBLASLt algorithm, not only the default list (`lt_search='exhaustive'`) | I18 | L | 975 |
| `_all3` | Depth-0 attention shortcut, one flat gather, and fixed K/V slots | I20 to I22 | L, T | 339 |
| `_skl` | Tuned cuBLASLt partial sums over K slices (`splitk_fuse='lt'`) | I26 | L, T | 429 |
| `_sn` | Our narrow GEMM kernels (`narrow_gemm='simt'`) | I27 | L, T | 439 |
| `_fp` | Partial sums added inside the next kernel (`fuse_partials`) | I28 | L | 450 |
| `_ln2` | LayerNorm on each side before the depth-4 merge (`side_norm`) | I24 | L | 407 |
| `_d2a` | Three-part depth-2 attention that reads K and V in place (`d2_three_part`) | I25 | L | 418 |
| `_nr` | Narrow kernels for GEMMs up to 192 rows (`narrow_rows=192`) | I30 | L | 483 |
| `_ef` | Faster image encoder forward pass (`encoder_fast`) | I30 | L | 484 |
| `_ms` | One merged residual stream through depth 4 (`merged_stream`) | I32 | L | 507 |
| `_as` | Pipelined `cp.async` versions of the narrow kernels (`narrow_async`) | I35 | L, T | 567 |
| `_rt1` | GEMM choice overrides from `assets/choice_overrides_rt1.json` | I42 | L | 644 |
| `_p27` | 27 MiB of depth-0 weights pinned in L2 (`l2_persist0=27`) | I45 | L | 666 |
| `_wc4` | Depths 3 and 4 run in groups of 4 calls (`wide_chunk_roots=4`) | T02, T05 | T | 274 |
| `_cut` | CUTLASS kernels added as tuner candidates (`gemm_backends`) | T09 | T | 308 |
| `_slot` | Depth-3 window slot rows shared across the batch (`slot_share_window`) | T11 | T | 368 |
| `_t17` | `_fp`, `_ln2`, `_d2a`, `_nr`, `_ef` and `_ms` added in one step | T17 | T | 542 |
| `_wa` | Depth-3 window slots 0 and 1 computed early, inside depths 1 and 2 (`window_ahead`) | I38, T19 | T | 794 |
| `_p27r1` | The `_p27` L2 pin, but only at batch size 1 (`l2_persist0_max_r=1`) | T24 | T | 834 |
| `_cd4g2` | Only depth 4 runs in groups, with 2 calls per group | T29 | T | 872 |

Two parts of the T29 name need a note. In `fp32_best_throughput`, `_wa` turns `_slot` off again (`benchmark.py:786`). `_cd4g2` replaces the group settings of `_wc4`. To see the final options of any name, print `benchmark.RUNNER_OPTIONS[benchmark.resolve_config(name)]`.

## Tests

The tests run on CPU. Run them from this folder.

```bash
cd lewm && python -m pytest -q
```

- `test_lewm.py` checks that each optimized path matches the reference model in `model.py`.
- Each `test_tNN_*.py` file tests throughput step TNN. For example, `test_t29_configs.py` tests T29.
- `test_cli_config_aliases.py` checks that each command-line tool accepts the aliases.
- GPU tests skip on CPU. To run them, use a CUDA machine and set `LEWM_CANDIDATE_TESTS=1`.
- Most tests in `test_bf16_xpu_fused.py` need an Intel XPU. They skip on other machines.
