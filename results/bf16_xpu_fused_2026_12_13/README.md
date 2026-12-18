# Fused BF16 kernels on Intel Arc 140V

This experiment by Jivin builds on the [BF16 graph replay](../bf16_graph_2026_12_13/README.md). It adds three Triton kernels to the replayed graph. Median warm latency dropped by 38.4% to 40.0% (about 1.63x to 1.67x faster), with the same plans. It is opt-in. The CUDA planners and defaults do not change.

![Matched performance on Intel Arc](speedup.png)

## What changed

- The policy is `optimized_tree_bf16_safe_hoist_merge_xpu_graph_fused`. It keeps 300 candidates, 30 elites, 30 rounds and 5 action blocks.
- Every group of five leaves shares two positions of the last attention window. The [fused kernels](../../lewm/bf16_xpu_fused.py) read those keys and values from the parent instead of copying them.
- The kernels also fuse the weighted value sum, the modulation and the residual add. They keep BF16 rounding before each FP32 add, so results match.
- The action encoder and prediction head stay in FP32.
- Tried and dropped: a different order for the attention score sum, and several weight layouts. Both changed the plans.

The ideas come from [FlashAttention](https://arxiv.org/abs/2205.14135) (less memory traffic) and [Hydragen](https://arxiv.org/abs/2402.05099) (reuse of shared prefixes).

## Result

The reference is the BF16 graph at development commit `fa0f780`. Runs A and B are two separate processes on the same GPU.

| Run | Scene, seed | Median, before and after | Speedup [95% interval] | p95, before and after |
| --- | --- | ---: | ---: | ---: |
| A | 6, 42 | 485.6 to 291.5 ms | 1.67x [1.61, 1.73] | 501.2 to 303.1 ms |
| A | 12, 47 | 482.5 to 293.3 ms | 1.65x [1.64, 1.65] | 495.1 to 301.9 ms |
| A | 20, 44 | 458.8 to 281.7 ms | 1.63x [1.62, 1.64] | 490.8 to 294.9 ms |
| B | 6, 42 | 468.5 to 285.2 ms | 1.64x [1.60, 1.68] | 501.2 to 303.1 ms |
| B | 12, 47 | 478.5 to 294.9 ms | 1.62x [1.61, 1.67] | 499.9 to 304.6 ms |
| B | 20, 44 | 465.6 to 283.2 ms | 1.64x [1.62, 1.66] | 493.8 to 298.7 ms |

- The fused version was faster in all 150 timed pairs.
- On the 288-episode task check, both versions solved 198 of 288. All 576 plan hashes matched each other and the [earlier graph run](../bf16_graph_2026_12_13/arc_eval96.json).
- The first call took 2.35 s before and 2.63 s after, with compiler caches already filled. That is one sample each.

## How it was measured

- Per scene: 3 warm-up calls, then 25 timed pairs in shuffled order.
- The timer covers copying both images in, the full plan, and copying the plan out. It waits for the GPU at both ends.
- Pass rule: the lower bound of the speedup interval is above 1.01, and p95 is lower, in all six rows.

## Other comparisons

These mix several changes at once, so they are not part of the main result.

- Against the original eager FP32 flat search on scene 12: 1,590.6 ms to 279.2 ms (5.70x, 15 pairs). This includes the tree search, BF16, graph replay and the new kernels. The two searches propose different plans, so this does not show equal task results.
- Against the earlier BF16 tree without graph replay: 4.17x to 4.56x (10 pairs per scene).

## Tests

- GPU and replay tests: 15 passed, 1 CUDA-only test skipped.
- CPU tests: 22 rollout tests (107 subtests) and 10 audit checks passed.
- A wider CPU run had four T12 subtest failures. The unchanged reference code fails the same four, with the same 5.04e-6 difference. They pass with `MKL_CBWR=COMPATIBLE`, `ONEDNN_MAX_CPU_ISA=AVX2` and `ATEN_CPU_CAPABILITY=default`. No tolerance was changed.

Data: [quality](quality.json) · [run A](timing_a.json) · [run B](timing_b.json) · [eager FP32](eager.json) · [earlier BF16 tree](portable.json) · [first graph call](first_parent.json) · [first fused call](first_candidate.json) · [summary](summary.json) · [CSV](timings.csv)

## Reproduce

Recompute the figures from the raw files with NumPy and Matplotlib. The audit also checks the source hashes of the measured code and the saved plan hashes.

```bash
python tools/audit_bf16_fused.py
python tools/plot_bf16_fused.py
```

For a new run, use the [Arc environment](../bf16_graph_2026_12_13/README.md) with the Intel Triton backend (Triton 3.8.0). On Windows you also need an x64 Visual Studio 2022 developer shell, the Windows SDK, the [Level Zero 1.27.0 SDK](https://github.com/oneapi-src/level-zero/releases/tag/v1.27.0) and Intel SYCL from the PyTorch XPU install. Use a new folder for each run. The two compile switches turn off automatic PyTorch compilation. The three Triton kernels still compile.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:TORCH_COMPILE_DISABLE = '1'
$env:TORCHDYNAMO_DISABLE = '1'
$env:CC = 'cl.EXE'
$env:CXX = 'cl.EXE'
$env:TRITON_SUPPRESS_GCC_HOST_CODE_DEPRECATION_WARNINGS = '0'
$env:TRITON_SUPPRESS_SYCL_DISABLE_FSYCL_SYCLHPP_WARNING = '0'
# Add the SDK include and lib directories to INCLUDE and LIB before running the tests.
python -m pytest -q lewm/test_bf16_xpu_fused.py lewm/test_bf16_replay.py tools/test_audit_bf16_fused.py
python tools/verify_bf16_fused.py quality .runs/retest/quality.json
python tools/verify_bf16_fused.py timing .runs/retest/timing_a.json --trial 1
python tools/verify_bf16_fused.py timing .runs/retest/timing_b.json --trial 2
python tools/verify_bf16_fused.py first-parent .runs/retest/first_parent.json
python tools/verify_bf16_fused.py first-candidate .runs/retest/first_candidate.json
python tools/verify_bf16_fused.py portable .runs/retest/portable.json --trial 3
python tools/verify_bf16_eager_xpu.py .runs/retest/eager.json
python tools/audit_bf16_fused.py --folder .runs/retest
python tools/plot_bf16_fused.py --folder .runs/retest
```
