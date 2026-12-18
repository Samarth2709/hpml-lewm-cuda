# Reusing the compile cache to speed up the first call

A fresh Python process spends minutes compiling the 30-round BF16 planner before its first plan. This experiment saves the Inductor and Triton compile cache to disk and restores it in a new process. It asks one question: does the first call get faster, with the same output?

## Result (12 December 2026, one NVIDIA L4)

Restoring the cache made the first call 5.1x to 6.0x faster. It did not give byte-identical plans, so we did not adopt it.

| Planner | Clean first call | Restored first call | Speedup |
| --- | ---: | ---: | ---: |
| Hoisted BF16, pair 1 | 300.5 s | 50.2 s | 5.99x |
| Hoisted BF16, pair 2 | 301.4 s | 58.7 s | 5.13x |
| BF16 parent, one pair | 231.8 s | 48.3 s | 4.79x |

- First-call time starts after the model and images are loaded. It includes compiling or restoring, CUDA graph capture and the call itself.
- Warm speed did not change. All six restored warm medians were within 1.5% of the clean ones.
- Outputs did not match across processes. Actions, standard deviations and costs differed in every cross-process comparison. Two clean builds also disagreed with each other.
- Largest action difference: 0.67 between a restored and a clean build.
- We keep the warm, resident 30-round BF16 planner. This test did not check task success after a restore.

Source revision `1228a28`, PyTorch 2.8.0+cu128. Code: [restart.py](restart.py)

## How it works

1. A primer process starts with an empty cache, runs the first call and saves the cache. Its first call took 299.7 s. The saved cache held 5,379 files (about 142 MB).
2. Four fresh processes then run in the order clean, restored, restored, clean.
3. Each restored process gets its own copy of the primer's cache at the same path. Each clean process starts with an empty cache.
4. Each process times the first call on scene 12, then 25 warm calls on each of scenes 12, 6 and 20.
5. Each process saves its timings and its plans (actions, standard deviations and costs).

Pass rules: the restored first call is faster in both pairs, outputs match byte for byte, and each restored warm median is within 3% of its clean pair. Only restore caches you built yourself for the same code, software, GPU and weights.

The cache settings follow the [PyTorch caching guide](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_configuration_tutorial.html) and the [PyTorch 2.8 Inductor config](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/_inductor/config.py).

## Run it

On one NVIDIA L4 with the pinned model, PyTorch 2.8 and Triton:

```bash
python studies/cold_start/restart.py run --cache-root /tmp --output /tmp/planner-restart-results --max-seconds 1680 --parent-if-seconds 420
python studies/cold_start/restart.py summarize --output /tmp/planner-restart-results
python -m unittest discover -s studies/cold_start -p test_restart.py
```
