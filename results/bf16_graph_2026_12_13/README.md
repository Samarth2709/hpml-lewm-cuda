# BF16 graph replay on Intel Arc 140V

Jivin ran this experiment on an Intel Arc 140V GPU. It records the BF16 planner's work once as a graph and replays it on later calls. A full planning call dropped from 2,394-2,426 ms to 470-474 ms, about 5.1x faster, with the same plans. It is opt-in. The NVIDIA L4 results and default planners do not change.

![Warm speed ratios and paired 95% confidence intervals](arc_speedups.png)

## Result

The reference is the safe BF16 planner at development commit `07d8442`. A call copies two images to the GPU, encodes them, runs 30 CEM rounds (300 candidates, horizon 5) and copies the plan back. Times are medians. Brackets are paired 95% intervals.

| Scene | Reference | Encoder replay only | Encoder + search replay | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 12 | 2421.8 ms | 2395.3 ms | 474.2 ms | 5.11x [5.01, 5.30] |
| 6 | 2426.4 ms | 2409.2 ms | 469.6 ms | 5.17x [5.12, 5.29] |
| 20 | 2394.3 ms | 2368.8 ms | 474.1 ms | 5.05x [4.98, 5.11] |

- Almost all of the gain comes from replaying the search. Replaying the encoder alone does not pass the timing check.
- Once the search is replayed, adding encoder replay gives another 1.05x to 1.07x.
- On the 288-episode task check, both planners solved 198 of 288. Every plan matched (576 plan hashes).
- The first call took 6.1 s for the reference and 4.3 s with replay. That is one sample each, so it does not show a start-up gain.

## How it was measured

- Per scene: 3 warm-up calls, then 25 timed calls per planner in shuffled order.
- Timing waits for the GPU to finish before and after each call. Plans are checked outside the timer.
- Pass rule: the lower bound of the speedup interval is above 1.01, and p95 latency is lower, on every scene.
- All results come from one device, so the intervals do not cover other machines.

Data: [timings](arc_timing.json) · [search control](arc_search_control.json) · [all episodes](arc_eval96.json) · [summary](arc_summary.json) · [environment](arc_environment.json)

## How it works

The policy is `optimized_tree_bf16_safe_hoist_merge_xpu_graph`. It captures the two image calls and one search round, then replays the round 30 times. Random noise is still drawn outside the graph, so the seeds give the same plans. Buffers are reused between calls.

The NVIDIA planner already graphs the full search. An encoder-graph version for CUDA exists (`optimized_tree_bf16_safe_hoist_merge_encoder_graph`) but has not been tested on an L4. The Arc speedups do not predict the L4 gain.

Code: [graph replay](../../lewm/bf16_replay.py) · [tests](../../lewm/test_bf16_replay.py) · [benchmark](../../tools/verify_bf16_graph.py) · [audit](../../tools/audit_bf16_graph.py)

## Reproduce

The saved runs used Python 3.10.11, PyTorch 2.14.0+xpu, NumPy 2.2.6 and Pymunk 7.2.0. Use a separate environment with these versions. The model loader checks the weights and test set against pinned hashes.

Recompute the summary and redraw the figure:

```bash
python tools/audit_bf16_graph.py
python tools/plot_bf16_graph.py
python tools/build_dashboard.py
```

New Arc run (Bash, fresh output folder):

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
for mode in quality cold-parent cold-candidate timing search-control; do
  key=${mode//-/_}
  if [ "$mode" = quality ]; then key=eval96; fi
  python tools/verify_bf16_graph.py --device xpu --mode "$mode" --output ".runs/arc/arc_$key.json" || exit 1
done
python tools/audit_bf16_graph.py --folder .runs/arc
```

New NVIDIA run, in the [Linux environment](../../lewm/requirements.txt) with CUDA compilation on. The audit fails on missing data or any plan mismatch.

```bash
unset TORCH_COMPILE_DISABLE TORCHDYNAMO_DISABLE
python -m pytest -q lewm/test_bf16_replay.py
for mode in quality cold-parent cold-candidate timing; do
  key=${mode//-/_}
  if [ "$mode" = quality ]; then key=eval96; fi
  python tools/verify_bf16_graph.py --device cuda --mode "$mode" --output ".runs/cuda/cuda_$key.json" || exit 1
done
python tools/audit_bf16_graph.py --device cuda --folder .runs/cuda
```
