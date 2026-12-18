# Reusing the goal encoding and staging inputs across replans

In PushT the goal image stays the same while the robot replans. The FP32 graph planner still encodes the current image and the goal image together on every call. This experiment tests two ways to make the two calls of an episode faster without changing the encoder output.

## Result (11 December 2026)

Neither change is worth adding to the planner. Staging inputs sped up the encoder by 3.7% on the L4, but the full planning call did not get faster.

| Device and work timed | Change | Before | After | Speedup [95% interval] | Passed? |
| --- | --- | ---: | ---: | --- | --- |
| NVIDIA L4, two encoder calls | Stage inputs | 13.06 ms | 12.60 ms | 1.037x [1.034, 1.039] | Yes |
| NVIDIA L4, two full planning calls | Stage inputs | 297.9 ms | 297.5 ms | 1.001x [0.99998, 1.003] | No |
| Intel Arc 140V, two encoder calls | Reuse goal | 16.64 ms | 15.99 ms | 1.041x [0.9997, 1.099] | No |

- On the L4, both changes passed the first screen alone. Adding goal reuse on top of staging did not pass.
- On the held-out scenes, staging gave exactly the same actions, standard deviations and costs on both calls.
- The Intel run shared its machine with CPU tests, so its timing is noisy.
- Each interval covers 48 paired timings over three scenes.
- Our final I45 and T29 planners already stage inputs this way inside their graphed encoder ([`_stage_images`](../../lewm/cuda_planner.py#L1201)). In the [I45 profile](../../results/profiles/after_final_latency/bottleneck_table.md), matrix multiplies take 72.4 ms per call, 86.9% of GPU kernel time.

Data: `encoder_search_l4.json` in [measurements.zip](../../results/independent_2026_12_11/measurements.zip)

## The two changes

| Name | What it does |
| --- | --- |
| `reuse_goal` | Keep the goal encoding from the first call of an episode. The second call encodes only the new image. A new episode starts with an empty cache. |
| `stage_inputs` | Copy both images straight into one reusable GPU buffer, instead of joining them on the CPU first. |
| `reuse_goal+stage_inputs` | Both changes together. |

## How it was measured

- Scenes 1, 5 and 9 are for the search. Scenes 13, 17 and 21 are held out for one final check.
- Each change is first timed alone against the baseline. The best one is then combined with the other.
- A change passes if the lower bound of its 95% speedup interval is above 1.01.
- 16 paired repeats per scene, in shuffled order. The model stays loaded, and warm-up and graph capture happen before timing.
- Every encoding is checked against a fresh single-image call (tolerance about 1e-5). The planner check also compares actions, standard deviations and costs (tolerance 1e-5).
- This checks plans on saved images only. It does not run the task simulator.

## Run it

From the repository root, with the inference environment and pinned PushT checkpoint:

```bash
python -m pytest -q studies/goal_encoder_reuse/test_search.py lewm/test_precision_track.py
python studies/goal_encoder_reuse/run.py --device cuda --planner --output .runs/goal-encoder-cuda.json
```

Use `--device cpu` or `--device xpu` for the encoder study alone. The `--planner` study needs CUDA and uses the `optimized_tree_fp32_graph` config with the same 30-round search.
