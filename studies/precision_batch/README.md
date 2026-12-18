# Batched BF16 planning

This opt-in experiment serves several planning calls together with the safe BF16 planner (`fast_search_bf16_safe`). Each call in a batch is a "root". Every root keeps its own images, random generator, elites, mean and standard deviation. The search is unchanged: 300 candidates, 30 elites, 20 CEM rounds, the late tree, and FP32 action encoder and output head.

There are three ways to serve R calls:

| Policy | What it does |
| --- | --- |
| `fast_search_bf16_safe_serial` | Runs the single-call planner R times in a row. This is the control. It returns all plans after the last call ends. |
| `fast_search_bf16_safe_batched` | Compiles one round for R roots and replays all 20 rounds in one CUDA graph. |
| `fast_search_bf16_safe_streams` | Two calls only. Each gets its own single-root CUDA graph and CUDA stream. Both calls are queued before any result is copied back. |

This folder reports one result, the operator check below. The timing and task commands are here so the batched policies can be tested on an L4.

## Operator check on the L4 (11 December 2026)

Command:

```bash
python studies/precision_batch/check_operators.py --device cuda --output .runs/precision_operators.json
```

- Run on PyTorch 2.8.0+cu128 at source revision `e15e4a4`.
- With two different PushT inputs, each root drew the same random numbers as its own single call in all 20 rounds.
- Swapping the order of the images and seeds swapped the outputs of a full CEM update. The difference was exactly zero for latents, actions, standard deviations and cost.
- For the 30-round BF16 planner, computing conditioning once turned five action-encoder calls into one call on 480 action blocks. The relative L2 difference in 300 predicted latents was 0.00026, below the 0.0078 limit.
- This check covers one rollout and one CEM update. It does not measure speed or task success.

## Time the batched planner

From the repository root, with the checkpoint and simulator installed:

```bash
python lewm/throughput.py --device cuda --batch-sizes 2 4 --scenes 6 12 20 \
  --configs fast_search_bf16_safe_serial fast_search_bf16_safe_batched \
  --baseline fast_search_bf16_safe_serial --reference fast_search_bf16_safe_serial \
  --check-roots-single --single-truth fast_search_bf16_safe --check-permutation \
  --warmups 3 --repeats 25 --sustained-seconds 20 --output .runs/bf16_batch.json
```

In the output file:

- `pooled` has batch latency, throughput and a paired interval against serial service.
- `sustained` counts calls finished in a back-to-back run.
- `checks` has the largest difference of each root against its own single call, and after reversing the batch order.
- Read the `failed` section first. Use a batch size only if `permuted_root_within_tolerance` is true for every scene.

## Check task success

Run the 288-episode task check at each batch size:

```bash
for r in 2 4; do
  python lewm/evaluate.py --device cuda --set eval96 --no-controls --batch-size "$r" \
    --policies fast_search_bf16_safe --batch-policies fast_search_bf16_safe_batched \
    --output ".runs/bf16_batch_eval_r${r}.json"
done
```

Compare the paired success rates and their interval over 96 start states and 3 seeds.

## Two streams

To test `fast_search_bf16_safe_streams`, run the timing command with `--batch-sizes 2` and put `fast_search_bf16_safe_streams` in place of `fast_search_bf16_safe_batched`. It passes if:

- `used_compile`, `all_root_fields_within_tolerance` and `permuted_root_within_tolerance` are true on every scene (tolerance 1e-5);
- the lower bound of the speedup interval is at least 1.01, and batch p95 improves.

Then run the task check with `--batch-size 2 --batch-policies fast_search_bf16_safe_streams`.

The 30-round hoisted tree has the same two-stream test. Use `optimized_tree_bf16_safe_hoist_merge_serial` and `optimized_tree_bf16_safe_hoist_merge_streams` as configs, with the serial one as baseline and reference, and `--single-truth optimized_tree_bf16_safe_hoist_merge`. For the task check pass `--policies baseline optimized_tree_bf16_safe_hoist_merge --batch-size 2 --batch-policies optimized_tree_bf16_safe_hoist_merge_streams`.

Earlier runs at `71e966a` and `f09c7cf` compiled the serial control and the single-call planner separately, so their quality numbers differ. To compare them on the original code, run `studies/precision_batch/check_stream_replay.py` at `732f296`.
