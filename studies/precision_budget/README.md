# Fewer rounds or lower precision for the BF16 planner

Can the safe BF16 planner run fewer CEM rounds, or use FP16, and still solve as many tasks? This experiment tests four cheaper versions against the current one.

## Result (11 December 2026)

No candidate passed. Every faster version solved fewer development episodes than the current planner, so we kept it.

| Planner | Arithmetic | Rounds | Successes (of 48) |
| --- | --- | ---: | ---: |
| Current (`fast_search_bf16_safe`) | BF16 | 20 | 33 |
| Candidate | BF16 | 18 | 32 |
| Candidate | BF16 | 16 | 30 |
| Candidate | FP16 | 20 | 30 |
| Candidate | FP16 | 16 | 27 |

- Both 16-round versions passed the speed check on all three scenes, but lost episodes.
- Because no candidate passed, none went on to the 288-episode task check.

## What stays the same

All versions keep the pretrained weights, the FP32 action encoder and prediction head, the 30-30-60-60-300 tree, 300 candidates, 30 elites and 5 action steps. Fewer rounds or FP16 can change the chosen actions, which is why task success is checked.

## Selection rules

1. Development: 15 paired timings per planner on scenes 1, 5 and 9, plus 48 PushT episodes from the development set.
2. A candidate is eligible if:
   - its speedup interval has a lower bound above 1.15 on every scene;
   - its p95 latency is no worse;
   - it solves at least as many episodes as the current planner.
3. The eligible candidate with the best worst-scene speedup goes on.
4. Confirmation: 30 paired timings on scenes 6, 12 and 20, then the 288-episode task check against both the strict FP32 baseline and the current planner. It must solve at least as many episodes as both and pass the 7.5-point quality check against both.

## Run it

From the repository root, in the CUDA and simulator environment:

```bash
python -m pytest -q studies/precision_budget/test_budget.py
python studies/precision_budget/run.py --output .runs/precision-budget.json
```

The candidates exist only inside this script. The script saves a checkpoint after each stage. `promoted: false` in the output means the current planner stays.
