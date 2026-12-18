"""Replay the December Intel Arc checks on the portable planner implementations."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

# The archived Arc run used eager operators. CUDA graphs require their own benchmark.
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lewm"))

import evaluate as evaluation  # The simulator must be imported before torch.
import benchmark
import model as native
import numpy as np
import optimized
import torch


CONFIGS = ("baseline", "optimized", "optimized_tree", "optimized_tree_fp32_graph",
           "optimized_tree_fp16_safe", "optimized_tree_bf16_safe", "fast_search_bf16_safe")


def timings(model):
    pair = native.image_pair(12)
    data = {name: {"samples_ms": []} for name in CONFIGS}
    rng = random.Random(47)
    for sweep in range(6):
        order = list(CONFIGS)
        rng.shuffle(order)
        for name in order:
            torch.xpu.synchronize()
            start = time.perf_counter()
            output = benchmark.run(model, pair, 47, name)
            torch.xpu.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            plan = output["actions"]
            if not torch.isfinite(plan).all():
                raise ValueError(f"Nonfinite plan from {name}")
            if sweep:
                data[name]["samples_ms"].append(elapsed)
            else:
                data[name].update(warmup_ms=elapsed, plan=plan.tolist(),
                                  rounds=int(output.get("rounds_run", native.ROUNDS)))
    return dict(compiler="disabled", scene=12, seed=47, warmups=1, repeats=5, configs=data)


def paired_quality(model):
    pair = native.image_pair(12)
    with torch.inference_mode():
        flat = benchmark.run(model, pair, 47, "baseline")["actions"]
        same = benchmark.run(model, pair, 47, "optimized")["actions"]
        tree = benchmark.run(model, pair, 47, "optimized_tree")["actions"]
        control = native.request(model, *pair, 47, optimized.rollout, optimized.tree_plan("late", "xpu"))["actions"]
    comparisons = {"flat_vs_same_max_abs": (flat - same).abs().max().item(),
                   "shared_vs_independently_evaluated_tree_max_abs": (tree - control).abs().max().item()}
    scale, offset = evaluation.load_normalization()
    rows = [0, 24, 48, 72]
    records = []
    simulator = evaluation.create_simulator()
    try:
        with np.load(native.asset(evaluation.SETS["eval96"][0])) as data:
            for row in rows:
                for name in CONFIGS:
                    if name == "optimized_tree_fp32_graph":
                        continue  # This CUDA graph alias uses portable FP32 on Intel.
                    state = evaluation.start_episode(simulator, data, row)
                    for replan in range(2):
                        outputs = benchmark.run(model, evaluation.planner_pair(state), 42 + replan, name)
                        evaluation.execute_plan(state, outputs["actions"][0], scale, offset)
                    records.append(evaluation.episode_record(state, row, 42, name))
    finally:
        simulator.close()
    return dict(comparisons=comparisons, records=records, compiled=False, rows=rows, seed=42)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("timing", "quality"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.xpu.is_available():
        parser.error("A PyTorch XPU runtime and Intel GPU are required")
    model = native.load_model("xpu")
    data = timings(model) if args.mode == "timing" else paired_quality(model)
    data.update(device=torch.xpu.get_device_name(), torch=torch.__version__)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
