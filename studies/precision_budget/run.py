"""Test shorter fixed CEM budgets using the repository's safe mixed-precision planner."""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

LEWM = Path(__file__).resolve().parents[2] / "lewm"
sys.path.insert(0, str(LEWM))

import evaluate as E
import benchmark as B
import model as M
import precision_track as PT
import stats as S
import torch

INCUMBENT = "fast_search_bf16_safe"
CANDIDATES = {
    "safe_bf16_18_rounds": ("bf16", 18),
    "safe_bf16_16_rounds": ("bf16", 16),
    "safe_fp16_20_rounds": ("fp16", 20),
    "safe_fp16_16_rounds": ("fp16", 16),
}


def register_candidates():
    for name, (precision, rounds) in CANDIDATES.items():
        spec = dict(PT.PRECISION_CONFIGS[INCUMBENT], precision=precision,
                    min_rounds=rounds, max_rounds=rounds)
        B.CONFIGS[name] = ("precision_track", spec, spec["layout"], True)


def quality(model, cohort, policies):
    name, rows, seeds = E.SETS[cohort]
    records = []
    with np.load(M.asset(name)) as archive:
        data = {k: archive[k] for k in ("states", "raw_actions")}
    for row in rows:
        for seed in seeds:
            for policy in policies:
                records.append(E.episode(data, row, policy, model, seed))
    return records


def paired_gate(records, cohort, reference, candidate):
    _, rows, seeds = E.SETS[cohort]
    expected = {(row, seed) for row in rows for seed in seeds}
    for name in (reference, candidate):
        keys = [(r["row"], r["seed"]) for r in records if r["policy"] == name]
        if len(keys) != len(expected) or set(keys) != expected:
            raise ValueError(f"Incomplete or duplicated {cohort} records for {name}")
    return S.quality_gate(records, reference, candidate)


def warm_timing(model, policies, scenes, repeats):
    rng = random.Random(20261211)
    samples = {}
    for scene in scenes:
        pair = M.image_pair(scene)
        by_policy = {p: [] for p in policies}
        for iteration in range(3 + repeats):
            order = list(policies)
            rng.shuffle(order)
            for policy in order:
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = B.run(model, pair, 47, policy)
                torch.cuda.synchronize()
                ms = 1000 * (time.perf_counter() - start)
                if iteration >= 3:
                    by_policy[policy].append(ms)
                if not all(torch.isfinite(result[k]).all().item() for k in ("actions", "std", "cost")):
                    raise ValueError(f"Nonfinite outputs from {policy}")
                if policy in CANDIDATES and result["rounds_run"] != CANDIDATES[policy][1]:
                    raise ValueError(f"Unexpected round count for {policy}")
                if result["actions"].shape != (1, M.HORIZON, M.ACTION_DIM):
                    raise ValueError(f"Unexpected action shape for {policy}")
        samples[str(scene)] = by_policy
    return samples


def timing_gate(samples, candidate):
    per_scene = {}
    for scene, group in samples.items():
        ref = group[INCUMBENT]
        cur = group[candidate]
        comparison = S.bootstrap_speedup_ci(ref, cur)
        comparison.update(incumbent_p95_ms=float(np.percentile(ref, 95)),
                          candidate_p95_ms=float(np.percentile(cur, 95)))
        per_scene[scene] = comparison
    passed = all(v["ci"][0] > 1.15 and v["candidate_p95_ms"] <= v["incumbent_p95_ms"]
                 for v in per_scene.values())
    return {"passed": passed, "scenes": per_scene}


def choose(development):
    eligible = [p for p, v in development.items() if v["timing"]["passed"]
                and v["quality"]["variant_successes"] >= v["quality"]["reference_successes"]]
    if not eligible:
        return None
    return max(eligible, key=lambda p: min(v["ratio"] for v in development[p]["timing"]["scenes"].values()))


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for planner timing")
    register_candidates()
    with PT.benchmark_reference_precision("cuda") as settings:
        model = M.load_model("cuda")
        policies = [INCUMBENT, *CANDIDATES]
        report = {"hardware": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                  "cuda": torch.version.cuda, "strict_reference": settings, "candidates": CANDIDATES,
                  "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "checkpoint_sha256": hashlib.sha256(Path(M.asset("weights.pt")).read_bytes()).hexdigest()}
        report["development_samples_ms"] = warm_timing(model, policies, (1, 5, 9), 15)
        report["compiled"] = {p: B._RUNNER_CACHE[(id(model), p, 1)].used_compile for p in policies}
        if not all(report["compiled"].values()):
            save(args.output, report)
            raise RuntimeError("A candidate or reference did not compile")
        save(args.output, report)
        print("Finished development timings", flush=True)
        records = quality(model, "dev24", policies)
        report["development_records"] = records
        scores = {p: {"timing": timing_gate(report["development_samples_ms"], p),
                      "quality": paired_gate(records, "dev24", INCUMBENT, p)} for p in CANDIDATES}
        report["development"] = scores
        winner = choose(scores)
        report.update(selected=winner, promoted=False)
        save(args.output, report)
        print("Selected on development:", winner, flush=True)
        if winner is None:
            return
        report["confirmation_samples_ms"] = warm_timing(model, [INCUMBENT, winner], (6, 12, 20), 30)
        report["confirmation_timing"] = timing_gate(report["confirmation_samples_ms"], winner)
        save(args.output, report)
        records = quality(model, "eval96", ["baseline", INCUMBENT, winner])
        gates = {r: paired_gate(records, "eval96", r, winner) for r in ("baseline", INCUMBENT)}
        report["confirmation_records"] = records
        report["confirmation_quality"] = gates
        report["promoted"] = report["confirmation_timing"]["passed"] and all(
            v["passed"] and v["variant_successes"] >= v["reference_successes"] for v in gates.values())
        save(args.output, report)
        print("Passed all promotion checks:", report["promoted"], flush=True)


if __name__ == "__main__":
    main()
