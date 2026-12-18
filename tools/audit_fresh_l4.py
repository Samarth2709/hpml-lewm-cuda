"""Recalculate the six same-budget comparisons and both official cohorts for the new BF16 policy."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.l4_evidence import FOLDER, read_l4


def read(path):
    return json.loads(path.read_bytes())


def timing(reference, candidate):
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(candidate, dtype=float)
    if (ref.ndim != 1 or ref.size == 0 or ref.shape != cur.shape or
            not np.all(np.isfinite([ref, cur])) or np.any(ref <= 0) or np.any(cur <= 0)):
        raise ValueError("Unexpected timing inputs")
    draws = np.random.default_rng(20261109).integers(0, len(ref), (10000, len(ref)))
    ratios = np.median(ref[draws], axis=1) / np.median(cur[draws], axis=1)
    return dict(n=len(ref), baseline_ms=float(np.median(ref)), median_ms=float(np.median(cur)),
                p95_ms=float(np.percentile(cur, 95)), speedup=float(np.median(ref) / np.median(cur)),
                speedup_ci=np.percentile(ratios, [2.5, 97.5]).tolist())


def compare_quality(baseline, candidate):
    def keyed(rows):
        if any(r["success"] not in (True, False) for r in rows):
            raise ValueError("Expected binary episode outcomes")
        pairs = {(r["row"], r["seed"]): int(r["success"]) for r in rows}
        if len(pairs) != 288 or len(rows) != 288:
            raise ValueError("Expected 288 unique episode and seed pairs")
        return pairs

    ref, cur = keyed(baseline), keyed(candidate)
    keys = [(row, seed) for row in range(96) for seed in (42, 43, 44)]
    if ref.keys() != set(keys) or cur.keys() != ref.keys():
        raise ValueError("Expected the same 96 episode rows and all three solver seeds")
    diff = np.array([cur[k] - ref[k] for k in keys]).reshape(96, 3)
    cluster_means = diff.mean(axis=1)
    draw = np.random.default_rng(20261110).integers(0, 96, (10000, 96))
    interval = np.percentile(cluster_means[draw].mean(axis=1), [2.5, 97.5])
    return dict(reference_wins=sum(ref.values()), wins=sum(cur.values()), n=288, clusters=96,
                change_pp=float(100 * diff.mean()), ci_pp=(100 * interval).tolist(),
                gained=int((diff == 1).sum()), lost=int((diff == -1).sum()), passes=bool(interval[0] > -0.075))


PARENT = "optimized_tree_bf16_safe"
CANDIDATE = "optimized_tree_bf16_safe_hoist_merge"
SCENES = ((12, 47), (6, 42), (20, 44))
RUNS = {
    "n": ("hoist_eval96", ("hoist_development", "hoist_holdout_6", "hoist_holdout_20")),
    "i": ("hoist_confirmation_quality", tuple(f"hoist_confirmation_latency_{s}" for s in (12, 6, 20))),
}


def policies(records):
    if isinstance(records, dict):
        return records
    groups = {}
    for record in records:
        groups.setdefault(record["policy"], []).append(record)
    return groups


def analyze(repo):
    fresh = FOLDER / "modal"
    archived = policies(read(repo / "results/aws_tuning/2026-12-02_quality_288_episodes/eval96_final.json")["records"])
    result = {}
    outcomes = {}
    device_ids = set()
    assets = {}
    for label, (cohort, scenes) in RUNS.items():
        directory = fresh / label
        environment = read_l4(repo, directory / "environment.json")
        if environment["name"] != "NVIDIA L4" or not environment["device_uuid_sha256"]:
            raise ValueError(f"Expected an identified NVIDIA L4 for launch {label}")
        device_ids.add(environment["device_uuid_sha256"])
        assets[label] = {name: environment["asset_sha256"][name] for name in
                         ("weights.pt", "development_scenes.npz", "pusht_96_episode_evaluation_cohort.npz")}
        stats = {}
        for filename, (scene, seed) in zip(scenes, SCENES):
            run = read_l4(repo, directory / f"{filename}.json")
            if (run["scene"], run["seed"]) != (scene, seed) or run["reference_config"] != PARENT:
                raise ValueError(f"Unexpected scene, seed or parent in {filename}")
            raw = run["raw_ms"]
            measured = timing(raw[PARENT], raw[CANDIDATE])
            measured["parent_p95_ms"] = float(np.percentile(raw[PARENT], 95))
            if measured["n"] != 25 or not all(
                run["results"][p]["used_compile"] and run["results"][p]["rounds_mean"] == 30
                for p in (PARENT, CANDIDATE)
            ):
                raise ValueError(f"Expected 25 compiled, 30-round comparisons in {filename}")
            stats[str(run["scene"])] = measured
        evaluation = read_l4(repo, directory / f"{cohort}.json")
        if (evaluation["set"], evaluation["episodes"], evaluation["seeds"], evaluation["margin"]) != (
            "eval96", 96, [42, 43, 44], 0.075
        ):
            raise ValueError(f"Unexpected evaluation cohort or quality margin in {cohort}")
        groups = policies(evaluation["records"])
        outcomes[label] = {(r["row"], r["seed"]): r["success"] for r in groups[CANDIDATE]}
        source = "fresh" if label == "i" else "archived"
        if source == "fresh" and "baseline" not in groups:
            raise ValueError(f"Missing same-device strict baseline in {cohort}")
        strict = groups["baseline"] if source == "fresh" else archived["baseline"]
        gates = {"vs_parent": compare_quality(groups[PARENT], groups[CANDIDATE]),
                 "vs_strict": compare_quality(strict, groups[CANDIDATE])}
        result[label] = {
            "scenes": stats, "quality": gates, "strict_reference": source,
            "timing_passed": len(stats) == 3 and all(v["speedup_ci"][0] > 1.01
                              and v["p95_ms"] < v["parent_p95_ms"] for v in stats.values()),
            "quality_passed": all(v["passes"] and v["wins"] >= v["reference_wins"] for v in gates.values()),
        }
    if len(device_ids) != 2 or assets["n"] != assets["i"] or outcomes["n"].keys() != outcomes["i"].keys():
        raise ValueError("Expected two physical L4s with identical inputs and paired episode IDs")
    flips = sum(value != outcomes["i"][key] for key, value in outcomes["n"].items())
    return {"parent": PARENT, "candidate": CANDIDATE, "arithmetic": "safe BF16", "rounds": 30,
            "launches": result, "cross_launch_candidate_outcome_changes": flips,
            "passes_both_launches": all(v["timing_passed"] and v["quality_passed"] for v in result.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = analyze(Path(__file__).resolve().parents[1])
    serialized = json.dumps(data, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
