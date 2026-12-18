"""Search two compatible encoder edits on a resident, pretrained LeWorldModel."""
import argparse
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lewm"))
import model as M
import precision_track as PT
import stats
from vendor.encoder import preprocess


TRAIN = (1, 5, 9)
HOLDOUT = (13, 17, 21)
BASE = "joint"
EDITS = ("reuse_goal", "stage_inputs")
COMBINED = "reuse_goal+stage_inputs"
MIN_GAIN = 1.01
LATENT_ATOL = 1e-5
PLAN_ATOL = 1e-5


class EpisodeEncoder:
    """One immutable goal for one episode. Create a new session when the goal changes."""

    def __init__(self, model, device, goal, config, buffer):
        self.model = model
        self.device = device
        self.goal = goal
        self.reuse_goal = "reuse_goal" in config.split("+")
        self.stage_inputs = "stage_inputs" in config.split("+")
        self.buffer = buffer
        self.target = None

    def __call__(self, current):
        if self.target is None:
            if self.stage_inputs:
                self.buffer[:1].copy_(current, non_blocking=True)
                self.buffer[1:].copy_(self.goal, non_blocking=True)
                images = self.buffer
            else:
                images = torch.cat((current, self.goal)).to(self.device, non_blocking=True)
            embs = self.model.encode({"pixels": images})["emb"].float()
            target = embs[1:2, -1]
            if self.reuse_goal:
                self.target = target
            return embs[:1], target
        image = current.to(self.device, non_blocking=True)
        return self.model.encode({"pixels": image})["emb"].float(), self.target


def sync(device):
    if device.type in ("cuda", "xpu"):
        getattr(torch, device.type).synchronize(device)


def frames(scene, pixels):
    images = preprocess(pixels[3 * scene:3 * scene + 3])
    first, second, goal = [row[None, None] for row in images]
    if torch.equal(first, second):
        raise ValueError(f"Identical observation frames in scene {scene}")
    return first, second, goal


class ResidentWorker:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.buffer = torch.empty((2, 1, 3, 224, 224), device=device)

    def replay(self, config, inputs, search=None):
        first, second, goal = inputs
        session = EpisodeEncoder(self.model, self.device, goal, config, self.buffer)
        outputs = []
        for seed, obs in enumerate((first, second), start=47):
            if search is not None and config == BASE:
                outputs.append(search.request(obs, goal, seed))
            else:
                z, target = session(obs)
                if search is None:
                    outputs.append((z, target))
                else:
                    outputs.append(search.request_latents(z, target, seed))
        return outputs

    def operator_check(self, config, cases):
        worst = 0.0
        for inputs in cases.values():
            refs = [self.model.encode({"pixels": frame.to(self.device)})["emb"].float()
                    for frame in inputs]
            tested = self.replay(config, inputs)
            for (z, goal), truth in zip(tested, refs[:2]):
                for actual, expected in [(z, truth), (goal, refs[2][:, -1])]:
                    if actual.shape != expected.shape or not torch.isfinite(actual).all():
                        return {"passed": False, "reason": "shape or finite check failed"}
                    absolute = (actual - expected).abs().max().item()
                    scaled = absolute / max(1.0, expected.abs().max().item())
                    worst = max(worst, scaled)
        return {"passed": worst <= LATENT_ATOL, "max_scaled_abs": worst}


def interleave(worker, cases, configs, repeats, seed, search=None):
    rng = random.Random(seed)
    for config in configs:
        for inputs in cases.values():
            worker.replay(config, inputs, search)
    sync(worker.device)
    samples = {config: [] for config in configs}
    order_log = []
    for _ in range(repeats):
        scenes = list(cases)
        rng.shuffle(scenes)
        for scene in scenes:
            order = list(configs)
            rng.shuffle(order)
            order_log.append({"scene": scene, "order": order})
            for config in order:
                sync(worker.device)
                start = time.perf_counter_ns()
                worker.replay(config, cases[scene], search)
                sync(worker.device)
                samples[config].append((time.perf_counter_ns() - start) / 1e6)
    return {"samples_ms": samples, "measurement_order": order_log}


def gate(batch, parent, child, checks):
    samples = batch["samples_ms"]
    ratio = stats.bootstrap_speedup_ci(samples[parent], samples[child], seed=20261211)
    return {"parent": parent, "candidate": child, "operator": checks[child],
            "speedup": ratio, "passed": checks[child]["passed"] and ratio["ci"][0] > MIN_GAIN}


def search_encoders(worker, train, holdout, repeats):
    checks = {cfg: worker.operator_check(cfg, train) for cfg in (BASE, *EDITS, COMBINED)}
    if not checks[BASE]["passed"]:
        raise RuntimeError(f"Baseline failed independent operator check: {checks[BASE]}")
    first = interleave(worker, train, [BASE, *EDITS], repeats, 31)
    single = [gate(first, BASE, edit, checks) for edit in EDITS]
    passed = [entry for entry in single if entry["passed"]]
    parent = max(passed, key=lambda entry: entry["speedup"]["ratio"])["candidate"] if passed else BASE
    second = interleave(worker, train, [parent, COMBINED], repeats, 32)
    merged = gate(second, parent, COMBINED, checks)
    finalist = COMBINED if merged["passed"] else parent
    hold_checks = {cfg: worker.operator_check(cfg, holdout) for cfg in dict.fromkeys([BASE, finalist])}
    if not hold_checks[BASE]["passed"]:
        raise RuntimeError(f"Held-out baseline failed: {hold_checks[BASE]}")
    final = interleave(worker, holdout, list(hold_checks), repeats, 33)
    decision = gate(final, BASE, finalist, hold_checks)
    return {"training_singles": first, "single_gates": single, "combination_test": second,
            "combination_gate": merged, "held_out": final, "held_out_gate": decision,
            "finalist": finalist, "retained": finalist if decision["passed"] else BASE}


def planner_check(worker, cases, config, repeats):
    search = PT.CompiledPrecisionCUDARunner(worker.model, precision="fp32")
    errors = []
    for inputs in cases.values():
        ref = worker.replay(BASE, inputs, search)
        actual = worker.replay(config, inputs, search)
        differences = [(cand[key] - truth[key]).abs().max().item()
                       for cand, truth in zip(actual, ref) for key in ("actions", "std", "cost")]
        errors.append(max(differences) if np.isfinite(differences).all() else None)
    timing = interleave(worker, cases, list(dict.fromkeys([BASE, config])), repeats, 34, search)
    quality = {config: {"passed": all(v is not None and v <= PLAN_ATOL for v in errors),
                        "max_abs_per_scene": errors}}
    return {"timing": timing, "candidate_gate": gate(timing, BASE, config, quality),
            "rounds": search.max_rounds, "compiled_round": search.used_compile}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=["cuda", "xpu", "cpu"], default="cuda")
    ap.add_argument("--repeats", type=int, default=16)
    ap.add_argument("--planner", action="store_true", help="Also measure a pair of complete CUDA tree-planner requests")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.repeats < 2 or (args.planner and args.device != "cuda"):
        ap.error("Need >=2 repeats; --planner uses CUDA")
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with np.load(M.asset("development_scenes.npz")) as data:
        pixels = data["pixels"]
    train = {s: frames(s, pixels) for s in TRAIN}
    worker = ResidentWorker(M.load_model(device), device)
    holdout = {s: frames(s, pixels) for s in HOLDOUT}
    report = {"hardware": getattr(torch, device.type).get_device_name() if device.type != "cpu" else platform.processor(),
              "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda, "device": str(device),
              "checkpoint_sha256": M.SHA256["weights.pt"], "frame_fixture_sha256": M.SHA256["development_scenes.npz"],
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "train_scenes": TRAIN, "holdout_scenes": HOLDOUT, "repeats_per_scene": args.repeats,
              "min_lower_speedup": MIN_GAIN, "scaled_latent_tolerance": LATENT_ATOL,
              "plan_tolerance": PLAN_ATOL, "precision": "float32, TF32 disabled"}
    report["encoder"] = search_encoders(worker, train, holdout, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Encoder held-out gate", report["encoder"]["held_out_gate"], flush=True)
    if args.planner:
        report["planner"] = planner_check(worker, holdout, report["encoder"]["finalist"], args.repeats)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("Full planner held-out gate", report["planner"]["candidate_gate"], flush=True)


if __name__ == "__main__":
    main()
