"""Strict-FP32 throughput benchmark: one batched request serves R independent planning requests.

Request i of a batch with base scene s uses scene (s + i) % 24 and seed --seed + i. The timed call is
runner.request(pixels, goals, seeds), CPU images in and CPU plan out, synchronized before and after.
For each R, every config is cold-started, checked against single-request plans, warmed up, then timed
in a new shuffled order each repeat. Ratios are paired bootstrap ratios at the same R (> 1 means more
requests per second). A config that raises (for example out of memory) is recorded as failed for that R.
The persisting-L2 limit is device-wide, so each request first applies its own config's L2 policy.

Example:
  python throughput.py --configs baseline_compiled_batched optimized_tree_cuda_cond_merge_lt \\
      --batch-sizes 1 2 4 8 16 32 --scenes 12 3 --output ../results/tp/throughput.json
"""
import os
for flag in ('PYTORCH_MPS_FAST_MATH', 'TORCHINDUCTOR_USE_FAST_MATH', 'PYTORCH_ENABLE_MPS_FALLBACK'):
    os.environ.setdefault(flag, '0')  # strict FP32: no fast-math, no silent CPU fallback

import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
import traceback

import torch
import benchmark as B
import model as M
import profile_request as PR
import stats as S

DEFAULT_REFERENCE = 'optimized_tree_cuda_cond_merge_lt'
# Best exact single-request config. Its plans are the ground truth for --check-roots-single.
DEFAULT_SINGLE_TRUTH = 'optimized_tree_cuda_cond_enc_merge_lt'
DEFAULT_EXACT_TOLERANCE = 1e-5
DEFAULT_BATCH_SIZES = [1, 2, 4, 8]
SCENE_COUNT = 24
NOTE = ('Throughput numbers: one batched request serves R independent planning requests together. The batch '
        'latency is the time of the whole batched request, not the latency of one planning request.')
RATIO_NOTE = ('vs_baseline / vs_reference: paired bootstrap ratio median(other config batch ms) / median(this '
              'config batch ms) at the same R. It equals req/s(this) / req/s(other): > 1 means more requests/s.')
TIMING_BOUNDARY = ('one runner.request(pixels, goals, seeds) call: CPU images in, CPU plan out, device synchronized '
                   'before and after (benchmark.time_batch_request)')
INPUT_RULE = 'request i of a batch with base scene s: scene (s + i) % 24, seed --seed + i (benchmark.batch_inputs)'


# --------------------------------------------------------------------------------------------------
# Arguments and file names
# --------------------------------------------------------------------------------------------------

def sweep_choices():
    """Names accepted by --configs / --reference / --baseline: the batched baseline and every
    cuda_whole_graph config of benchmark.CONFIGS."""
    names = list(B.BATCH_ONLY_CONFIGS)
    for name, spec in B.CONFIGS.items():
        if spec[0] == 'cuda_whole_graph':
            names.append(name)
    return names


def build_parser():
    choices = sweep_choices()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', default='cuda')
    p.add_argument('--configs', nargs='+', type=B.resolve_config, choices=choices, default=None, metavar='CONFIG',
                   help='Configs to measure (default: --baseline and --reference). Choices: ' + ', '.join(choices))
    p.add_argument('--batch-sizes', type=int, nargs='+', default=list(DEFAULT_BATCH_SIZES),
                   help='Batch sizes R (requests served together).')
    p.add_argument('--scenes', type=int, nargs='+', default=[12],
                   help='Base scenes s (request i of a batch uses scene (s + i) %% 24).')
    p.add_argument('--seed', type=int, default=47)
    p.add_argument('--repeats', type=int, default=15)
    p.add_argument('--warmups', type=int, default=2)
    p.add_argument('--reference', type=B.resolve_config, choices=choices, default=DEFAULT_REFERENCE, metavar='CONFIG',
                   help='The current best config: vs_reference ratios and the all-roots exactness check.')
    p.add_argument('--baseline', type=B.resolve_config, choices=choices, default=B.BATCHED_BASELINE, metavar='CONFIG',
                   help='The matched batched baseline of the vs_baseline ratios.')
    p.add_argument('--bootstrap-resamples', type=int, default=10000)
    p.add_argument('--output', type=Path, required=True,
                   help='JSON path; a Markdown summary is written next to it with the same stem and .md.')
    p.add_argument('--recompile-limit', type=int, default=B.BATCH_SWEEP_RECOMPILE_LIMIT,
                   help="torch._dynamo.config.recompile_limit for the run (every config x R adds one compile).")
    p.add_argument('--sustained-seconds', type=float, default=0.0,
                   help='Back-to-back requests per config and R for this many seconds with nvidia-smi sampling '
                        '(0 = off).')
    p.add_argument('--check-roots', action=argparse.BooleanOptionalAction, default=True,
                   help='Compare every root of every config with the --reference config (default: on).')
    p.add_argument('--check-roots-single', action='store_true',
                   help='At R > 1, compare every root of every config with the single-request (R = 1) plan of '
                        '--single-truth on that root\'s own (scene, seed) (cold start only, untimed; default: off).')
    p.add_argument('--check-permutation', action='store_true',
                   help='Replay reversed images, goals and seeds and verify each output follows its root.')
    p.add_argument('--single-truth', type=B.resolve_config, choices=list(B.CONFIGS), default=DEFAULT_SINGLE_TRUTH, metavar='CONFIG',
                   help=f'Ground-truth single-request config of --check-roots-single (default: {DEFAULT_SINGLE_TRUTH}).')
    p.add_argument('--exact-tolerance', type=float, default=DEFAULT_EXACT_TOLERANCE,
                   help='Roots whose max |diff| vs the single truth is above this are listed as over tolerance '
                        f'(default: {DEFAULT_EXACT_TOLERANCE:g}).')
    p.add_argument('--probe-max-r', type=int, nargs='+', default=None, metavar='R',
                   help='Probe mode (no timing): for each config, try these R in increasing order and stop at '
                        'the first failure.')
    return p


def unique(values):
    """Copy of `values` without repeats (first-seen order kept)."""
    out = []
    for value in values:
        if value not in out:
            out.append(value)
    return out


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error('--repeats must be >= 1')
    if args.warmups < 0:
        parser.error('--warmups must be >= 0')
    if args.bootstrap_resamples < 1:
        parser.error('--bootstrap-resamples must be >= 1')
    if args.recompile_limit < 1:
        parser.error('--recompile-limit must be >= 1')
    if args.sustained_seconds < 0:
        parser.error('--sustained-seconds must be >= 0')
    if args.exact_tolerance < 0:
        parser.error('--exact-tolerance must be >= 0')
    for r in args.batch_sizes:
        if r < 1:
            parser.error(f'--batch-sizes must be >= 1, got {r}')
    if args.probe_max_r is not None:
        for r in args.probe_max_r:
            if r < 1:
                parser.error(f'--probe-max-r sizes must be >= 1, got {r}')
    for scene in args.scenes:
        if scene < 0 or scene >= SCENE_COUNT:
            parser.error(f'--scenes must be in 0..{SCENE_COUNT - 1}, got {scene}')
    if args.configs is None:
        args.configs = unique([args.baseline, args.reference])
    else:
        args.configs = unique(args.configs)
    args.batch_sizes = unique(args.batch_sizes)
    args.scenes = unique(args.scenes)
    return args


def args_record(args):
    """vars(args) with Paths as strings (JSON-safe)."""
    record = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            record[key] = str(value)
        else:
            record[key] = value
    return record


def markdown_path(output):
    """The Markdown summary next to the JSON: same stem, '.md'."""
    return Path(output).with_suffix('.md')


def sustained_csv_path(output, name, r):
    """nvidia-smi CSV of the sustained run of `name` at batch size r: <output stem>_smi_<config>_r<R>.csv."""
    output = Path(output)
    return output.parent / f'{output.stem}_smi_{name}_r{r}.csv'


# --------------------------------------------------------------------------------------------------
# GPU memory, failures and runner cleanup
# --------------------------------------------------------------------------------------------------

def mib(num_bytes):
    return num_bytes / (1024.0 * 1024.0)


def cuda_ready(device):
    return str(device).startswith('cuda') and torch.cuda.is_available()


def start_memory_window(device):
    """Reset the CUDA peak-memory counter. Returns the allocated MiB at this point (None without CUDA)."""
    if not cuda_ready(device):
        return None
    torch.cuda.reset_peak_memory_stats(device)
    return mib(torch.cuda.memory_allocated(device))


def memory_record(device, allocated_before):
    """Peak allocated and reserved MiB since start_memory_window (process-wide, so other live runners count).

    peak_increase_mib = peak - allocated_before is the part this build / request added.
    """
    record = dict(peak_allocated_mib=None, reserved_mib=None, allocated_before_mib=allocated_before,
                  peak_increase_mib=None)
    if not cuda_ready(device):
        return record
    peak = mib(torch.cuda.max_memory_allocated(device))
    record['peak_allocated_mib'] = peak
    record['reserved_mib'] = mib(torch.cuda.memory_reserved(device))
    if allocated_before is not None:
        record['peak_increase_mib'] = peak - allocated_before
    return record


def is_oom(exc):
    oom_type = getattr(torch.cuda, 'OutOfMemoryError', None)
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    return 'out of memory' in str(exc).lower()


def record_failure(failed, name, r, scene, stage, exc):
    """Print and record a config that raised at batch size r. Call it inside the `except` block."""
    trace = traceback.format_exc()
    print(trace, end='')
    print(f'[throughput] {name} R={r} scene {scene} ({stage}): FAILED {exc!r}', flush=True)
    per_config = failed.setdefault(name, {})
    per_config[str(r)] = dict(error=repr(exc), scene=scene, stage=stage, oom=is_oom(exc), traceback=trace)


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def free_runner(model, name, r):
    """Drop one cached runner and give its GPU memory back (call it outside any `except` block, so the
    exception and its frames are already gone)."""
    B.drop_runner(model, name, r)
    free_memory()


# --------------------------------------------------------------------------------------------------
# Summaries and paired ratios (pure functions, tested on CPU)
# --------------------------------------------------------------------------------------------------

def throughput_summary(samples, r, resamples):
    """S.summarize_timings of batch latencies plus p50 / req/s / ms per planning request."""
    summary = S.summarize_timings(samples, resamples=resamples)
    summary['batch_size'] = r
    summary['p50_ms'] = summary['median_ms']
    summary['throughput_req_s'] = r / (summary['median_ms'] / 1e3)
    summary['ms_per_request'] = summary['median_ms'] / r
    return summary


def paired_ratio(pooled, other, name, resamples):
    """Paired bootstrap ratio median(pooled[other]) / median(pooled[name]) with its 95% CI, or None when
    `other` is not among the pooled configs (absent or failed)."""
    if other is None or other not in pooled or name not in pooled:
        return None
    if len(pooled[other]) != len(pooled[name]):
        return None
    return S.bootstrap_speedup_ci(pooled[other], pooled[name], resamples=resamples)


def complete_configs(scene_samples, scenes, configs):
    """The configs (order kept) that have samples for every scene."""
    complete = []
    for name in configs:
        has_all = True
        for scene in scenes:
            if name not in scene_samples.get(scene, {}):
                has_all = False
        if has_all:
            complete.append(name)
    return complete


def pool_samples(scene_samples, scenes, configs):
    """{config: samples of every scene concatenated in `scenes` order} (repeat j of scene s stays paired)."""
    pooled = {}
    for name in configs:
        values = []
        for scene in scenes:
            values.extend(scene_samples[scene][name])
        pooled[name] = values
    return pooled


def pooled_point(scene_samples, scenes, configs, r, baseline, reference, resamples):
    """Pool every config that ran all scenes at batch size r and compare it with baseline and reference.

    scene_samples: {scene: {config: [batch ms, ...]}} (the samples of one repeat are paired across configs).
    Returns {config: throughput_summary + n_scenes + vs_baseline + vs_reference}; a ratio is None when that
    config is not pooled (absent or failed at this R).
    """
    complete = complete_configs(scene_samples, scenes, configs)
    pooled = pool_samples(scene_samples, scenes, complete)
    out = {}
    for name in complete:
        rec = throughput_summary(pooled[name], r, resamples)
        rec['scenes'] = list(scenes)
        rec['vs_baseline'] = paired_ratio(pooled, baseline, name, resamples)
        rec['vs_reference'] = paired_ratio(pooled, reference, name, resamples)
        out[name] = rec
    return out


def root_differences(actions, reference_actions):
    """Max |a - b| of every root's plan (actions: [R, horizon, action_dim])."""
    diffs = []
    for i in range(actions.shape[0]):
        diffs.append(float((actions[i] - reference_actions[i]).abs().max()))
    return diffs


def max_or_none(values):
    kept = []
    for value in values:
        if value is not None:
            kept.append(value)
    if not kept:
        return None
    return max(kept)


# --------------------------------------------------------------------------------------------------
# One batch size: cold starts, checks, paired timing, sustained run
# --------------------------------------------------------------------------------------------------

def single_plan(model, plan_cache, config, pair, scene, seed):
    """Single-request (R = 1) plan of `config` on (scene, seed). The plan does not depend on R or on the
    batched config, so it is computed once per (config, scene, seed) and reused."""
    key = (config, scene, seed)
    if key not in plan_cache:
        plan_cache[key] = B.run(model, pair, seed, config)
    return plan_cache[key]


def twin_plan(model, plan_cache, name, pair, scene, seed):
    """Single-request plan of root 0's twin config. Root 0 always uses (scene, seed), so the plan is computed
    once per (twin config, scene, seed) and reused for every R."""
    twin = B.single_request_twin(name)
    return single_plan(model, plan_cache, twin, pair, scene, seed)


def cold_start(model, name, r, inputs, device):
    """Build (on first use) + first batched request. Returns (runner, output, cold_start_ms, memory)."""
    allocated_before = start_memory_window(device)
    runner = B.get_batch_runner(model, name, r)
    B.apply_l2_policy(name, device, r)  # runner.request does not go through B.run
    B.sync(device)
    start = time.perf_counter()
    output = runner.request(*inputs)
    B.sync(device)
    cold_ms = (time.perf_counter() - start) * 1e3
    memory = memory_record(device, allocated_before)
    return runner, output, cold_ms, memory


def req0_check(model, name, r, output, pair, scene, seed, plan_cache):
    """Root 0 vs its single-request twin. Returns (max abs diff or None, error text or None)."""
    error = None
    try:
        single = twin_plan(model, plan_cache, name, pair, scene, seed)
    except Exception as exc:
        print(traceback.format_exc(), end='')
        error = repr(exc)
    if error is not None:
        twin = B.single_request_twin(name)
        # The twin's batch-1 runner may hold memory after a failed build. At R = 1 a whole-graph config is its
        # own twin (the same cached runner), so that runner is kept.
        if twin != name or r != 1:
            free_runner(model, twin, 1)
        return None, error
    diff = float((output['actions'][0:1] - single['actions']).abs().max())
    return diff, None


def cold_start_scene(model, r, scene, active, runners, inputs, pairs, args, point, failed, plan_cache):
    """Cold start + root-0 check of every active config for one scene. Returns {config: (output, cold ms)}.

    A config that raises is recorded in `failed`, removed from `active` and its runner is dropped.
    """
    device = args.device
    key = str(scene)
    results = {}
    for name in list(active):
        failed_here = False
        try:
            runner, output, cold_ms, memory = cold_start(model, name, r, inputs, device)
            permutation_diff = None
            if getattr(args, 'check_permutation', False) and r > 1:
                images, goals, seeds = inputs
                reverse = runner.request(images.flip(0), goals.flip(0), list(reversed(seeds)))
                permutation_diff = {
                    field: float((output[field] - reverse[field].flip(0)).abs().max())
                    for field in ('actions', 'std', 'cost')
                }
                if not all(math.isfinite(value) for value in permutation_diff.values()):
                    raise ValueError(f'Non-finite output in the root permutation check: {permutation_diff}')
        except Exception as exc:
            record_failure(failed, name, r, scene, 'cold_start', exc)
            failed_here = True
        if failed_here:
            active.remove(name)
            runners.pop(name, None)
            free_runner(model, name, r)
            continue
        runners[name] = runner
        results[name] = (output, cold_ms)
        record_l2_report(point, name, runner)
        memory['cold_start_ms'] = cold_ms
        point['memory'].setdefault(name, {'per_scene': {}})['per_scene'][key] = memory
        diff, error = req0_check(model, name, r, output, pairs[0], scene, args.seed, plan_cache)
        scene_checks = point['checks'].setdefault(name, {'per_scene': {}})['per_scene'].setdefault(key, {})
        scene_checks['req0_twin'] = B.single_request_twin(name)
        scene_checks['req0_max_abs_diff'] = diff
        if hasattr(runner, 'used_compile'):
            scene_checks['used_compile'] = bool(runner.used_compile)
        if permutation_diff is not None:
            scene_checks['permuted_root_max_abs_diff'] = permutation_diff
            scene_checks['permuted_root_tolerance'] = args.exact_tolerance
            scene_checks['permuted_root_within_tolerance'] = all(
                value <= args.exact_tolerance for value in permutation_diff.values())
        if error is not None:
            scene_checks['req0_error'] = error
        peak = memory['peak_allocated_mib']
        peak_text = '—' if peak is None else f'{peak:.0f} MiB peak'
        print(f'[throughput] {name} R={r} scene {scene}: cold start {cold_ms:.1f} ms, {peak_text}, '
              f'req0 diff {diff}', flush=True)
    return results


def record_l2_report(point, name, runner):
    """Store the runner's l2_report in point['l2'][name] if it has an l2_persist0 budget (I45)."""
    budget = getattr(runner, 'l2_persist0', 0)
    if not isinstance(budget, int) or budget <= 0:
        return
    report = getattr(runner, 'l2_report', None)
    if report is None:
        return
    point.setdefault('l2', {})[name] = report


def reference_root_checks(point, scene, results, reference):
    """Every root of every config vs the reference config for the same inputs (reference itself: 0.0)."""
    if reference not in results:
        return
    key = str(scene)
    reference_actions = results[reference][0]['actions']
    for name, (output, _) in results.items():
        per_root = root_differences(output['actions'], reference_actions)
        scene_checks = point['checks'][name]['per_scene'][key]
        scene_checks['roots_reference'] = reference
        scene_checks['per_root_max_abs_diff_vs_reference'] = per_root
        scene_checks['roots_max_abs_diff_vs_reference'] = max(per_root)


def check_layout(name):
    """Tree layout of the single-request search of `name` (the batched baseline: baseline_compiled, None)."""
    twin = B.single_request_twin(name)
    if twin in B.PRECISION_SERVING_PARENTS.values():
        return B.CONFIGS[twin][2]
    return B.config_layout(twin)


def single_truth_plans(model, plan_cache, truth, scene, pairs, seeds):
    """The truth's single-request plan of every root (root i: scene (scene + i) % 24, seed seeds[i])."""
    plans = []
    for i in range(len(pairs)):
        root_scene = (scene + i) % SCENE_COUNT
        plans.append(single_plan(model, plan_cache, truth, pairs[i], root_scene, seeds[i]))
    return plans


def compute_truth_plans(model, plan_cache, truth, scene, pairs, seeds, active):
    """single_truth_plans, untimed (cold start). Returns (plans or None, error text or None).

    The truth's batch-1 runner is freed afterwards (so it does not stay allocated while the configs are
    timed) unless it worked and is the root-0 twin runner of an active config (the req0 check of the next
    scene needs it). It is never a timed runner: this runs at R > 1 only, timed runners are batch-R runners.
    """
    plans = None
    error = None
    try:
        plans = single_truth_plans(model, plan_cache, truth, scene, pairs, seeds)
    except Exception as exc:
        print(traceback.format_exc(), end='')
        error = repr(exc)
    twins = []
    for name in active:
        twins.append(B.single_request_twin(name))
    if error is not None or truth not in twins:
        free_runner(model, truth, 1)
    return plans, error


def single_truth_root_checks(model, point, scene, results, pairs, seeds, active, args, plan_cache):
    """Every root of every config vs the single-request plan of args.single_truth on that root's own inputs.

    Only search-equivalent configs (same tree layout as the truth) are compared; the others get null values
    and a reason. A root whose max |diff| is above args.exact_tolerance is listed as over tolerance.
    """
    truth = args.single_truth
    truth_layout = check_layout(truth)
    key = str(scene)
    plans = None
    error = None
    tried = False
    for name, (output, _) in results.items():
        scene_checks = point['checks'][name]['per_scene'][key]
        scene_checks['roots_single_truth'] = truth
        scene_checks['per_root_max_abs_diff_vs_single_truth'] = None
        scene_checks['roots_max_abs_diff_vs_single_truth'] = None
        scene_checks['roots_over_tolerance_vs_single_truth'] = None
        scene_checks['roots_vs_single_truth_reason'] = None
        layout = check_layout(name)
        if layout != truth_layout:
            scene_checks['roots_vs_single_truth_reason'] = (
                f'tree layout {layout!r} differs from the truth layout {truth_layout!r} (not search-equivalent)')
            continue
        if not tried:
            plans, error = compute_truth_plans(model, plan_cache, truth, scene, pairs, seeds, active)
            tried = True
        if error is not None:
            scene_checks['roots_vs_single_truth_reason'] = f'single truth failed: {error}'
            continue
        per_root = []
        for i in range(len(plans)):
            diff = (output['actions'][i:i + 1] - plans[i]['actions']).abs().max()
            per_root.append(float(diff))
        over = []
        for i in range(len(per_root)):
            if per_root[i] > args.exact_tolerance:
                over.append(i)
        scene_checks['per_root_max_abs_diff_vs_single_truth'] = per_root
        scene_checks['roots_max_abs_diff_vs_single_truth'] = max(per_root)
        scene_checks['roots_over_tolerance_vs_single_truth'] = over
        if name in B.PRECISION_STREAM_CONTROLS:
            field_diffs = {
                field: root_differences(output[field], torch.cat([p[field] for p in plans]))
                for field in ('actions', 'std', 'cost')
            }
            scene_checks['per_root_field_diffs_vs_single_truth'] = field_diffs
            scene_checks['all_root_fields_within_tolerance'] = all(
                math.isfinite(value) and value <= args.exact_tolerance
                for values in field_diffs.values() for value in values)
        print(f"[throughput] {name} R={point['batch_size']} scene {scene}: roots vs single truth {truth}: "
              f'max diff {max(per_root):.2e}, over tolerance {over}', flush=True)


def warm_up_scene(model, r, scene, active, runners, inputs, args, failed):
    for name in list(active):
        failed_here = False
        try:
            for _ in range(args.warmups):
                B.apply_l2_policy(name, args.device, r)
                runners[name].request(*inputs)
        except Exception as exc:
            record_failure(failed, name, r, scene, 'warmup', exc)
            failed_here = True
        if failed_here:
            active.remove(name)
            runners.pop(name, None)
            free_runner(model, name, r)


def time_scene(model, r, scene, active, runners, inputs, args, failed):
    """`repeats` paired repeats with a new shuffled config order each. Returns ({config: samples}, orders).

    A config that raises during a repeat is recorded in `failed` and dropped with its samples of this scene.
    """
    samples = {}
    for name in active:
        samples[name] = []
    rng = random.Random(2027 + scene + 1000 * r)  # the seeding of benchmark.measure_batch_sweep_points
    orders = []
    for _ in range(args.repeats):
        order = rng.sample(active, len(active))
        orders.append(order)
        for name in order:
            failed_here = False
            try:
                ms = B.time_batch_request(runners[name], name, inputs, args.device, r)
                samples[name].append(ms)
            except Exception as exc:
                record_failure(failed, name, r, scene, 'timed', exc)
                failed_here = True
            if failed_here:
                active.remove(name)
                runners.pop(name, None)
                samples.pop(name, None)
                free_runner(model, name, r)
    return samples, orders


def gpu_fields(gpu_summary):
    """Mean / max power, mean SM clock, utilization and temperature from a GpuSampler summary."""
    columns = gpu_summary.get('columns') or {}

    def stat(field, which):
        values = columns.get(field)
        if not values:
            return None
        return values[which]

    return dict(
        mean_power_w=stat('power.draw', 'mean'),
        max_power_w=stat('power.draw', 'max'),
        mean_sm_clock_mhz=stat('clocks.sm', 'mean'),
        min_sm_clock_mhz=stat('clocks.sm', 'min'),
        mean_mem_clock_mhz=stat('clocks.mem', 'mean'),
        mean_gpu_util_pct=stat('utilization.gpu', 'mean'),
        mean_mem_util_pct=stat('utilization.memory', 'mean'),
        mean_temp_c=stat('temperature.gpu', 'mean'),
        max_temp_c=stat('temperature.gpu', 'max'),
        power_cap_samples=gpu_summary.get('power_cap_samples'),
    )


def cpu_fields(cpu_summary):
    """CpuSampler summary without the raw per-sample lists."""
    out = {}
    for key, value in cpu_summary.items():
        if key != 'samples':
            out[key] = value
    out['sample_count'] = len(cpu_summary.get('samples') or [])
    return out


def run_sustained(runner, name, r, inputs, seconds, device, csv_path):
    """Back-to-back batched requests for `seconds` with nvidia-smi + CPU sampling. Returns a summary dict."""
    gpu = PR.GpuSampler(csv_path, device)
    cpu = PR.CpuSampler()
    allocated_before = start_memory_window(device)
    B.apply_l2_policy(name, device, r)
    B.sync(device)
    gpu.start()
    cpu.start()
    count = 0
    try:
        start = time.perf_counter()
        while time.perf_counter() - start < seconds:
            runner.request(*inputs)
            count += 1
        B.sync(device)
        elapsed = time.perf_counter() - start
    finally:
        cpu.stop()
        gpu.stop()
    gpu_summary = gpu.summary()
    record = dict(
        seconds_requested=seconds,
        duration_s=elapsed,
        batched_requests=count,
        planning_requests=count * r,
        sustained_req_s=count * r / elapsed,
        sustained_batches_s=count / elapsed,
        memory=memory_record(device, allocated_before),
        csv=str(csv_path),
    )
    record.update(gpu_fields(gpu_summary))
    record['energy_j_per_request'] = None
    if record['mean_power_w'] is not None and count:
        record['energy_j_per_request'] = record['mean_power_w'] * elapsed / (count * r)
    record['gpu'] = gpu_summary
    record['cpu'] = cpu_fields(cpu.summary())
    return record


def summarize_single_truth(rec):
    """Config-level summary of the single-truth root check (only when it ran for some scene).

    roots_max_abs_diff_vs_single_truth: max over the scenes; roots_over_tolerance_vs_single_truth:
    {scene: root indices over tolerance} of the scenes where it was computed; the reason of the first scene
    that has one (layout mismatch or a failed truth plan).
    """
    truth = None
    diffs = []
    over = {}
    reason = None
    for key, scene_checks in rec['per_scene'].items():
        if 'roots_single_truth' not in scene_checks:
            continue
        truth = scene_checks['roots_single_truth']
        diffs.append(scene_checks['roots_max_abs_diff_vs_single_truth'])
        if scene_checks['roots_over_tolerance_vs_single_truth'] is not None:
            over[key] = scene_checks['roots_over_tolerance_vs_single_truth']
        if reason is None:
            reason = scene_checks['roots_vs_single_truth_reason']
    if truth is None:
        return
    rec['roots_single_truth'] = truth
    rec['roots_max_abs_diff_vs_single_truth'] = max_or_none(diffs)
    rec['roots_over_tolerance_vs_single_truth'] = over
    rec['roots_vs_single_truth_reason'] = reason


def summarize_checks(point):
    """Per config: the max of each check over the scenes (None when it never ran)."""
    for rec in point['checks'].values():
        req0 = []
        roots = []
        for scene_checks in rec['per_scene'].values():
            req0.append(scene_checks.get('req0_max_abs_diff'))
            roots.append(scene_checks.get('roots_max_abs_diff_vs_reference'))
        rec['req0_max_abs_diff'] = max_or_none(req0)
        rec['roots_max_abs_diff_vs_reference'] = max_or_none(roots)
        summarize_single_truth(rec)


def summarize_memory(point):
    """Per config: the max of each memory figure over the scenes."""
    for rec in point['memory'].values():
        for field in ('peak_allocated_mib', 'reserved_mib', 'peak_increase_mib'):
            values = []
            for scene_memory in rec['per_scene'].values():
                values.append(scene_memory.get(field))
            rec[field] = max_or_none(values)


def measure_batch_size(model, r, args, failed, plan_cache):
    """All scenes of one batch size r. Returns the point record (see the module docstring).

    plan_cache: {(config, scene, seed): single-request plan}, shared by every R (root-0 twins and the
    single-truth plans).
    """
    device = args.device
    point = dict(batch_size=r, per_scene={}, pooled={}, orders={}, memory={}, checks={}, sustained={})
    # Every config runs at every R.
    active = list(args.configs)
    runners = {}
    scene_samples = {}
    scene_keys = []
    for scene in args.scenes:
        key = str(scene)
        scene_keys.append(key)
        pairs, pixels, goals, seeds = B.batch_inputs(scene, args.seed, r)
        inputs = (pixels, goals, seeds)
        results = cold_start_scene(model, r, scene, active, runners, inputs, pairs, args, point, failed,
                                   plan_cache)
        if args.check_roots:
            reference_root_checks(point, scene, results, args.reference)
        if args.check_roots_single and r > 1:
            single_truth_root_checks(model, point, scene, results, pairs, seeds, active, args, plan_cache)
        results = None  # the cold-start plans are no longer needed
        warm_up_scene(model, r, scene, active, runners, inputs, args, failed)
        samples, orders = time_scene(model, r, scene, active, runners, inputs, args, failed)
        scene_samples[key] = samples
        point['orders'][key] = orders
        per_scene = {}
        for name in samples:
            rec = throughput_summary(samples[name], r, args.bootstrap_resamples)
            rec['samples_ms'] = samples[name]
            rec['cold_start_ms'] = point['memory'][name]['per_scene'][key]['cold_start_ms']
            per_scene[name] = rec
        point['per_scene'][key] = per_scene
    point['pooled'] = pooled_point(scene_samples, scene_keys, active, r, args.baseline, args.reference,
                                   args.bootstrap_resamples)
    summarize_checks(point)
    summarize_memory(point)
    if args.sustained_seconds > 0:
        first_scene = args.scenes[0]
        _, pixels, goals, seeds = B.batch_inputs(first_scene, args.seed, r)
        inputs = (pixels, goals, seeds)
        for name in point['pooled']:
            csv_path = sustained_csv_path(args.output, name, r)
            print(f'[throughput] {name} R={r}: sustained run {args.sustained_seconds:.0f} s -> {csv_path}', flush=True)
            try:
                point['sustained'][name] = run_sustained(runners[name], name, r, inputs, args.sustained_seconds,
                                                         device, csv_path)
            except Exception as exc:
                print(traceback.format_exc(), end='')
                point['sustained'][name] = dict(error=repr(exc), scene=first_scene)
    # The next R builds new runners: free this R's runners (and any batch-1 twin runners) first.
    runners.clear()
    dropped = B.drop_model_runners(model)
    free_memory()
    point['runners_dropped_after'] = dropped
    return point


# --------------------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------------------

def fmt(value, digits=1):
    if value is None:
        return '—'
    return f'{value:.{digits}f}'


def ratio_cell(ratio):
    if ratio is None:
        return '—'
    ci = ratio['ci']
    return f"{ratio['ratio']:.2f}x [{ci[0]:.2f}, {ci[1]:.2f}]"


def diff_cell(value):
    if value is None:
        return '—'
    return f'{value:.2e}'


def single_truth_cell(checks):
    """Max root diff vs the single truth plus how many roots are over tolerance; 'n/a' when not compared."""
    value = checks.get('roots_max_abs_diff_vs_single_truth')
    if value is None:
        if checks.get('roots_vs_single_truth_reason'):
            return 'n/a'
        return '—'
    over = checks.get('roots_over_tolerance_vs_single_truth') or {}
    count = 0
    for roots in over.values():
        count += len(roots)
    if count == 0:
        return diff_cell(value)
    return f'{diff_cell(value)} ({count} roots over tol.)'


def point_table_lines(point, baseline, reference, failed, single_truth=None):
    """Markdown table of one batch size (pooled over the scenes), then its failed configs.

    single_truth: the --single-truth config when --check-roots-single is on (adds a column), else None.
    """
    r = point['batch_size']
    lines = [f'### R = {r} ({r} planning requests per batched request)', '']
    header = (f'| Config | Batch p50 ms | p95 ms | ms/request | req/s | vs {baseline} [95% CI] | '
              f'vs {reference} [95% CI] | Roots diff vs reference |')
    rule = '|---|---:|---:|---:|---:|---:|---:|---:|'
    if single_truth is not None:
        header += ' Roots diff vs single truth |'
        rule += '---:|'
    lines.append(header + ' Peak MiB |')
    lines.append(rule + '---:|')
    for name, rec in point['pooled'].items():
        checks = point['checks'].get(name) or {}
        memory = point['memory'].get(name) or {}
        row = (f"| {name} | {fmt(rec['p50_ms'])} | {fmt(rec['p95_ms'])} | {fmt(rec['ms_per_request'], 2)} | "
               f"{fmt(rec['throughput_req_s'], 2)} | {ratio_cell(rec['vs_baseline'])} | "
               f"{ratio_cell(rec['vs_reference'])} | "
               f"{diff_cell(checks.get('roots_max_abs_diff_vs_reference'))} |")
        if single_truth is not None:
            row += f' {single_truth_cell(checks)} |'
        lines.append(row + f" {fmt(memory.get('peak_allocated_mib'), 0)} |")
    for name, per_r in failed.items():
        rec = per_r.get(str(r))
        if rec is None:
            continue
        lines.append('')
        lines.append(f"Failed: `{name}` at scene {rec['scene']} ({rec['stage']}): {rec['error']}")
    if point['sustained']:
        lines.append('')
        lines.append(f'Sustained back-to-back run (R = {r}):')
        lines.append('')
        lines.append('| Config | Sustained req/s | Mean W | Max W | Mean SM MHz | Mean GPU util % | J/request |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for name, rec in point['sustained'].items():
            if 'error' in rec:
                lines.append(f"| {name} | failed: {rec['error']} | | | | | |")
                continue
            lines.append(f"| {name} | {fmt(rec['sustained_req_s'], 2)} | {fmt(rec['mean_power_w'])} | "
                         f"{fmt(rec['max_power_w'])} | {fmt(rec['mean_sm_clock_mhz'], 0)} | "
                         f"{fmt(rec['mean_gpu_util_pct'])} | {fmt(rec['energy_j_per_request'], 3)} |")
    lines.append('')
    return lines


def report_single_truth(report):
    """The single-truth config of a report when --check-roots-single was on, else None."""
    if not report.get('check_roots_single'):
        return None
    return report.get('single_truth')


def markdown_report(report):
    """The whole Markdown summary of a throughput report."""
    single_truth = report_single_truth(report)
    lines = ['# Throughput (requests served together)', '']
    lines.append(report['note'])
    lines.append('')
    lines.append(f"Configs: {', '.join(report['configs'])}. Base scenes: {report['scenes']}, seed {report['seed']}, "
                 f"{report['repeats']} paired repeats per scene, {report['warmups']} warm-ups.")
    lines.append(f"Baseline: `{report['baseline']}`. Reference: `{report['reference']}`.")
    lines.append('')
    lines.append(f"Inputs: {INPUT_RULE}. Timing boundary: {TIMING_BOUNDARY}.")
    lines.append('')
    lines.append(report['ratio_note'] + ' p50 / p95 are batch latencies pooled over the base scenes; '
                 'ms/request = p50 / R; req/s = R / p50. Roots diff = max |plan difference| over all roots vs the '
                 'reference on the same inputs. Peak MiB = torch.cuda.max_memory_allocated after the first request '
                 '(process-wide, max over scenes).')
    lines.append('')
    if single_truth is not None:
        lines.append(f"Roots diff vs single truth (R > 1 only) = max |plan difference| over all roots vs the "
                     f"single-request (R = 1) plan of `{single_truth}` on each root's own (scene, seed), computed at "
                     f"cold start (untimed). '(k roots over tol.)' counts roots above {report.get('exact_tolerance')}; "
                     f"'n/a' = tree layout differs from the truth's (not search-equivalent) or the truth plan failed.")
        lines.append('')
    for key in report['points']:
        lines += point_table_lines(report['points'][key], report['baseline'], report['reference'], report['failed'],
                                   single_truth)
    return '\n'.join(lines) + '\n'


# --------------------------------------------------------------------------------------------------
# Probe mode
# --------------------------------------------------------------------------------------------------

def probe_one(model, name, r, scene, seed, device):
    """Build `name` at batch size r and run one request. Returns the probe record (the runner is dropped)."""
    rec = dict(batch_size=r, ok=False, error=None, oom=False, build_and_first_request_s=None,
               peak_allocated_mib=None, reserved_mib=None, allocated_before_mib=None, peak_increase_mib=None)
    allocated_before = start_memory_window(device)
    runner = None
    error = None
    start = time.perf_counter()
    try:
        _, pixels, goals, seeds = B.batch_inputs(scene, seed, r)
        runner = B.get_batch_runner(model, name, r)
        B.apply_l2_policy(name, device, r)
        B.sync(device)
        runner.request(pixels, goals, seeds)
        B.sync(device)
    except Exception as exc:
        print(traceback.format_exc(), end='')
        error = repr(exc)
        rec['oom'] = is_oom(exc)
    rec['build_and_first_request_s'] = time.perf_counter() - start
    rec.update(memory_record(device, allocated_before))
    runner = None
    free_runner(model, name, r)
    if error is None:
        rec['ok'] = True
    else:
        rec['error'] = error
    return rec


def probe_config(model, name, batch_sizes, scene, seed, device):
    """Probe batch sizes in increasing order; stop after the first failure."""
    records = []
    for r in sorted(batch_sizes):
        rec = probe_one(model, name, r, scene, seed, device)
        status = 'ok' if rec['ok'] else f"FAILED {rec['error']}"
        print(f"[probe] {name} R={r}: {status}, {fmt(rec['build_and_first_request_s'], 1)} s, "
              f"peak {fmt(rec['peak_allocated_mib'], 0)} MiB, reserved {fmt(rec['reserved_mib'], 0)} MiB", flush=True)
        records.append(rec)
        if not rec['ok']:
            break
    return records


def max_ok_r(records):
    best = None
    for rec in records:
        if rec.get('ok'):
            best = rec['batch_size']
    return best


def probe_markdown(report):
    lines = ['# Max batch size probe', '', report['note'], '']
    lines.append('| Config | R | OK | Build + first request s | Peak MiB | Reserved MiB | Error |')
    lines.append('|---|---:|---|---:|---:|---:|---|')
    for name, records in report['results'].items():
        for rec in records:
            error = rec.get('error') or ''
            lines.append(f"| {name} | {rec['batch_size']} | {rec['ok']} | {fmt(rec.get('build_and_first_request_s'), 1)} | "
                         f"{fmt(rec.get('peak_allocated_mib'), 0)} | {fmt(rec.get('reserved_mib'), 0)} | {error} |")
    lines.append('')
    for name, best in report['max_ok_r'].items():
        lines.append(f'- `{name}`: largest working R = {best}')
    return '\n'.join(lines) + '\n'


# --------------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------------

def write_outputs(output, report, markdown):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    markdown_path(output).write_text(markdown)


def common_record(args, kind):
    return dict(
        kind=kind,
        argv=sys.argv,
        args=args_record(args),
        environment=B.environment_record(args.device),
        git_revision_short=B.git_revision_short(),
        configs=list(args.configs),
        seed=args.seed,
        scenes=list(args.scenes),
    )


def run_probe(model, args):
    report = common_record(args, 'probe_max_r')
    report['batch_sizes'] = sorted(unique(args.probe_max_r))
    report['note'] = ('Probe only (no timing): build + one batched request per R (inputs of the first base scene); '
                      'the runner is dropped and torch.cuda.empty_cache() called after each R. Peak MiB is '
                      'process-wide; allocated_before_mib shows what was still allocated before the build.')
    report['results'] = {}
    report['max_ok_r'] = {}
    scene = args.scenes[0]
    for name in args.configs:
        records = probe_config(model, name, args.probe_max_r, scene, args.seed, args.device)
        report['results'][name] = records
        report['max_ok_r'][name] = max_ok_r(records)
        write_outputs(args.output, report, probe_markdown(report))
    print(f'Wrote {args.output} and {markdown_path(args.output)}')
    return report


def run_benchmark(model, args):
    report = common_record(args, 'throughput')
    report['note'] = NOTE
    report['ratio_note'] = RATIO_NOTE
    report['timing_boundary'] = TIMING_BOUNDARY
    report['input_rule'] = INPUT_RULE
    report['batch_sizes'] = list(args.batch_sizes)
    report['repeats'] = args.repeats
    report['warmups'] = args.warmups
    report['reference'] = args.reference
    report['baseline'] = args.baseline
    report['check_roots'] = args.check_roots
    report['check_roots_single'] = args.check_roots_single
    report['single_truth'] = args.single_truth
    report['exact_tolerance'] = args.exact_tolerance
    report['points'] = {}
    report['failed'] = {}
    plan_cache = {}
    for r in args.batch_sizes:
        print(f'\n[throughput] ===== R={r}: {len(args.configs)} configs x {len(args.scenes)} scenes', flush=True)
        point = measure_batch_size(model, r, args, report['failed'], plan_cache)
        report['points'][str(r)] = point
        write_outputs(args.output, report, markdown_report(report))
        print('')
        for line in point_table_lines(point, args.baseline, args.reference, report['failed'],
                                      report_single_truth(report)):
            print(line)
    if cuda_ready(args.device):
        report['environment']['gpu_after'] = B.gpu_snapshot()
    write_outputs(args.output, report, markdown_report(report))
    print(f'Wrote {args.output} and {markdown_path(args.output)}')
    return report


def main(argv=None):
    args = parse_args(argv)
    if not cuda_ready(args.device):
        print('throughput.py needs --device cuda and an available CUDA GPU', file=sys.stderr)
        return 2
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = M.load_model(args.device)
    # Every runner (config x R) adds one compile of the same code object; raise Dynamo's limit for the run.
    with torch._dynamo.config.patch(recompile_limit=args.recompile_limit):
        if args.probe_max_r:
            run_probe(model, args)
        else:
            run_benchmark(model, args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
