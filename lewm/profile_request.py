"""Profile LeWorldModel planning requests in strict FP32, one config at a time.

Modes (each writes JSON into --output-dir):
  components  CUDA-event and host time of every request stage, with nvidia-smi and CPU samplers.
  nsys        A few NVTX-annotated requests between cudaProfilerStart/Stop, for Nsight Systems.
  ncu         One graph replay between cudaProfilerStart/Stop, for Nsight Compute.
  stages      One CEM round split into stages (sample, conditioning, depth0-4, score_refit),
              each captured in its own CUDA graph and timed alone.
Timed stages synchronize the device, so totals are slightly above benchmark.py, which stays the
reference for end-to-end latency. --batch-size R > 1 profiles one batched request of R planning
requests and adds '_r<R>' to every output file name.

Example: python profile_request.py --mode components --configs optimized_tree_cuda --output-dir out
"""
import os
for flag in ('PYTORCH_MPS_FAST_MATH', 'TORCHINDUCTOR_USE_FAST_MATH', 'PYTORCH_ENABLE_MPS_FALLBACK'):
    os.environ.setdefault(flag, '0')  # strict FP32: no fast-math, no silent CPU fallback

import argparse
import contextlib
import datetime
import json
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
import traceback

import torch
import benchmark as B
import epilogue_gemm as EG
import fast_rollout as FR
import l2_discard as L2D
import l2_policy as L2P
import lt_gemm as LT
import model as M
import lt_gemm as LT
import narrow_gemm as NG
import optimized as O
import persistent_prefix as PP
import stats as S

MODES = ('components', 'nsys', 'ncu', 'stages')
# config_kind of the batched baseline (baseline_compiled_batched), used only with --batch-size > 1.
BATCHED_BASELINE_KIND = 'cuda_batched_baseline'
SCENE_COUNT = 24
# Runner options that the split stages do not reproduce (recorded in the config's notes). The fused round
# (full_round_fused) still has them: they act on the whole compiled round, only during the runner build,
# or as a side-stream overlap that a stage split cannot show.
STAGES_UNMIRRORED_OPTIONS = ('overlap_conditioning', 'triton_templates', 'l2_prefetch', 'chunk_conditioning',
                             'choice_overrides', 'cond_side')
WHOLE_GRAPH_STAGES = ['h2d', 'encode_obs', 'encode_goal', 'stage_inputs', 'noise', 'search_replay', 'd2h', 'total']
# graph_encoder runners: h2d fills the encoder graph's static input, encode_both replays that graph.
GRAPH_ENCODER_STAGES = ['h2d', 'encode_both', 'noise', 'search_replay', 'd2h', 'total']
SOLVE_STAGES = ['h2d', 'encode_obs', 'encode_goal', 'search', 'total']
ROUND_STAGES = ['sample', 'depth0', 'depth1', 'depth2', 'depth3', 'depth4', 'score_refit']
COMPILE_MODE = 'max-autotune-no-cudagraphs'
STAGES_RECOMPILE_LIMIT = 64

SMI_FIELDS = ['timestamp', 'utilization.gpu', 'utilization.memory', 'clocks.sm', 'clocks.mem',
              'power.draw', 'temperature.gpu']
SMI_REASON_FIELDS = ['clocks_throttle_reasons.active', 'clocks_event_reasons.active']
REASON_BITS = {
    0x1: 'gpu_idle',
    0x2: 'applications_clocks_setting',
    0x4: 'sw_power_cap',
    0x8: 'hw_slowdown',
    0x10: 'sync_boost',
    0x20: 'sw_thermal_slowdown',
    0x40: 'hw_thermal_slowdown',
    0x80: 'hw_power_brake_slowdown',
    0x100: 'display_clock_setting',
}
POWER_CAP_BITS = 0x4 | 0x80
SMI_TIME_FORMAT = '%Y/%m/%d %H:%M:%S.%f'
# --stage-energy-seconds writes nvidia-smi CSVs under <output dir>/STAGE_ENERGY_DIR/<config>[_r<R>]/.
# FUSED_LABEL names the runner's fused round graph.
STAGE_ENERGY_DIR = 'stage_energy_smi'
FUSED_LABEL = 'full_round_fused'


# --------------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------------

def is_cuda(device):
    return str(device).startswith('cuda')


def nvtx_range(name, device):
    """NVTX range on CUDA, a no-op context elsewhere (torch.cuda.nvtx is missing on macOS builds)."""
    if is_cuda(device):
        return torch.cuda.nvtx.range(name)
    return contextlib.nullcontext()


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + '\n')
    print(f'Wrote {path}')


def model_device(model):
    return next(model.parameters()).device


def seed_as_int(seed):
    if isinstance(seed, (list, tuple)):
        return int(seed[0])
    return int(seed)


def batch_file_name(file_name, batch_size):
    """Output file name for batch size R: unchanged at R = 1, else '_r<R>' before the extension.

    'profile_components.json' -> 'profile_components_r8.json' at R = 8.
    """
    if batch_size == 1:
        return file_name
    path = Path(file_name)
    return f'{path.stem}_r{batch_size}{path.suffix}'


def raise_recompile_limit(limit):
    """torch.compile keeps an 8-entry recompile limit per code object; raise it for this process."""
    import torch._dynamo
    config = torch._dynamo.config
    if hasattr(config, 'recompile_limit'):
        config.recompile_limit = limit
        return 'recompile_limit'
    config.cache_size_limit = limit
    return 'cache_size_limit'


class StageTimer:
    """Times named request stages: host wall ms always, GPU ms (CUDA events) on CUDA only.

    Each stage synchronizes the device before it ends, so its host time includes its GPU work.
    On CUDA every stage is also an NVTX range named after the stage.
    """

    def __init__(self, device):
        self.device = str(device)
        self.use_events = is_cuda(device)
        self.records = {}

    @contextlib.contextmanager
    def stage(self, name):
        with nvtx_range(name, self.device):
            start_event = None
            end_event = None
            if self.use_events:
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
            start_ns = time.perf_counter_ns()
            yield
            if self.use_events:
                end_event.record()
            B.sync(self.device)
            host_ms = (time.perf_counter_ns() - start_ns) / 1e6
        self.records[name] = (start_event, end_event, host_ms)

    def results(self):
        """{stage: (gpu_ms or None, host_ms)}. Call after the request ended (the device is synchronized)."""
        out = {}
        for name, (start_event, end_event, host_ms) in self.records.items():
            gpu_ms = None
            if start_event is not None:
                gpu_ms = start_event.elapsed_time(end_event)
            out[name] = (gpu_ms, host_ms)
        return out


# --------------------------------------------------------------------------------------------------
# Instrumented request copies (same ops as the originals, plus stage timers)
# --------------------------------------------------------------------------------------------------

@torch.inference_mode()
def whole_graph_request(runner, pixels, goal, seed, timer):
    """Instrumented copy of cuda_planner.WholeSearchCUDAGraph.request (batch_size == 1 only)."""
    if runner.batch_size != 1:
        raise ValueError('profile_request.py supports WholeSearchCUDAGraph with batch_size == 1 only')
    device = model_device(runner.model)
    if runner._graph is None:
        runner._build(device)
    with timer.stage('total'):
        if runner.graph_encoder:
            with timer.stage('h2d'):
                runner._stage_images(pixels, goal)
            with timer.stage('encode_both'):
                runner._replay_encoder()
        else:
            with timer.stage('h2d'):
                pixels_dev = pixels.to(device)
                goal_dev = goal.to(device)
            with timer.stage('encode_obs'):
                z = runner.model.encode({'pixels': pixels_dev})['emb']
            with timer.stage('encode_goal'):
                target = runner.model.encode({'pixels': goal_dev})['emb'][:, -1]
            with timer.stage('stage_inputs'):
                runner._z.copy_(z)
                runner._target.copy_(target)
        with timer.stage('noise'):
            gen = torch.Generator(device=device).manual_seed(seed_as_int(seed))
            for step in range(M.ROUNDS):
                torch.randn(1, M.CANDIDATES, M.HORIZON, M.ACTION_DIM,
                            generator=gen, device=device, out=runner._noise[step])
        with timer.stage('search_replay'):
            runner._graph.replay()
        with timer.stage('d2h'):
            out = {
                'actions': runner._out_mean.cpu().clone(),
                'std': runner._out_std.cpu().clone(),
                'cost': runner._out_cost.cpu().clone(),
            }
    return out


@torch.inference_mode()
def compiled_baseline_request(runner, pixels, goal, seed, timer, replay_events):
    """Instrumented copy of benchmark.CompiledGraphBaseline.request.

    The cost closure is the original one plus a CUDA event pair around every per-round graph replay
    (appended to `replay_events`).
    """
    device = model_device(runner.model)
    with timer.stage('total'):
        with timer.stage('h2d'):
            pixels_dev = pixels.to(device)
            goal_dev = goal.to(device)
        with timer.stage('encode_obs'):
            z = runner.model.encode({'pixels': pixels_dev})['emb']
        with timer.stage('encode_goal'):
            target = runner.model.encode({'pixels': goal_dev})['emb'][:, -1]

        def cost(candidates):
            if runner._graph is None:
                runner._build(z, target, candidates)
            runner._z.copy_(z)
            runner._target.copy_(target)
            runner._actions.copy_(candidates)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            runner._graph.replay()
            end_event.record()
            replay_events.append((start_event, end_event))
            return runner._out

        with timer.stage('search'):
            out = M.solve(cost, seed, device, plan=None)
    return out


@torch.inference_mode()
def portable_request(model, name, pixels, goal, seed, timer):
    """Instrumented copy of benchmark.run -> model.request for the portable configs."""
    rollout = B.CONFIGS[name][1]
    layout = B.CONFIGS[name][2]
    device = model_device(model)
    plan = None
    if layout:
        plan = O.tree_plan(layout, str(device))
    with timer.stage('total'):
        with timer.stage('h2d'):
            pixels_dev = pixels.to(device)
            goal_dev = goal.to(device)
        with timer.stage('encode_obs'):
            z = model.encode({'pixels': pixels_dev})['emb']
        with timer.stage('encode_goal'):
            target = model.encode({'pixels': goal_dev})['emb'][:, -1]

        def cost(candidates):
            return (rollout(model, z, candidates) - target[:, None]).square().sum(-1)

        with timer.stage('search'):
            out = M.solve(cost, seed, device, plan)
    return out


@torch.inference_mode()
def whole_graph_request_batched(runner, pixels, goal, seeds, timer):
    """Instrumented copy of cuda_planner.WholeSearchCUDAGraph.request for batch_size R > 1.

    Same stage names as whole_graph_request. h2d copies the R image pairs, the batched encode is split
    into encode_obs / encode_goal, and noise is the runner's 30 x R per-root torch.randn calls.
    A graph_encoder runner is timed as h2d plus encode_both (one graph replay encoding 2R images).
    """
    if runner.batch_size == 1:
        raise ValueError('whole_graph_request_batched is for batch_size > 1; use whole_graph_request')
    device = model_device(runner.model)
    if runner._graph is None:
        runner._build(device)
    if runner.l2_persist:
        L2P.apply_mode(True, device)  # same as runner.request, outside the timed stages
    seed_list = B.batch_seeds(seeds, runner.batch_size)
    with timer.stage('total'):
        if runner.graph_encoder:
            with timer.stage('h2d'):
                runner._stage_images(pixels, goal)
            with timer.stage('encode_both'):
                runner._replay_encoder()
        else:
            with timer.stage('h2d'):
                pixels_dev = pixels.to(device)
                goal_dev = goal.to(device)
            with timer.stage('encode_obs'):
                z = runner.model.encode({'pixels': pixels_dev})['emb']
            with timer.stage('encode_goal'):
                target = runner.model.encode({'pixels': goal_dev})['emb'][:, -1]
            with timer.stage('stage_inputs'):
                runner._z.copy_(z)
                runner._target.copy_(target)
        with timer.stage('noise'):
            gens = []
            for seed in seed_list:
                gens.append(torch.Generator(device=device).manual_seed(seed))
            for step in range(M.ROUNDS):
                for i, gen in enumerate(gens):
                    torch.randn(M.CANDIDATES, M.HORIZON, M.ACTION_DIM,
                                generator=gen, device=device, out=runner._noise[step, i])
        with timer.stage('search_replay'):
            runner._graph.replay()
        with timer.stage('d2h'):
            out = {
                'actions': runner._out_mean.cpu().clone(),
                'std': runner._out_std.cpu().clone(),
                'cost': runner._out_cost.cpu().clone(),
            }
    return out


@torch.inference_mode()
def batched_baseline_request(runner, pixels, goal, seeds, timer, replay_events):
    """Instrumented copy of benchmark.BatchedCompiledGraphBaseline.request (R requests at once).

    The cost closure is the original one plus a CUDA event pair around every per-round graph replay
    (appended to `replay_events`), as in compiled_baseline_request.
    """
    device = model_device(runner.model)
    with timer.stage('total'):
        with timer.stage('h2d'):
            pixels_dev = pixels.to(device)
            goal_dev = goal.to(device)
        with timer.stage('encode_obs'):
            z = runner.model.encode({'pixels': pixels_dev})['emb']
        with timer.stage('encode_goal'):
            target = runner.model.encode({'pixels': goal_dev})['emb'][:, -1]
        if z.shape[0] != runner.batch_size:
            raise ValueError(f'expected {runner.batch_size} requests, got {z.shape[0]}')
        seed_list = B.batch_seeds(seeds, runner.batch_size)

        def cost(candidates):
            if runner._graph is None:
                runner._build(z, target, candidates)
            runner._z.copy_(z)
            runner._target.copy_(target)
            runner._actions.copy_(candidates)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            runner._graph.replay()
            end_event.record()
            replay_events.append((start_event, end_event))
            return runner._out

        with timer.stage('search'):
            out = B.solve_batched(cost, seed_list, device)
    return out


def config_kind(name):
    if name in B.BATCH_ONLY_CONFIGS:
        return BATCHED_BASELINE_KIND
    return B.CONFIGS[name][0]


def stage_names_for(name):
    if config_kind(name) == 'cuda_whole_graph':
        if B.uses_graph_encoder(name):
            return GRAPH_ENCODER_STAGES
        return WHOLE_GRAPH_STAGES
    return SOLVE_STAGES


def instrumented_request(model, name, pair, seed, timer, replay_events):
    pixels, goal = pair
    kind = config_kind(name)
    # Set this config's device-wide persisting-L2 limit, as benchmark.run does, outside the timed stages.
    # The runner carries every other option.
    B.apply_l2_policy(name, str(model_device(model)), 1)
    if kind == 'cuda_whole_graph':
        runner = B.get_runner(model, name)
        return whole_graph_request(runner, pixels, goal, seed, timer)
    if kind == 'cuda_compiled_baseline':
        runner = B.get_runner(model, name)
        return compiled_baseline_request(runner, pixels, goal, seed, timer, replay_events)
    return portable_request(model, name, pixels, goal, seed, timer)


def batch_inputs_for(args):
    """(pixels, goals, seeds) of the batched request of --scene / --seed / --batch-size."""
    _, pixels, goals, seeds = B.batch_inputs(args.scene, args.seed, args.batch_size)
    return pixels, goals, seeds


def instrumented_batched_request(model, name, inputs, timer, replay_events):
    """Instrumented batched request (R > 1) of a cuda_whole_graph config or the batched baseline."""
    pixels, goals, seeds = inputs
    runner = B.get_batch_runner(model, name, len(seeds))
    if config_kind(name) == 'cuda_whole_graph':
        return whole_graph_request_batched(runner, pixels, goals, seeds, timer)
    return batched_baseline_request(runner, pixels, goals, seeds, timer, replay_events)


def batched_cold_start(model, name, inputs, device):
    """First batched request through the normal runner.request path (build + capture). Returns ms."""
    r = len(inputs[2])
    runner = B.get_batch_runner(model, name, r)
    B.apply_l2_policy(name, device, r)  # runner.request does not go through B.run
    B.sync(device)
    start = time.perf_counter()
    runner.request(*inputs)
    B.sync(device)
    return (time.perf_counter() - start) * 1e3


def normal_batched_request(model, name, inputs, device):
    """One uninstrumented batched request (runner.request) with the config's L2 policy (of this R) applied first."""
    r = len(inputs[2])
    runner = B.get_batch_runner(model, name, r)
    B.apply_l2_policy(name, device, r)
    return runner.request(*inputs)


# --------------------------------------------------------------------------------------------------
# Samplers: nvidia-smi device state and /proc/stat CPU load
# --------------------------------------------------------------------------------------------------

def smi_query_works(fields):
    cmd = ['nvidia-smi', '--query-gpu=' + ','.join(fields), '--format=csv,noheader,nounits']
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def pick_smi_fields():
    """Field list for nvidia-smi; newer drivers renamed clocks_throttle_reasons to clocks_event_reasons."""
    for reason_field in SMI_REASON_FIELDS:
        fields = SMI_FIELDS + [reason_field]
        if smi_query_works(fields):
            return fields
    if smi_query_works(SMI_FIELDS):
        return list(SMI_FIELDS)
    return None


def decode_reasons(value):
    names = []
    for bit, name in REASON_BITS.items():
        if value & bit:
            names.append(name)
    return names


def parse_smi_timestamp(text):
    """nvidia-smi's timestamp field ('2026/12/01 21:45:01.123', local time) as a datetime, or None."""
    try:
        return datetime.datetime.strptime(text.strip(), SMI_TIME_FORMAT)
    except ValueError:
        return None


def in_smi_window(fields, parts, start, end):
    """True when the sample's timestamp is inside [start, end]. Samples without a readable timestamp are outside."""
    if 'timestamp' not in fields:
        return False
    stamp = parse_smi_timestamp(parts[fields.index('timestamp')])
    if stamp is None:
        return False
    return start <= stamp <= end


def summarize_smi_csv(path, fields, start=None, end=None):
    """Means / min / max per nvidia-smi column and the clock-reason counts of a GpuSampler CSV.

    start / end (optional datetimes): count only the samples whose timestamp is inside [start, end].
    """
    numeric = {}
    for field in fields:
        if field != 'timestamp' and field not in SMI_REASON_FIELDS:
            numeric[field] = []
    reason_counts = {}
    rows = 0
    for line in Path(path).read_text().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) != len(fields):
            continue
        if start is not None and not in_smi_window(fields, parts, start, end):
            continue
        rows += 1
        for field, text in zip(fields, parts):
            if field in numeric:
                try:
                    numeric[field].append(float(text))
                except ValueError:
                    pass
            elif field in SMI_REASON_FIELDS:
                reason_counts[text] = reason_counts.get(text, 0) + 1
    columns = {}
    for field, values in numeric.items():
        if values:
            columns[field] = dict(mean=sum(values) / len(values), min=min(values), max=max(values), n=len(values))
        else:
            columns[field] = None
    reasons = {}
    power_cap_samples = 0
    for text, count in reason_counts.items():
        try:
            value = int(text, 16)
        except ValueError:
            reasons[text] = dict(count=count, decoded=None)
            continue
        reasons[text] = dict(count=count, decoded=decode_reasons(value))
        if value & POWER_CAP_BITS:
            power_cap_samples += count
    summary = dict(skipped=False, samples=rows, fields=fields, columns=columns,
                   clock_reasons=reasons, power_cap_samples=power_cap_samples, csv=str(path))
    if start is not None:
        summary['window'] = dict(start=start.isoformat(), end=end.isoformat())
    return summary


class GpuSampler:
    """nvidia-smi sampled every 100 ms into a CSV file (skipped cleanly without nvidia-smi or CUDA)."""

    def __init__(self, csv_path, device):
        self.csv_path = csv_path
        self.device = device
        self.fields = None
        self.proc = None
        self.file = None
        self.skip_reason = None

    def start(self):
        if not is_cuda(self.device):
            self.skip_reason = 'device is not CUDA'
            return
        if shutil.which('nvidia-smi') is None:
            self.skip_reason = 'nvidia-smi not found'
            return
        self.fields = pick_smi_fields()
        if self.fields is None:
            self.skip_reason = 'nvidia-smi query failed'
            return
        cmd = ['nvidia-smi', '--query-gpu=' + ','.join(self.fields),
               '--format=csv,noheader,nounits', '-lms', '100']
        self.file = open(self.csv_path, 'w')
        self.proc = subprocess.Popen(cmd, stdout=self.file, stderr=subprocess.DEVNULL)

    def stop(self):
        if self.proc is None:
            return
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.file.close()

    def summary(self):
        if self.skip_reason:
            return dict(skipped=True, reason=self.skip_reason)
        return summarize_smi_csv(self.csv_path, self.fields)

    def window_summary(self, start, end):
        """summary() of the samples taken between start and end (datetimes on nvidia-smi's local clock)."""
        if self.skip_reason:
            return dict(skipped=True, reason=self.skip_reason)
        return summarize_smi_csv(self.csv_path, self.fields, start=start, end=end)


def read_proc_stat():
    """[(total_jiffies, idle_jiffies)] per core, or None when /proc/stat is missing (e.g. macOS)."""
    try:
        lines = Path('/proc/stat').read_text().splitlines()
    except OSError:
        return None
    cores = []
    for line in lines:
        parts = line.split()
        if not parts or not parts[0].startswith('cpu') or parts[0] == 'cpu':
            continue
        values = [int(v) for v in parts[1:9]]
        total = sum(values)
        idle = values[3] + values[4]  # idle + iowait
        cores.append((total, idle))
    return cores


class CpuSampler:
    """Per-core busy % from /proc/stat every 100 ms (background thread) + process CPU time / wall time."""

    def __init__(self, interval_s=0.1):
        self.interval_s = interval_s
        self.samples = []
        self.available = read_proc_stat() is not None
        self.stop_event = threading.Event()
        self.thread = None
        self.wall_start = None
        self.cpu_start = None
        self.wall_s = None
        self.cpu_s = None

    def _loop(self):
        previous = read_proc_stat()
        while not self.stop_event.wait(self.interval_s):
            current = read_proc_stat()
            if current is None or previous is None or len(current) != len(previous):
                previous = current
                continue
            busy = []
            for (total1, idle1), (total0, idle0) in zip(current, previous):
                total_delta = total1 - total0
                idle_delta = idle1 - idle0
                if total_delta > 0:
                    busy.append(100.0 * (1.0 - idle_delta / total_delta))
                else:
                    busy.append(0.0)
            self.samples.append(busy)
            previous = current

    def start(self):
        self.wall_start = time.perf_counter()
        self.cpu_start = time.process_time()
        if self.available:
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def stop(self):
        self.wall_s = time.perf_counter() - self.wall_start
        self.cpu_s = time.process_time() - self.cpu_start
        if self.thread is not None:
            self.stop_event.set()
            self.thread.join(timeout=2)

    def summary(self):
        rec = dict(
            proc_stat_available=self.available,
            process_cpu_s=self.cpu_s,
            wall_s=self.wall_s,
            process_cpu_over_wall=(self.cpu_s / self.wall_s) if self.wall_s else None,
            interval_s=self.interval_s,
            per_core_mean_busy_pct=None,
            max_core_mean_busy_pct=None,
            samples=self.samples,
        )
        if self.samples:
            cores = len(self.samples[0])
            means = []
            for core in range(cores):
                values = [sample[core] for sample in self.samples]
                means.append(sum(values) / len(values))
            rec['per_core_mean_busy_pct'] = means
            rec['max_core_mean_busy_pct'] = max(means)
        return rec


# --------------------------------------------------------------------------------------------------
# Mode: components
# --------------------------------------------------------------------------------------------------

def base_record(args, mode):
    return dict(
        mode=mode,
        argv=sys.argv,
        environment=B.environment_record(args.device),
        device=args.device,
        config_names=list(args.configs),
        scene=args.scene,
        seed=args.seed,
        repeats=args.repeats,
        warmups=args.warmups,
        bootstrap_resamples=args.bootstrap_resamples,
        configs={},
    )


def timed_cold_start(model, pair, seed, name, device):
    B.sync(device)
    start = time.perf_counter()
    B.run(model, pair, seed, name)
    B.sync(device)
    return (time.perf_counter() - start) * 1e3


def empty_stage_samples(stage_names):
    samples = {}
    for stage in stage_names:
        samples[stage] = {'gpu_ms': [], 'host_ms': []}
    return samples


def add_timer_results(stage_samples, timer):
    for stage, (gpu_ms, host_ms) in timer.results().items():
        if gpu_ms is not None:
            stage_samples[stage]['gpu_ms'].append(gpu_ms)
        stage_samples[stage]['host_ms'].append(host_ms)


def summarize_stages(stage_samples, stage_names, resamples):
    total = stage_samples['total']
    total_host_median = statistics.median(total['host_ms'])
    total_gpu_median = None
    if total['gpu_ms']:
        total_gpu_median = statistics.median(total['gpu_ms'])
    out = {}
    for stage in stage_names:
        gpu = stage_samples[stage]['gpu_ms']
        host = stage_samples[stage]['host_ms']
        rec = {}
        rec['host'] = S.summarize_timings(host, resamples=resamples)
        rec['host_median_ms'] = rec['host']['median_ms']
        if gpu:
            rec['gpu'] = S.summarize_timings(gpu, resamples=resamples)
            rec['gpu_median_ms'] = rec['gpu']['median_ms']
            differences = [h - g for h, g in zip(host, gpu)]
            rec['host_minus_gpu_median_ms'] = statistics.median(differences)
            rec['pct_of_total'] = 100.0 * rec['gpu_median_ms'] / total_gpu_median
            rec['pct_basis'] = 'gpu'
        else:
            rec['gpu'] = None
            rec['gpu_median_ms'] = None
            rec['host_minus_gpu_median_ms'] = None
            rec['pct_of_total'] = 100.0 * rec['host_median_ms'] / total_host_median
            rec['pct_basis'] = 'host'
        out[stage] = rec
    return out


def summarize_round_replays(per_request_lists, resamples):
    """baseline_compiled: per-round graph replay GPU ms (30 per request)."""
    if not per_request_lists:
        return None
    all_rounds = []
    per_request_sum = []
    for values in per_request_lists:
        all_rounds.extend(values)
        per_request_sum.append(sum(values))
    return dict(
        rounds_per_request=len(per_request_lists[0]),
        per_round=S.summarize_timings(all_rounds, resamples=resamples),
        per_request_sum=S.summarize_timings(per_request_sum, resamples=resamples),
    )


def run_components(args, model, out_dir):
    device = args.device
    names = list(args.configs)
    pair = M.image_pair(args.scene)
    record = base_record(args, 'components')
    record['stage_sync'] = True
    record['note'] = ('Every stage synchronizes inside its range: host_minus_gpu is a host-overhead estimate, and '
                      'the instrumented total is slightly higher than an uninstrumented request.')
    for name in names:
        record['configs'][name] = dict(kind=config_kind(name), stage_order=stage_names_for(name))

    print('Cold start (normal request path)...')
    for name in names:
        cold_ms = timed_cold_start(model, pair, args.seed, name, device)
        record['configs'][name]['cold_start_ms'] = cold_ms
        print(f'  {name}: {cold_ms:.1f} ms')

    print('Plan check: instrumented request vs normal request...')
    for name in names:
        reference = B.run(model, pair, args.seed, name)
        timer = StageTimer(device)
        out = instrumented_request(model, name, pair, args.seed, timer, [])
        diff = B.max_diff(reference, out)
        record['configs'][name]['plan_check_max_abs_diff'] = diff
        print(f'  {name}: {diff}')
        if config_kind(name) == 'cuda_whole_graph':
            for key, value in diff.items():
                assert value == 0, f'{name}: instrumented plan differs from runner.request ({key}: {value})'

    for name in names:
        for _ in range(args.warmups):
            instrumented_request(model, name, pair, args.seed, StageTimer(device), [])

    samples = {}
    round_replays = {}
    for name in names:
        samples[name] = empty_stage_samples(stage_names_for(name))
        round_replays[name] = []
    orders = []
    rng = random.Random(2027 + args.scene)
    gpu_sampler = GpuSampler(out_dir / 'nvidia_smi_components.csv', device)
    cpu_sampler = CpuSampler()
    print(f'Timed repeats: {args.repeats} x {len(names)} configs (shuffled order per repeat)...')
    B.sync(device)
    gpu_sampler.start()
    cpu_sampler.start()
    try:
        for _ in range(args.repeats):
            order = rng.sample(names, len(names))
            orders.append(order)
            for name in order:
                timer = StageTimer(device)
                replay_events = []
                instrumented_request(model, name, pair, args.seed, timer, replay_events)
                add_timer_results(samples[name], timer)
                if replay_events:
                    round_ms = [start.elapsed_time(end) for start, end in replay_events]
                    round_replays[name].append(round_ms)
    finally:
        cpu_sampler.stop()
        gpu_sampler.stop()

    record['orders'] = orders
    record['device_state'] = gpu_sampler.summary()
    record['cpu'] = cpu_sampler.summary()
    for name in names:
        rec = record['configs'][name]
        rec['samples'] = samples[name]
        rec['stages'] = summarize_stages(samples[name], rec['stage_order'], args.bootstrap_resamples)
        if config_kind(name) == 'cuda_compiled_baseline':
            rec['round_replay_gpu_ms'] = round_replays[name]
            rec['round_replay_summary'] = summarize_round_replays(round_replays[name], args.bootstrap_resamples)
    print_components(record)
    write_json(out_dir / 'profile_components.json', record)


def fmt_ms(value):
    if value is None:
        return '—'
    return f'{value:.3f}'


def print_components(record):
    for name, rec in record['configs'].items():
        print(f'\n{name} (cold start {rec["cold_start_ms"]:.1f} ms)')
        print('| Stage | GPU median ms | Host median ms | Host-GPU ms | % of total |')
        print('|---|---:|---:|---:|---:|')
        for stage in rec['stage_order']:
            st = rec['stages'][stage]
            print(f"| {stage} | {fmt_ms(st['gpu_median_ms'])} | {fmt_ms(st['host_median_ms'])} | "
                  f"{fmt_ms(st['host_minus_gpu_median_ms'])} | {st['pct_of_total']:.1f} |")


def batch_record(args, mode):
    """base_record plus the batched-request fields of --batch-size R > 1."""
    record = base_record(args, mode)
    r = args.batch_size
    root_scenes = []
    root_seeds = []
    for i in range(r):
        root_scenes.append((args.scene + i) % SCENE_COUNT)
        root_seeds.append(args.seed + i)
    record['batch_size'] = r
    record['root_scenes'] = root_scenes
    record['root_seeds'] = root_seeds
    record['batch_note'] = (f'One batched request serves R = {r} planning requests (request i: scene (scene + i) % 24, '
                            'seed seed + i). Times are per batched request; *_per_planning_request = time / R.')
    return record


def add_per_planning_request(stages, r):
    """Add gpu/host median ms per planning request (= per batched request / R) to every stage summary."""
    for rec in stages.values():
        for key in ('gpu_median_ms', 'host_median_ms'):
            value = rec.get(key)
            per_request = None
            if value is not None:
                per_request = value / r
            rec[key + '_per_planning_request'] = per_request


def run_components_batched(args, model, out_dir):
    """components mode for --batch-size R > 1: the same scheme as run_components on one batched request."""
    device = args.device
    r = args.batch_size
    names = list(args.configs)
    inputs = batch_inputs_for(args)
    record = batch_record(args, 'components')
    record['stage_sync'] = True
    record['note'] = ('Every stage synchronizes inside its range: host_minus_gpu is a host-overhead estimate, and '
                      'the instrumented total is slightly higher than an uninstrumented request.')
    for name in names:
        record['configs'][name] = dict(kind=config_kind(name), stage_order=stage_names_for(name), batch_size=r)

    print(f'Cold start (normal batched request path, R={r})...')
    for name in names:
        cold_ms = batched_cold_start(model, name, inputs, device)
        record['configs'][name]['cold_start_ms'] = cold_ms
        print(f'  {name}: {cold_ms:.1f} ms')

    print('Plan check: instrumented batched request vs runner.request...')
    for name in names:
        reference = normal_batched_request(model, name, inputs, device)
        out = instrumented_batched_request(model, name, inputs, StageTimer(device), [])
        diff = B.max_diff(reference, out)
        record['configs'][name]['plan_check_max_abs_diff'] = diff
        print(f'  {name}: {diff}')
        if config_kind(name) == 'cuda_whole_graph':
            for key, value in diff.items():
                assert value == 0, f'{name}: instrumented plan differs from runner.request ({key}: {value})'

    for name in names:
        for _ in range(args.warmups):
            B.apply_l2_policy(name, device, r)
            instrumented_batched_request(model, name, inputs, StageTimer(device), [])

    samples = {}
    round_replays = {}
    for name in names:
        samples[name] = empty_stage_samples(stage_names_for(name))
        round_replays[name] = []
    orders = []
    rng = random.Random(2027 + args.scene + 1000 * r)
    gpu_sampler = GpuSampler(out_dir / batch_file_name('nvidia_smi_components.csv', r), device)
    cpu_sampler = CpuSampler()
    print(f'Timed repeats: {args.repeats} x {len(names)} configs at R={r} (shuffled order per repeat)...')
    B.sync(device)
    gpu_sampler.start()
    cpu_sampler.start()
    try:
        for _ in range(args.repeats):
            order = rng.sample(names, len(names))
            orders.append(order)
            for name in order:
                B.apply_l2_policy(name, device, r)  # outside the timed stages
                timer = StageTimer(device)
                replay_events = []
                instrumented_batched_request(model, name, inputs, timer, replay_events)
                add_timer_results(samples[name], timer)
                if replay_events:
                    round_ms = [start.elapsed_time(end) for start, end in replay_events]
                    round_replays[name].append(round_ms)
    finally:
        cpu_sampler.stop()
        gpu_sampler.stop()

    record['orders'] = orders
    record['device_state'] = gpu_sampler.summary()
    record['cpu'] = cpu_sampler.summary()
    for name in names:
        rec = record['configs'][name]
        rec['samples'] = samples[name]
        rec['stages'] = summarize_stages(samples[name], rec['stage_order'], args.bootstrap_resamples)
        add_per_planning_request(rec['stages'], r)
        if config_kind(name) == BATCHED_BASELINE_KIND:
            rec['round_replay_gpu_ms'] = round_replays[name]
            rec['round_replay_summary'] = summarize_round_replays(round_replays[name], args.bootstrap_resamples)
    print_components(record)
    write_json(out_dir / batch_file_name('profile_components.json', r), record)


# --------------------------------------------------------------------------------------------------
# Mode: nsys
# --------------------------------------------------------------------------------------------------

def timer_as_dict(timer):
    out = {}
    for stage, (gpu_ms, host_ms) in timer.results().items():
        out[stage] = dict(gpu_ms=gpu_ms, host_ms=host_ms)
    return out


def run_nsys(args, model, out_dir):
    device = args.device
    pair = M.image_pair(args.scene)
    if len(args.configs) > 1:
        print('NOTE: with --capture-range-end=stop nsys only records the first cudaProfilerStart/Stop range; '
              'run one config per nsys invocation.')
    for name in args.configs:
        record = base_record(args, 'nsys')
        record['config'] = name
        record['requests'] = args.nsys_requests
        cold_ms = timed_cold_start(model, pair, args.seed, name, device)
        for _ in range(args.warmups):
            instrumented_request(model, name, pair, args.seed, StageTimer(device), [])
        B.sync(device)
        cudart = torch.cuda.cudart()
        cudart.cudaProfilerStart()
        wall_ms = []
        stage_results = []
        for index in range(args.nsys_requests):
            start = time.perf_counter_ns()
            timer = StageTimer(device)
            with torch.cuda.nvtx.range(f'request_{index}_{name}'):
                instrumented_request(model, name, pair, args.seed, timer, [])
                B.sync(device)
            wall_ms.append((time.perf_counter_ns() - start) / 1e6)
            stage_results.append(timer_as_dict(timer))
        B.sync(device)
        cudart.cudaProfilerStop()
        record['configs'][name] = dict(kind=config_kind(name), cold_start_ms=cold_ms,
                                       request_wall_ms=wall_ms, stages_per_request=stage_results)
        print(f'{name}: request wall ms {[round(v, 2) for v in wall_ms]}')
        write_json(out_dir / f'profile_nsys_{name}.json', record)


def run_nsys_batched(args, model, out_dir):
    """nsys mode for --batch-size R > 1: the same NVTX-annotated request loop on one batched request."""
    device = args.device
    r = args.batch_size
    inputs = batch_inputs_for(args)
    if len(args.configs) > 1:
        print('NOTE: with --capture-range-end=stop nsys only records the first cudaProfilerStart/Stop range; '
              'run one config per nsys invocation.')
    for name in args.configs:
        record = batch_record(args, 'nsys')
        record['config'] = name
        record['requests'] = args.nsys_requests
        cold_ms = batched_cold_start(model, name, inputs, device)
        for _ in range(args.warmups):
            B.apply_l2_policy(name, device, r)
            instrumented_batched_request(model, name, inputs, StageTimer(device), [])
        B.apply_l2_policy(name, device, r)  # one config per capture: set once, outside the profiled range
        B.sync(device)
        cudart = torch.cuda.cudart()
        cudart.cudaProfilerStart()
        wall_ms = []
        stage_results = []
        for index in range(args.nsys_requests):
            start = time.perf_counter_ns()
            timer = StageTimer(device)
            with torch.cuda.nvtx.range(f'request_{index}_{name}_r{r}'):
                instrumented_batched_request(model, name, inputs, timer, [])
                B.sync(device)
            wall_ms.append((time.perf_counter_ns() - start) / 1e6)
            stage_results.append(timer_as_dict(timer))
        B.sync(device)
        cudart.cudaProfilerStop()
        record['configs'][name] = dict(kind=config_kind(name), batch_size=r, cold_start_ms=cold_ms,
                                       request_wall_ms=wall_ms, stages_per_request=stage_results)
        print(f'{name} (R={r}): batched request wall ms {[round(v, 2) for v in wall_ms]}')
        write_json(out_dir / batch_file_name(f'profile_nsys_{name}.json', r), record)


# --------------------------------------------------------------------------------------------------
# Mode: ncu
# --------------------------------------------------------------------------------------------------

def run_ncu(args, model, out_dir):
    device = args.device
    name = args.configs[0]
    kind = config_kind(name)
    pair = M.image_pair(args.scene)
    record = base_record(args, 'ncu')
    record['config'] = name
    cold_ms = timed_cold_start(model, pair, args.seed, name, device)
    for _ in range(args.warmups):
        B.run(model, pair, args.seed, name)
    runner = B.get_runner(model, name)
    if kind == 'cuda_whole_graph':
        replay_scope = f'one {M.ROUNDS}-round whole-search graph replay'
    else:
        replay_scope = 'one per-round graph replay (last round of the last warm-up request)'
    # The static graph inputs still hold the last warm-up request, so the replay sees real data.
    B.sync(device)
    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    start = time.perf_counter_ns()
    with torch.cuda.nvtx.range(f'ncu_replay_{name}'):
        runner._graph.replay()
        B.sync(device)
    replay_wall_ms = (time.perf_counter_ns() - start) / 1e6
    cudart.cudaProfilerStop()

    suggested_skip = None
    if args.kernels_per_round is not None:
        suggested_skip = args.ncu_round * args.kernels_per_round
    record['configs'][name] = dict(
        kind=kind,
        cold_start_ms=cold_ms,
        replay_scope=replay_scope,
        replay_wall_ms=replay_wall_ms,
        kernels_per_round=args.kernels_per_round,
        ncu_round=args.ncu_round,
        suggested_launch_skip=suggested_skip,
        suggested_launch_count=args.kernels_per_round,
        note='Kernel selection is done by ncu --launch-skip/--launch-count (kernels counted from cudaProfilerStart).',
    )
    print(f'{name}: profiled {replay_scope} ({replay_wall_ms:.2f} ms wall), '
          f'kernels_per_round={args.kernels_per_round}, launch-skip={suggested_skip}')
    write_json(out_dir / f'profile_ncu_{name}.json', record)


def run_ncu_batched(args, model, out_dir):
    """ncu mode for --batch-size R > 1: one whole-search graph replay of the R-root runner."""
    device = args.device
    r = args.batch_size
    name = args.configs[0]
    inputs = batch_inputs_for(args)
    record = batch_record(args, 'ncu')
    record['config'] = name
    cold_ms = batched_cold_start(model, name, inputs, device)
    for _ in range(args.warmups):
        normal_batched_request(model, name, inputs, device)
    runner = B.get_batch_runner(model, name, r)
    replay_scope = f'one {M.ROUNDS}-round whole-search graph replay of R={r} roots'
    # The static graph inputs still hold the last warm-up request, so the replay sees real data.
    B.sync(device)
    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    start = time.perf_counter_ns()
    with torch.cuda.nvtx.range(f'ncu_replay_{name}_r{r}'):
        runner._graph.replay()
        B.sync(device)
    replay_wall_ms = (time.perf_counter_ns() - start) / 1e6
    cudart.cudaProfilerStop()

    suggested_skip = None
    if args.kernels_per_round is not None:
        suggested_skip = args.ncu_round * args.kernels_per_round
    record['configs'][name] = dict(
        kind=config_kind(name),
        batch_size=r,
        cold_start_ms=cold_ms,
        replay_scope=replay_scope,
        replay_wall_ms=replay_wall_ms,
        kernels_per_round=args.kernels_per_round,
        ncu_round=args.ncu_round,
        suggested_launch_skip=suggested_skip,
        suggested_launch_count=args.kernels_per_round,
        note='Kernel selection is done by ncu --launch-skip/--launch-count (kernels counted from cudaProfilerStart).',
    )
    print(f'{name}: profiled {replay_scope} ({replay_wall_ms:.2f} ms wall), '
          f'kernels_per_round={args.kernels_per_round}, launch-skip={suggested_skip}')
    write_json(out_dir / batch_file_name(f'profile_ncu_{name}.json', r), record)


# --------------------------------------------------------------------------------------------------
# Mode: stages (one CEM round split into 7 CUDA-graphed stages)
# --------------------------------------------------------------------------------------------------

def stage_order_for(fns):
    """Stage order of a make_stage_fns dict: ROUND_STAGES, plus 'conditioning' after 'sample' if present."""
    order = []
    for stage in ROUND_STAGES:
        order.append(stage)
        if stage == 'sample' and 'conditioning' in fns:
            order.append('conditioning')
    return order


def make_stage_fns(model, layout, use_cuda_attn, use_shared_window, device, hoist_conditioning=False,
                   mlp_impl='native', merge_shared_window=False, prefix_impl='native',
                   prefix_variant='default', slot_share_window=False, gemm_impl='torch', batch_size=1,
                   wide_chunk_roots=0, wide_chunk_min_depth=3, attn_impl='native', lt_nocopy=False,
                   lt_gelu_epilogue=False, d0_shortcut=False, flat_mod_gather=False, kv_slots=False,
                   splitk_fuse='off', side_norm=False, d2_three_part=False, narrow_gemm='off', fuse_partials=False,
                   fuse_attn_out=False, narrow_rows=NG.MAX_ROWS, merged_stream=False, cond_lt=False,
                   window_ahead=False, l2_discard=None, chunk_roots_by_depth=None, cond_per_depth=False):
    """Eager callables that split one CEM round (cuda_planner's cem_round) of R roots into stages.

    Every tensor has a leading R dimension (mean / std [R, 5, 10], eps / candidates [R, 300, 5, 10],
    z [R, 1, 192], target [R, 192]).

    sample(mean, std, eps) -> candidates
    conditioning(candidates) -> mods                         (only with hoist_conditioning)
    depth0(z, candidates[, mods]) -> (x, cache, pred)
    depthD(x, cache, candidates[, mods]) -> (x, cache, pred) for D = 1..4
    score_refit(pred, target, candidates) -> (mean, std, vals)

    The other arguments are the runner options of the config (see fast_rollout.rollout_fast_depth).
    Any non-default option sends the depth stages through rollout_fast_depth, otherwise they use
    optimized.rollout_depth. GEMM choices are the ones the runner build already tuned in this process,
    so the stages run the same kernels as the fused round. Root-group chunking (wide_chunk_roots or
    chunk_roots_by_depth) runs each depth stage as groups of g roots, like the round.
    With cond_per_depth, one stage cannot hand a table from depth 0 to depth 3, so the conditioning
    stage builds every group's adaLN table (a tuple) and each depth stage reads its own group's table.
    The GEMM work matches the round; only where the tables are built differs.
    Returns (dict of callables, tree plan).
    """
    plan = O.tree_plan(layout, str(device), batch_size=batch_size)
    materialize_plan = None
    if layout != 'independent':
        materialize_plan = plan
    batch_idx = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, M.ELITES)
    use_fast = hoist_conditioning or mlp_impl != 'native' or merge_shared_window or prefix_impl != 'native'
    use_fast = use_fast or slot_share_window or gemm_impl != 'torch' or wide_chunk_roots > 0
    use_fast = use_fast or attn_impl != 'native' or lt_nocopy or lt_gelu_epilogue
    use_fast = use_fast or d0_shortcut or flat_mod_gather or kv_slots
    use_fast = use_fast or splitk_fuse != 'off' or side_norm or d2_three_part
    use_fast = use_fast or narrow_gemm != 'off' or fuse_partials or fuse_attn_out
    use_fast = use_fast or narrow_rows != NG.MAX_ROWS or merged_stream or cond_lt or window_ahead
    use_fast = use_fast or chunk_roots_by_depth is not None
    use_fast = use_fast or cond_per_depth
    FR.check_gelu_options(lt_gelu_epilogue, gemm_impl)
    FR.check_prefix_options(prefix_impl, hoist_conditioning, prefix_variant)
    FR.check_slot_options(slot_share_window, hoist_conditioning)
    FR.check_gemm_options(gemm_impl, hoist_conditioning, mlp_impl, prefix_impl)
    FR.check_attn_options(attn_impl, use_cuda_attn)
    FR.check_nocopy_options(lt_nocopy, gemm_impl)
    FR.check_chunk_options(wide_chunk_roots, wide_chunk_min_depth, hoist_conditioning, mlp_impl, prefix_impl,
                           slot_share_window)
    FR.check_prefix_cache_options(d0_shortcut, kv_slots, attn_impl, prefix_impl)
    FR.check_flat_options(flat_mod_gather, hoist_conditioning)
    FR.check_splitk_options(splitk_fuse, gemm_impl, lt_nocopy)
    FR.check_side_norm_options(side_norm, merge_shared_window, attn_impl, lt_nocopy, lt_gelu_epilogue)
    FR.check_three_part_options(d2_three_part, kv_slots)
    FR.check_narrow_options(narrow_gemm, gemm_impl, lt_nocopy, splitk_fuse, lt_gelu_epilogue)
    FR.check_fuse_partials_options(fuse_partials, merge_shared_window, attn_impl, splitk_fuse, narrow_gemm)
    FR.check_fuse_attn_out_options(fuse_attn_out, narrow_gemm, attn_impl, kv_slots)
    FR.check_narrow_rows_options(narrow_rows, narrow_gemm)
    FR.check_merged_stream_options(merged_stream, merge_shared_window, attn_impl, fuse_partials, flat_mod_gather)
    FR.check_cond_lt_options(cond_lt, gemm_impl, hoist_conditioning)
    FR.check_window_ahead_options(window_ahead, hoist_conditioning, d0_shortcut, kv_slots, d2_three_part, attn_impl,
                                  prefix_impl, slot_share_window, fuse_attn_out, lt_gelu_epilogue)
    FR.check_l2_discard_options(l2_discard, merged_stream, window_ahead)
    FR.check_chunk_roots_by_depth(chunk_roots_by_depth, wide_chunk_roots, hoist_conditioning, mlp_impl, prefix_impl)
    FR.check_cond_per_depth_options(cond_per_depth, hoist_conditioning, flat_mod_gather, False, wide_chunk_roots,
                                    window_ahead)
    FR.check_depth_chunk_cond_options(chunk_roots_by_depth, cond_per_depth)
    # Group size of every depth (raises when a g < R does not divide R).
    depth_roots = None
    if chunk_roots_by_depth is not None:
        depth_roots = FR.depth_chunk_roots(chunk_roots_by_depth, batch_size, len(plan.counts))
    if l2_discard is not None:
        L2D.prepare(device)   # eager, before torch.compile traces the stages
    cond_drop = l2_discard == 'all'
    tables = None
    if hoist_conditioning:
        tables = FR.get_conditioning_tables(model, plan)
    chunk_plan = None
    chunk_tables = None
    if FR.chunk_group_count(batch_size, wide_chunk_roots) > 1:
        # The g-root plan and its tables, built eagerly before torch.compile traces the stages.
        chunk_plan = FR.get_chunk_plan(plan, wide_chunk_roots)
        chunk_tables = FR.get_conditioning_tables(model, chunk_plan)
    slot_maps = None
    if slot_share_window:
        slot_maps = FR.get_slot_share_maps(plan)  # eager, before torch.compile traces the stages
    chunk_slot_maps = None
    if slot_share_window and chunk_plan is not None:
        chunk_slot_maps = FR.get_slot_share_maps(chunk_plan)  # slot maps of the g-root plan, also eager
    packed = None
    if prefix_impl != 'native':
        packed = PP.get_packed_weights(model, device)
        if prefix_impl == 'persistent':
            PP.load_extension()  # build before torch.compile traces the stages
    flat_gather = None
    if flat_mod_gather:
        flat_gather = FR.get_flat_gather(plan)  # eager, before torch.compile traces the stages
    chunk_flat_gathers = None
    if flat_gather is not None and chunk_plan is not None:
        # Each group's rows of the flat indices, also eager.
        group_count = FR.chunk_group_count(batch_size, wide_chunk_roots)
        chunk_flat_gathers = FR.get_group_flat_gathers(flat_gather, group_count)
    depth_chunk_parts = None
    if depth_roots is not None:
        # The g-root pieces of each group size, also eager.
        depth_chunk_parts = FR.get_depth_chunk_parts(model, plan, depth_roots, slot_share_window, flat_gather)
    cond_schedule = None
    if cond_per_depth:
        cond_schedule = FR.get_cond_schedule(plan)  # eager, before torch.compile traces the stages

    def sample(mean_in, std_in, eps_in):
        candidates = eps_in * std_in.unsqueeze(1) + mean_in.unsqueeze(1)
        candidates = torch.cat((mean_in.unsqueeze(1), candidates[:, 1:]), dim=1)
        if materialize_plan is not None:
            candidates = materialize_plan.materialize(candidates)
        return candidates

    # None unless narrow_rows=480; then the adaLN GEMM tries the narrow kernels first, as in rollout_fast.
    cond_mode = FR.conditioning_narrow_mode(gemm_impl, lt_nocopy, splitk_fuse, narrow_gemm, narrow_rows)

    def conditioning(candidates):
        acts = candidates.reshape(-1, M.HORIZON, M.ACTION_DIM)
        if cond_per_depth:
            # The action embeddings, then one adaLN table per depth group (see the docstring).
            act = FR.conditioning_act(model, FR.hoisted_action_rows(acts, plan), gemm_impl, cond_lt)
            group_tables = []
            for group in cond_schedule.groups:
                group_tables.append(FR.cond_group_table(act, group, tables, gemm_impl=gemm_impl,
                                                        narrow_mode=cond_mode))
            return tuple(group_tables)
        if flat_mod_gather:
            return FR.hoisted_table(model, acts, plan, tables, gemm_impl=gemm_impl, narrow_mode=cond_mode,
                                    cond_lt=cond_lt, l2_drop=cond_drop)
        return FR.hoisted_conditioning(model, acts, plan, tables, gemm_impl=gemm_impl, narrow_mode=cond_mode,
                                       cond_lt=cond_lt, l2_drop=cond_drop)

    def run_depth(x, cache, candidates, depth, mods):
        if hoist_conditioning and mods is None:
            raise ValueError('Hoisted depth stages need the conditioning stage output (mods)')
        acts = candidates.reshape(-1, M.HORIZON, M.ACTION_DIM)
        if cache is not None:
            # optimized.prefix_step appends to the cache it gets. Copy it so a stage never changes its own
            # inputs: otherwise each warm-up call grows the K/V cache and the graph capture recompiles.
            # With window_ahead the cache is a dict, copied the same way.
            if isinstance(cache, dict):
                cache = dict(cache)
            else:
                cache = list(cache)
        mod_table = None
        depth_gather = flat_gather
        if cond_per_depth:
            # This depth's group table (from the conditioning stage's tuple) and the indices into it.
            group = cond_schedule.group_for(depth)
            mod_table = mods[cond_schedule.group_at[depth]]
            mods = FR.group_mods(mod_table, group, tables)
            depth_gather = group.gather
        elif flat_mod_gather:
            # The conditioning stage returned one flat table; the per-timestep mods are views of it.
            mod_table = mods
            mods = FR.split_table(mod_table, tables)
        # Same chunk options at every depth, unless chunk_roots_by_depth gives this depth its own group size.
        chunk_options = dict(wide_chunk_roots=wide_chunk_roots, wide_chunk_min_depth=wide_chunk_min_depth,
                             chunk_plan=chunk_plan, chunk_tables=chunk_tables, chunk_slot_maps=chunk_slot_maps,
                             chunk_flat_gathers=chunk_flat_gathers)
        if depth_roots is not None:
            chunk_options = FR.depth_chunk_options(depth_roots, depth, depth_chunk_parts)
        if use_fast:
            return FR.rollout_fast_depth(model, x, cache, acts, depth, plan, mods=mods, tables=tables,
                                         use_shared_window=use_shared_window, mlp_impl=mlp_impl,
                                         use_cuda_attn=use_cuda_attn,
                                         merge_shared_window=merge_shared_window,
                                         prefix_impl=prefix_impl, packed=packed,
                                         prefix_variant=prefix_variant,
                                         slot_share_window=slot_share_window, slot_maps=slot_maps,
                                         gemm_impl=gemm_impl, attn_impl=attn_impl, lt_nocopy=lt_nocopy,
                                         lt_gelu_epilogue=lt_gelu_epilogue, d0_shortcut=d0_shortcut,
                                         kv_slots=kv_slots, mod_table=mod_table, flat_gather=depth_gather,
                                         **chunk_options, splitk_fuse=splitk_fuse,
                                         side_norm=side_norm, d2_three_part=d2_three_part,
                                         narrow_gemm=narrow_gemm, fuse_partials=fuse_partials,
                                         fuse_attn_out=fuse_attn_out, narrow_rows=narrow_rows,
                                         merged_stream=merged_stream, window_ahead=window_ahead,
                                         l2_discard=l2_discard)
        return O.rollout_depth(model, x, cache, acts, depth, plan, raw_ops=True,
                               use_cuda_attn=use_cuda_attn, use_shared_window=use_shared_window)

    def depth0(z_in, candidates, mods=None):
        x = O.rollout_start(z_in, plan)
        return run_depth(x, None, candidates, 0, mods)

    def make_depth(depth):
        def depth_stage(x, cache, candidates, mods=None):
            return run_depth(x, cache, candidates, depth, mods)
        return depth_stage

    def score_refit(pred, target_in, candidates):
        pred = pred.reshape(batch_size, M.CANDIDATES, -1)
        costs = (pred - target_in[:, None]).square().sum(-1)
        vals, idx = torch.topk(costs, k=M.ELITES, dim=1, largest=False)
        elites = candidates[batch_idx, idx]
        return elites.mean(dim=1), elites.std(dim=1), vals

    fns = {'sample': sample}
    if hoist_conditioning:
        fns['conditioning'] = conditioning
    fns['depth0'] = depth0
    for depth in range(1, 5):
        fns[f'depth{depth}'] = make_depth(depth)
    fns['score_refit'] = score_refit
    return fns, plan


def run_stage_chain(fns, z, target, mean, std, eps):
    """Run the stages in order; returns (mean, std, vals) of the next round."""
    candidates = fns['sample'](mean, std, eps)
    extra = []
    if 'conditioning' in fns:
        extra.append(fns['conditioning'](candidates))
    x, cache, pred = fns['depth0'](z, candidates, *extra)
    for depth in range(1, 5):
        x, cache, pred = fns[f'depth{depth}'](x, cache, candidates, *extra)
    return fns['score_refit'](pred, target, candidates)


def count_linear_flops(model, fn, *args):
    """Run fn(*args) eagerly and count dense matmul FLOPs: 2 * rows * in * out for every nn.Linear
    and kernel-size-1 nn.Conv1d of `model` it calls. Returns (flops, fn's output)."""
    total = [0]

    def linear_hook(module, inputs):
        rows = inputs[0].numel() // module.in_features
        total[0] += 2 * rows * module.in_features * module.out_features

    def conv1x1_hook(module, inputs):
        x = inputs[0]  # [N, C, L]
        rows = x.shape[0] * x.shape[-1]
        in_per_group = module.in_channels // module.groups
        total[0] += 2 * rows * in_per_group * module.out_channels

    handles = []
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            handles.append(module.register_forward_pre_hook(linear_hook))
        elif isinstance(module, torch.nn.Conv1d) and tuple(module.kernel_size) == (1,):
            handles.append(module.register_forward_pre_hook(conv1x1_hook))
    try:
        with torch.inference_mode():
            output = fn(*args)
    finally:
        for handle in handles:
            handle.remove()
    return total[0], output


def hoisted_gemm_flops(model, plan):
    """FLOPs of the hoisted AdaLN GEMM: 2 * sum(U_t) * 192 * (6 layers * 6 * 192).

    It calls F.linear on concatenated weights, which the nn.Linear hooks cannot see.
    """
    layers = model.predictor.transformer.layers
    width = layers[0].adaLN_modulation[1].in_features
    outputs = 0
    for block in layers:
        outputs += block.adaLN_modulation[1].out_features
    return 2 * sum(plan.counts) * width * outputs


def count_stage_flops(model, fns, inputs, plan):
    """Eager pass over the stages. Returns ({stage: dense FLOPs}, eager (mean, std, vals))."""
    flops = {}
    flops['sample'], candidates = count_linear_flops(model, fns['sample'], inputs['mean'], inputs['std'], inputs['eps'])
    extra = []
    if 'conditioning' in fns:
        flops['conditioning'], mods = count_linear_flops(model, fns['conditioning'], candidates)
        flops['conditioning'] += hoisted_gemm_flops(model, plan)  # added by hand (see hoisted_gemm_flops)
        extra.append(mods)
    flops['depth0'], state = count_linear_flops(model, fns['depth0'], inputs['z'], candidates, *extra)
    for depth in range(1, 5):
        x, cache, pred = state
        stage = f'depth{depth}'
        flops[stage], state = count_linear_flops(model, fns[stage], x, cache, candidates, *extra)
    x, cache, pred = state
    flops['score_refit'], out = count_linear_flops(model, fns['score_refit'], pred, inputs['target'], candidates)
    return flops, out


def stage_rows(plan):
    """Rows of every stage for all roots of the plan (plan.counts already includes the R roots)."""
    candidate_rows = plan.batch_size * M.CANDIDATES
    rows = {'sample': candidate_rows, 'score_refit': candidate_rows, 'conditioning': sum(plan.counts)}
    for depth in range(5):
        rows[f'depth{depth}'] = plan.counts[depth]
    return rows


def round_inputs(model, pair, seed, device):
    """Static inputs of round 0 of the real request: scene latents and the first noise draw of `seed`."""
    pixels, goal = pair
    z = model.encode({'pixels': pixels.to(device)})['emb']
    target = model.encode({'pixels': goal.to(device)})['emb'][:, -1]
    gen = torch.Generator(device=device).manual_seed(seed)
    eps = torch.empty(1, M.CANDIDATES, M.HORIZON, M.ACTION_DIM, device=device)
    torch.randn(1, M.CANDIDATES, M.HORIZON, M.ACTION_DIM, generator=gen, device=device, out=eps)
    mean = torch.zeros(1, M.HORIZON, M.ACTION_DIM, device=device)
    std = torch.ones_like(mean)
    return dict(z=z.clone(), target=target.clone(), mean=mean, std=std, eps=eps)


def batch_round_inputs(model, pixels, goals, seeds, device):
    """round_inputs for R independent roots: round 0 of the batched request.

    z / target come from the runner's eager batched encode of the R images; root i's eps is the first
    [300, 5, 10] draw of a generator seeded with seeds[i] (the runner's per-root noise fill).
    """
    r = len(seeds)
    z = model.encode({'pixels': pixels.to(device)})['emb']
    target = model.encode({'pixels': goals.to(device)})['emb'][:, -1]
    eps = torch.empty(r, M.CANDIDATES, M.HORIZON, M.ACTION_DIM, device=device)
    for i, seed in enumerate(seeds):
        gen = torch.Generator(device=device).manual_seed(int(seed))
        torch.randn(M.CANDIDATES, M.HORIZON, M.ACTION_DIM, generator=gen, device=device, out=eps[i])
    mean = torch.zeros(r, M.HORIZON, M.ACTION_DIM, device=device)
    std = torch.ones_like(mean)
    return dict(z=z.clone(), target=target.clone(), mean=mean, std=std, eps=eps)


def clone_nested(obj):
    """Clone every tensor of nested tuples/lists/dicts (None stays None). Call it outside any graph capture.

    A dict (the window_ahead cache {'prefix', 'slot0'[, 'slot1']}) becomes a new dict with the same keys
    in the same order.
    """
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(clone_nested(item) for item in obj)
    if isinstance(obj, list):
        return [clone_nested(item) for item in obj]
    if isinstance(obj, dict):
        out = {}
        for key in obj:
            out[key] = clone_nested(obj[key])
        return out
    raise TypeError(f'clone_nested: unsupported type {type(obj).__name__}')


def key_names(keys):
    """Sorted text of a set of dict keys (for error messages)."""
    names = []
    for key in keys:
        names.append(repr(key))
    return ', '.join(sorted(names))


def copy_nested(dst, src):
    """dst.copy_(src) for every tensor of two nested tuples/lists/dicts with the same structure.

    Dicts must have the same keys (a TypeError names the missing and extra keys); their values are copied in dst's
    key order.
    """
    if dst is None and src is None:
        return
    if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
        dst.copy_(src)
        return
    same_kind = isinstance(dst, (tuple, list)) and isinstance(src, (tuple, list))
    if same_kind and len(dst) == len(src):
        for dst_item, src_item in zip(dst, src):
            copy_nested(dst_item, src_item)
        return
    if isinstance(dst, dict) and isinstance(src, dict):
        missing = set(dst) - set(src)
        extra = set(src) - set(dst)
        if missing or extra:
            raise TypeError(f'copy_nested: dict keys differ (missing in src: [{key_names(missing)}], '
                            f'extra in src: [{key_names(extra)}])')
        for key in dst:
            copy_nested(dst[key], src[key])
        return
    raise TypeError(f'copy_nested: structures differ ({type(dst).__name__} vs {type(src).__name__})')


class StageRun:
    """One compiled stage on fixed inputs, replayed from its own CUDA graph when the capture works.

    If the capture fails (for example a dynamo recompile inside it), the error is recorded and the stage
    is timed with CUDA events around eager calls of the compiled function instead ('events_no_graph').
    """

    def __init__(self, name, fn, args, window=None):
        self.name = name
        self.fn = fn
        self.args = args
        self.window = window  # l2_policy window set on every kernel node of the graph (None: plain capture)
        self.l2_nodes = None
        self.graph = None
        self.outputs = None
        self.timing_method = None
        self.capture_error = None

    def capture(self, device):
        """Warm up, capture and replay once (so the outputs hold real values). Returns the outputs."""
        try:
            self.outputs = self._capture(device)
            self.timing_method = 'cuda_graph'
        except Exception as error:  # record why, then fall back to timing without a graph
            self.graph = None
            self.capture_error = f'{type(error).__name__}: {error}'
            self.timing_method = 'events_no_graph'
            print(f'  {self.name}: CUDA graph capture failed, timing without a graph. {self.capture_error}')
            torch.cuda.synchronize(device)
            self.outputs = self.fn(*self.args)
            torch.cuda.synchronize(device)
        return self.outputs

    def _capture(self, device):
        import torch._dynamo
        # Side-stream warm-up as in cuda_planner.py, then one more call on the current stream.
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for _ in range(3):
                self.fn(*self.args)
        torch.cuda.current_stream(device).wait_stream(side)
        torch.cuda.synchronize(device)
        self.fn(*self.args)
        torch.cuda.synchronize(device)
        # A recompile during capture fails deep inside dynamo; make it a clear RecompileError instead
        # (its message names the guard that failed).
        with torch._dynamo.config.patch(error_on_recompile=True):
            if self.window is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    outputs = self.fn(*self.args)
            else:
                holder = {}

                def record():
                    holder['outputs'] = self.fn(*self.args)

                graph, self.l2_nodes = L2P.capture(device, self.window, record)
                outputs = holder['outputs']
        torch.cuda.synchronize(device)
        graph.replay()
        torch.cuda.synchronize(device)
        self.graph = graph
        return outputs

    def run(self):
        """Replay the graph (static outputs) or call the compiled stage again (new outputs)."""
        if self.graph is not None:
            self.graph.replay()
        else:
            self.outputs = self.fn(*self.args)
        return self.outputs

    def describe(self):
        rec = {'timing_method': self.timing_method}
        if self.capture_error is not None:
            rec['capture_error'] = self.capture_error
        if self.window is not None:
            rec['l2_graph_kernel_nodes'] = self.l2_nodes
        return rec


def capture_stage_graphs(fns, inputs, device, window=None):
    """Capture each stage alone, always on ordinary cloned tensors (never on another graph's outputs).

    candidates (and mods) are cloned once and shared by all later stages; each depth's (x, cache, pred)
    is cloned into the next depth's inputs; depth4's pred is cloned for score_refit. A cache may be None,
    a per-layer list, or a dict of those (window_ahead).
    window: l2_policy window set on every kernel node of every stage graph (None: plain captures).
    Returns (runs {stage: StageRun}, links [(stage, cloned destination of its outputs, or None)]).
    """
    runs = {}
    links = []

    def capture_stage(stage, args):
        run = StageRun(stage, fns[stage], args, window=window)
        outputs = run.capture(device)
        runs[stage] = run
        return outputs

    candidates = clone_nested(capture_stage('sample', (inputs['mean'], inputs['std'], inputs['eps'])))
    links.append(('sample', candidates))
    extra = ()
    if 'conditioning' in fns:
        mods = clone_nested(capture_stage('conditioning', (candidates,)))
        links.append(('conditioning', mods))
        extra = (mods,)
    state = clone_nested(capture_stage('depth0', (inputs['z'], candidates) + extra))
    links.append(('depth0', state))
    for depth in range(1, 5):
        stage = f'depth{depth}'
        x, cache, pred = state
        state = clone_nested(capture_stage(stage, (x, cache, candidates) + extra))
        links.append((stage, state))
    x, cache, pred = state
    capture_stage('score_refit', (pred, inputs['target'], candidates))
    links.append(('score_refit', None))
    return runs, links


def make_replay_chain(runs, links):
    """Function that runs every stage in order and copies its outputs into the next stage's inputs."""
    def replay_chain():
        outputs = None
        for stage, destination in links:
            outputs = runs[stage].run()
            if destination is not None:
                copy_nested(destination, outputs)
        return outputs
    return replay_chain


def time_replays(replay_fn, repeats, device, warm=3):
    """GPU ms (CUDA events) of `repeats` calls of replay_fn after `warm` untimed calls."""
    for _ in range(warm):
        replay_fn()
    torch.cuda.synchronize(device)
    samples = []
    for _ in range(repeats):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        replay_fn()
        end_event.record()
        end_event.synchronize()
        samples.append(start_event.elapsed_time(end_event))
    return samples


def timing_record(samples, resamples):
    summary = S.summarize_timings(samples, resamples=resamples)
    return dict(samples_ms=samples, summary=summary, median_ms=summary['median_ms'])


def round_diff(a, b):
    """Max absolute difference of each round output (mean, std, vals) of a against b."""
    out = {}
    for key, left, right in zip(('mean', 'std', 'vals'), a, b):
        out[key] = float((left - right).abs().max())
    return out


def vals_relative_diff(a, b):
    """Max |a.vals - b.vals| / max(1, max |b.vals|), with b the reference round output (mean, std, vals)."""
    vals_a = a[2]
    vals_b = b[2]
    diff = float((vals_a - vals_b).abs().max())
    scale = max(1.0, float(vals_b.abs().max()))
    return diff / scale


STAGE_CHECK_TOLERANCE = 1e-5
STAGE_CHECK_RULE = ('mean and std: max absolute difference <= tolerance; vals (elite CEM costs, ~1e2-1e3): '
                    'max absolute difference / max(1, max |fused vals|) <= tolerance')


def stage_check(staged_out, one_out, eager_out, fused_out, tolerance=STAGE_CHECK_TOLERANCE):
    """Output check of the staged variants against the fused round (each output is (mean, std, vals)).

    The elite costs 'vals' are large, so FP32 summation-order noise is ~1e-4 absolute but ~1e-7 relative.
    'vals' is checked relative to the reference magnitude; mean and std are checked absolute."""
    variants = (('staged_chain', staged_out), ('staged_one_graph', one_out), ('eager_stages', eager_out))
    check = dict(tolerance=tolerance, tolerance_rule=STAGE_CHECK_RULE)
    for label, out in variants:
        check[f'{label}_vs_full_round_fused_max_abs'] = round_diff(out, fused_out)
    for label, out in variants:
        check[f'{label}_vs_full_round_fused_vals_max_rel'] = vals_relative_diff(out, fused_out)
    chain_abs = check['staged_chain_vs_full_round_fused_max_abs']
    chain_rel = check['staged_chain_vs_full_round_fused_vals_max_rel']
    mean_ok = chain_abs['mean'] <= tolerance
    std_ok = chain_abs['std'] <= tolerance
    vals_ok = chain_rel <= tolerance
    check['staged_chain_within_tolerance'] = mean_ok and std_ok and vals_ok
    return check


# --------------------------------------------------------------------------------------------------
# Energy per stage graph (--stage-energy-seconds) and one profiled replay per graph (--stage-graph-replays-only)
# --------------------------------------------------------------------------------------------------

def synchronize(device):
    """torch.cuda.synchronize on CUDA; nothing elsewhere (the CPU tests run the stage machinery eagerly)."""
    if is_cuda(device):
        torch.cuda.synchronize(device)


def smi_mean(summary, field):
    """Mean of one nvidia-smi column of a GpuSampler summary, or None (skipped sampler, no samples)."""
    columns = summary.get('columns') or {}
    column = columns.get(field)
    if not column:
        return None
    return column['mean']


def replay_back_to_back(run_fn, seconds, device):
    """Call run_fn back-to-back until `seconds` of host time passed (at least once), then wait for the device.

    Returns (calls, seconds from the first call to the end of the device work)."""
    calls = 0
    start = time.perf_counter()
    while True:
        run_fn()
        calls += 1
        if time.perf_counter() - start >= seconds:
            break
    synchronize(device)
    return calls, time.perf_counter() - start


def measure_idle_power(seconds, device, csv_path):
    """nvidia-smi samples of an idle GPU for `seconds` (no work queued)."""
    sampler = GpuSampler(csv_path, device)
    sampler.start()
    try:
        synchronize(device)
        window_start = datetime.datetime.now()
        time.sleep(seconds)
        window_end = datetime.datetime.now()
    finally:
        sampler.stop()
    gpu = sampler.window_summary(window_start, window_end)
    return dict(seconds=seconds, mean_power_w=smi_mean(gpu, 'power.draw'),
                mean_sm_clock_mhz=smi_mean(gpu, 'clocks.sm'), mean_temp_c=smi_mean(gpu, 'temperature.gpu'),
                smi_samples=gpu.get('samples'), smi_skipped=gpu.get('reason'), csv=str(csv_path))


def measure_replay_energy(run_fn, seconds, warmup_s, device, csv_path):
    """Back-to-back replays of one graph for `seconds` while nvidia-smi samples power, SM clock and temperature.

    The sampler starts first, then `warmup_s` of uncounted replays let the reading settle (power.draw is an average
    over about one second on recent GPUs). Only the samples inside the counted window are used; if none is (the
    nvidia-smi and host clocks disagree), every sample is used and window_fallback is True."""
    sampler = GpuSampler(csv_path, device)
    sampler.start()
    try:
        if warmup_s > 0:
            replay_back_to_back(run_fn, warmup_s, device)
        window_start = datetime.datetime.now()
        replays, elapsed = replay_back_to_back(run_fn, seconds, device)
        window_end = datetime.datetime.now()
    finally:
        sampler.stop()
    gpu = sampler.window_summary(window_start, window_end)
    window_fallback = False
    if not gpu.get('skipped') and not gpu.get('samples'):
        gpu = sampler.summary()
        window_fallback = True
    power = smi_mean(gpu, 'power.draw')
    rec = dict(replays=replays, seconds=elapsed, ms_per_replay=elapsed * 1e3 / replays,
               mean_power_w=power, mean_sm_clock_mhz=smi_mean(gpu, 'clocks.sm'),
               mean_temp_c=smi_mean(gpu, 'temperature.gpu'), smi_samples=gpu.get('samples'),
               power_cap_samples=gpu.get('power_cap_samples'), window_fallback=window_fallback, csv=str(csv_path))
    if gpu.get('skipped'):
        rec['smi_skipped'] = gpu.get('reason')
    rec['j_per_replay'] = None
    if power is not None:
        rec['j_per_replay'] = power * elapsed / replays
    return rec


def add_energy_shares(stages, labels, r, idle_w):
    """Per planning request (/ R), above idle, and the share of the fused round's J per replay."""
    fused_j = None
    if FUSED_LABEL in stages:
        fused_j = stages[FUSED_LABEL]['j_per_replay']
    for label in labels:
        rec = stages[label]
        j = rec['j_per_replay']
        rec['j_per_planning_request'] = None
        rec['j_per_replay_above_idle'] = None
        rec['share_of_round'] = None
        if j is None:
            continue
        rec['j_per_planning_request'] = j / r
        if idle_w is not None:
            rec['j_per_replay_above_idle'] = (rec['mean_power_w'] - idle_w) * rec['seconds'] / rec['replays']
        if fused_j:
            rec['share_of_round'] = j / fused_j


def stage_energy_sum(stages, labels):
    """Sum of the stages' J per replay (every label except the fused round), or None when one is missing."""
    total = 0.0
    for label in labels:
        if label == FUSED_LABEL:
            continue
        j = stages[label]['j_per_replay']
        if j is None:
            return None
        total += j
    return total


def measure_stage_energy(runs, labels, r, seconds, device, csv_dir, cooldown_s=3.0, warmup_s=1.0):
    """Energy of every captured graph of the round, measured one graph after the other.

    runs: {label: StageRun}; labels: the stages, then FUSED_LABEL. Idle power is sampled once first.
    Before each graph the GPU idles cooldown_s so heat from one graph carries less into the next. Each graph
    replays for warmup_s (not counted), then for `seconds` with nvidia-smi sampling.
    One replay is one CEM round of R roots: J per replay = mean W x seconds / replays,
    J per planning request = J per replay / R, share_of_round = J per replay / the fused round's J per replay.
    """
    csv_dir.mkdir(parents=True, exist_ok=True)
    synchronize(device)
    time.sleep(cooldown_s)
    idle = measure_idle_power(cooldown_s, device, csv_dir / 'idle.csv')
    print(f"  stage energy: idle {idle['mean_power_w']} W")
    stages = {}
    for label in labels:
        time.sleep(cooldown_s)
        run = runs[label]
        rec = measure_replay_energy(run.run, seconds, warmup_s, device, csv_dir / f'{label}.csv')
        rec['timing_method'] = run.timing_method
        stages[label] = rec
        print(f"  stage energy {label}: {rec['replays']} replays in {rec['seconds']:.1f} s, "
              f"{rec['mean_power_w']} W, {rec['mean_sm_clock_mhz']} MHz, {rec['j_per_replay']} J per replay")
    add_energy_shares(stages, labels, r, idle['mean_power_w'])
    sum_j = stage_energy_sum(stages, labels)
    fused_j = None
    if FUSED_LABEL in stages:
        fused_j = stages[FUSED_LABEL]['j_per_replay']
    ratio = None
    if sum_j is not None and fused_j:
        ratio = sum_j / fused_j
    return dict(
        seconds_requested=seconds,
        warmup_s=warmup_s,
        cooldown_s=cooldown_s,
        batch_size=r,
        rounds_per_request=M.ROUNDS,
        order=list(labels),
        idle=idle,
        stages=stages,
        sum_of_stages_j_per_replay=sum_j,
        full_round_fused_j_per_replay=fused_j,
        sum_of_stages_over_fused=ratio,
        note=('One replay = one CEM round of R roots. j_per_planning_request = j_per_replay / R (per round; a '
              f'request runs {M.ROUNDS} rounds). share_of_round = j_per_replay / the fused round\'s. Back-to-back '
              'replays of a tiny graph include launch gaps, so its mean power is closer to idle than inside a round.'),
    )


def graph_order_file_name(name, r):
    """File name of the replay-order JSON written by --stage-graph-replays-only."""
    return f'gsncu_order_{name}_r{r}.json'


def profiler_start(device):
    if is_cuda(device):
        torch.cuda.cudart().cudaProfilerStart()


def profiler_stop(device):
    if is_cuda(device):
        torch.cuda.cudart().cudaProfilerStop()


def profiled_graph_replays(runs, labels, device):
    """One replay of every graph in `labels` order between cudaProfilerStart / Stop.

    Under `ncu --profile-from-start off --graph-profiling graph` this profiles exactly these replays, one ncu result
    each, in this order. A stage whose capture failed (no graph) stays outside the range: its eager kernels would
    add results. Returns (order [{index, stage}], skipped [{stage, timing_method, capture_error}]).
    """
    order = []
    skipped = []
    synchronize(device)
    profiler_start(device)
    try:
        for label in labels:
            run = runs[label]
            if run.graph is None:
                skipped.append(dict(stage=label, timing_method=run.timing_method, capture_error=run.capture_error))
                continue
            with nvtx_range(f'graph_stage_{label}', device):
                run.run()
                synchronize(device)
            order.append(dict(index=len(order), stage=label))
    finally:
        profiler_stop(device)
    return order, skipped


@torch.inference_mode()
def profile_round_stages(args, model, name):
    """Run profile_round_stages_in_mode inside the config's GEMM selection modes.

    lt_gemm, narrow_gemm and epilogue_gemm pick kernels from the active modes at trace time. The runner
    build, stage tracing, capture and timing all run inside the config's modes, so the stages use the
    same kernel choices as the runner's fused round.
    """
    options = B.RUNNER_OPTIONS.get(name, {})
    backends = LT.resolve_gemm_backends(options.get('gemm_backends', LT.DEFAULT_GEMM_BACKENDS))
    tune_mode = options.get('lt_tune_mode', LT.DEFAULT_TUNE_MODE)
    lt_search = options.get('lt_search', 'heuristic')
    narrow_async = bool(options.get('narrow_async', False))
    narrow_stages6 = bool(options.get('narrow_stages6', False))
    narrow_cold0 = bool(options.get('narrow_cold0', False))
    narrow_async_prefer = options.get('narrow_async_prefer')
    narrow_bn_gelu = bool(options.get('narrow_bn_gelu', False))
    action_fuse = bool(options.get('action_fuse', False))
    narrow_wide192 = bool(options.get('narrow_wide192', False))
    with LT.using_tune_mode(tune_mode), LT.using_gemm_backends(backends), LT.search_mode(lt_search):
        with NG.async_mode(narrow_async):
            with NG.stages6_mode(narrow_stages6):
                with NG.cold0_mode(narrow_cold0):
                    with NG.prefer_mode(narrow_async_prefer):
                        with EG.bn_gelu_mode(narrow_bn_gelu):
                            with EG.action_mode(action_fuse):
                                with NG.w192_mode(narrow_wide192):
                                    return profile_round_stages_in_mode(args, model, name)


def profile_round_stages_in_mode(args, model, name):
    device = model_device(model)
    _, layout, use_cuda_attn, use_shared_window = B.CONFIGS[name]
    options = B.RUNNER_OPTIONS.get(name, {})
    hoist = bool(options.get('hoist_conditioning', False))
    mlp_impl = options.get('mlp_impl', 'native')
    merge = bool(options.get('merge_shared_window', False))
    slot_share = bool(options.get('slot_share_window', False))
    gemm_impl = options.get('gemm_impl', 'torch')
    l2_persist = bool(options.get('l2_persist', False))
    l2_persist0 = int(options.get('l2_persist0', 0))   # persisting L2 budget (MiB) for the depth-0 weights
    l2_persist0_window = int(options.get('l2_persist0_window', 0))   # access window (MiB), may exceed the budget
    l2_persist0_max_r = int(options.get('l2_persist0_max_r', 0))   # budget only for R <= this (0 = every R)
    l2_persist0_order = options.get('l2_persist0_order', 'program')   # packing order of the weights in the window
    prefix_impl = options.get('prefix_impl', 'native')
    # Root-group chunking: the depth stages run in groups of g roots like the runner's round.
    chunk_roots = options.get('wide_chunk_roots', 0)
    chunk_min_depth = options.get('wide_chunk_min_depth', 3)
    # Or a group size per depth (None: use the two options above).
    chunk_by_depth = options.get('chunk_roots_by_depth')
    # The stages use the same attention and GEMM input path as the runner's round.
    attn_impl = options.get('attn_impl', 'native')
    lt_nocopy = bool(options.get('lt_nocopy', False))
    # The stages also use the runner's GELU-epilogue choice (the eager FLOP pass stays unfused).
    lt_gelu_epilogue = bool(options.get('lt_gelu_epilogue', False))
    # The search mode is already active (set by profile_round_stages); it is only recorded here.
    lt_search = options.get('lt_search', 'heuristic')
    d0_shortcut = bool(options.get('d0_shortcut', False))
    flat_mod_gather = bool(options.get('flat_mod_gather', False))
    kv_slots = bool(options.get('kv_slots', False))
    splitk_fuse = options.get('splitk_fuse', 'off')
    side_norm = bool(options.get('side_norm', False))
    d2_three_part = bool(options.get('d2_three_part', False))
    narrow_gemm = options.get('narrow_gemm', 'off')
    fuse_partials = bool(options.get('fuse_partials', False))
    fuse_attn_out = bool(options.get('fuse_attn_out', False))
    narrow_rows = int(options.get('narrow_rows', NG.MAX_ROWS))
    merged_stream = bool(options.get('merged_stream', False))
    cond_lt = bool(options.get('cond_lt', False))
    window_ahead = bool(options.get('window_ahead', False))
    l2_discard = options.get('l2_discard')   # drop the same dead intermediates from L2 as the round
    cond_per_depth = bool(options.get('cond_per_depth', False))   # one adaLN table per group of depths
    prefix_variant = PP.DEFAULT_VARIANT
    if prefix_impl == 'persistent':
        # 'env' reads $LEWM_PERSIST_VARIANT, like the runner does when it is built.
        prefix_variant = PP.resolve_variant(options.get('persist_variant', PP.DEFAULT_VARIANT))
    # Batch size R (--batch-size): R roots per round, using the runner built for that R.
    r = getattr(args, 'batch_size', 1)
    # Above l2_persist0_max_r the runner has no L2 budget (no packed copy, no window); mirror that here.
    l2_persist0 = L2P.budget_at(l2_persist0, l2_persist0_max_r, r)
    if l2_persist0 == 0:
        l2_persist0_window = 0
        l2_persist0_order = 'program'   # no window, so no packing order either
    build_start = time.perf_counter()

    # Production runner through the normal request path (compiles the fused round, captures 30 rounds).
    if r == 1:
        pair = M.image_pair(args.scene)
        B.run(model, pair, args.seed, name)
        runner = B.get_runner(model, name)
    else:
        _, pixels, goals, seeds = B.batch_inputs(args.scene, args.seed, r)
        runner = B.get_runner(model, name, batch_size=r)
        B.apply_l2_policy(name, str(device), r)  # runner.request does not go through B.run
        runner.request(pixels, goals, seeds)
    if runner._graph is None:
        runner._build(device)
    window = None
    if l2_persist or l2_persist0 > 0:
        # The stages run on the runner's model copy with packed weights, and every stage graph gets the
        # runner's L2 window (B.run above already set the persisting limit).
        model = runner.model
        window = runner.l2_window

    if r == 1:
        inputs = round_inputs(model, pair, args.seed, device)
    else:
        inputs = batch_round_inputs(model, pixels, goals, seeds, device)
    # The eager FLOP pass uses the native MLP, native prefix steps and torch GEMMs (same math), so the
    # nn.Linear hooks see every GEMM.
    eager_fns, plan = make_stage_fns(model, layout, use_cuda_attn, use_shared_window, device,
                                     hoist_conditioning=hoist, mlp_impl='native', merge_shared_window=merge,
                                     slot_share_window=slot_share, batch_size=r, wide_chunk_roots=chunk_roots,
                                     wide_chunk_min_depth=chunk_min_depth, chunk_roots_by_depth=chunk_by_depth)
    # gemm_impl 'cublaslt': the runner's build above tuned this layout's GEMM shapes, so the timed
    # stages use the same cuBLASLt algorithms as the fused round.
    timed_fns, _ = make_stage_fns(model, layout, use_cuda_attn, use_shared_window, device,
                                  hoist_conditioning=hoist, mlp_impl=mlp_impl, merge_shared_window=merge,
                                  prefix_impl=prefix_impl, prefix_variant=prefix_variant,
                                  slot_share_window=slot_share, gemm_impl=gemm_impl, batch_size=r,
                                  wide_chunk_roots=chunk_roots, wide_chunk_min_depth=chunk_min_depth,
                                  attn_impl=attn_impl, lt_nocopy=lt_nocopy, lt_gelu_epilogue=lt_gelu_epilogue,
                                  d0_shortcut=d0_shortcut, flat_mod_gather=flat_mod_gather, kv_slots=kv_slots,
                                  splitk_fuse=splitk_fuse, side_norm=side_norm, d2_three_part=d2_three_part,
                                  narrow_gemm=narrow_gemm, fuse_partials=fuse_partials, fuse_attn_out=fuse_attn_out,
                                  narrow_rows=narrow_rows, merged_stream=merged_stream, cond_lt=cond_lt,
                                  window_ahead=window_ahead, l2_discard=l2_discard,
                                  chunk_roots_by_depth=chunk_by_depth, cond_per_depth=cond_per_depth)
    stage_order = stage_order_for(timed_fns)
    compiled_fns = {}
    for stage in stage_order:
        compiled_fns[stage] = torch.compile(timed_fns[stage], mode=COMPILE_MODE, dynamic=False)

    # Eager pass: dense FLOPs per stage and an eager reference output.
    flops, eager_out = count_stage_flops(model, eager_fns, inputs, plan)

    round_args = (inputs['z'], inputs['target'], inputs['mean'], inputs['std'], inputs['eps'])
    fused = StageRun('full_round_fused', runner._compiled_round, round_args, window=window)
    fused.capture(device)
    runs, links = capture_stage_graphs(compiled_fns, inputs, device, window=window)
    replay_chain = make_replay_chain(runs, links)
    # Every captured graph of the round (the stages, then the fused round), for the energy and ncu runs.
    graph_runs = dict(runs)
    graph_runs[FUSED_LABEL] = fused
    graph_labels = stage_order + [FUSED_LABEL]
    if getattr(args, 'stage_graph_replays_only', False):
        order, skipped = profiled_graph_replays(graph_runs, graph_labels, device)
        build_s = time.perf_counter() - build_start
        return replays_only_result(name, options, r, plan, graph_runs, graph_labels, order, skipped, build_s)

    def staged_round(z, target, mean, std, eps):
        return run_stage_chain(compiled_fns, z, target, mean, std, eps)

    one = StageRun('staged_one_graph', staged_round, round_args, window=window)
    one.capture(device)
    build_s = time.perf_counter() - build_start

    resamples = args.bootstrap_resamples
    rows = stage_rows(plan)
    stages = {}
    for stage in stage_order:
        run = runs[stage]
        samples = time_replays(run.run, args.repeats, device)
        rec = timing_record(samples, resamples)
        rec['rows'] = rows[stage]
        rec['dense_linear_flops'] = flops[stage]
        rec['gflop'] = flops[stage] / 1e9
        rec.update(run.describe())
        stages[stage] = rec
        print(f"  {stage}: rows={rec['rows']} median={rec['median_ms']:.4f} ms gflop={rec['gflop']:.3f} "
              f"({rec['timing_method']})")

    fused_rec = timing_record(time_replays(fused.run, args.repeats, device), resamples)
    fused_rec.update(fused.describe())
    one_rec = timing_record(time_replays(one.run, args.repeats, device), resamples)
    one_rec.update(one.describe())
    chain = timing_record(time_replays(replay_chain, args.repeats, device), resamples)
    chain['stage_timing_methods'] = {stage: runs[stage].timing_method for stage in stage_order}
    chain['note'] = ("Replays every stage, then copies its outputs into the next stage's cloned static "
                     'inputs, so this time includes those inter-stage copies.')
    sum_of_medians = sum(stages[stage]['median_ms'] for stage in stage_order)

    # Output check (recorded, not enforced): recompute every variant once from the same static inputs.
    staged_out = replay_chain()
    fused_out = fused.run()
    one_out = one.run()
    torch.cuda.synchronize(device)
    check = stage_check(staged_out, one_out, eager_out, fused_out)

    # Energy per graph, after the timing above (off unless --stage-energy-seconds > 0).
    stage_energy = None
    energy_seconds = getattr(args, 'stage_energy_seconds', 0.0)
    if energy_seconds > 0:
        csv_dir = Path(args.output_dir) / STAGE_ENERGY_DIR / batch_file_name(name, r)
        stage_energy = measure_stage_energy(graph_runs, graph_labels, r, energy_seconds, device, csv_dir,
                                            cooldown_s=getattr(args, 'stage_energy_cooldown', 3.0),
                                            warmup_s=getattr(args, 'stage_energy_warmup', 1.0))

    notes = ['Eager FLOP pass uses the native MLP (same math); the hoisted AdaLN GEMM FLOPs are added to '
             "the 'conditioning' stage by hand."]
    if B.uses_graph_encoder(name):
        notes.append('graph_encoder only changes image encoding, not the CEM round profiled here.')
    if prefix_impl != 'native':
        notes.append(f'prefix_impl={prefix_impl!r}: prefix depths with at most {PP.MAX_ROWS} rows run as one '
                     'persistent kernel in the timed stages; the eager FLOP pass counts the same GEMMs natively.')
    if prefix_impl == 'persistent':
        notes.append(f'persistent kernel variant: {prefix_variant!r}.')
    if gemm_impl != 'torch':
        notes.append(f'gemm_impl={gemm_impl!r}: the timed stages use the cuBLASLt algorithms tuned by the '
                     'runner build (lt_report); the eager FLOP pass and its reference output use F.linear.')
    if l2_persist:
        notes.append('l2_persist: every stage graph (and both one-graph rounds) carries the runner\'s L2 access '
                     'policy window over its packed weights; the persisting limit is the device maximum.')
    if l2_persist0 > 0:
        notes.append(f'l2_persist0={l2_persist0}: every stage graph (and both one-graph rounds) carries the runner\'s '
                     'L2 access policy window over its packed depth-0 weights; the persisting limit is the budget.')
    if l2_persist0_window > 0:
        notes.append(f'l2_persist0_window={l2_persist0_window}: the window packs up to {l2_persist0_window} MiB of '
                     'depth-0 weights, more than the budget, so its hit ratio is below 1.')
    if l2_persist0_max_r > 0:
        notes.append(f'l2_persist0_max_r={l2_persist0_max_r}: the budget only for R <= {l2_persist0_max_r}; at '
                     f'R={r} the budget is {l2_persist0} MiB (0: no packed copy, no window, no persisting limit).')
    if l2_persist0_order != 'program':
        notes.append(f'l2_persist0_order={l2_persist0_order!r}: the window packs the depth-0 Linears in that order '
                     '(the runner\'s packed copy and window, reused by every stage graph).')
    if cond_per_depth:
        notes.append('cond_per_depth=True: the conditioning stage makes every group\'s adaLN table (one GEMM per '
                     'group); the round makes each one right before its group\'s first depth.')
    if lt_search != 'heuristic':
        notes.append(f'lt_search={lt_search!r}: the stages are traced, captured and timed in that lt_gemm search '
                     'mode, so they use the runner build\'s cuBLASLt choices of that search.')
    if l2_discard is not None:
        notes.append(f'l2_discard={l2_discard!r}: the timed stages drop the same dead intermediates from L2 as the '
                     'fused round (every site and its `after` tensor are inside one stage); the eager FLOP pass does '
                     'not.')
    for option in STAGES_UNMIRRORED_OPTIONS:
        value = options.get(option)
        if value and value != 'off':
            notes.append(f'{option}={options[option]!r} is not reproduced by the stage functions (the fused round '
                         'is the runner\'s own compiled round).')

    if FR.chunk_group_count(r, chunk_roots) > 1:
        notes.append(f'wide_chunk_roots={chunk_roots}: every depth stage >= {chunk_min_depth} runs as '
                     f'{r // chunk_roots} sequential groups of {chunk_roots} roots (rows are for all roots).')
    if chunk_by_depth is not None:
        roots_text = []
        for depth, g in enumerate(FR.depth_chunk_roots(chunk_by_depth, r, len(plan.counts))):
            if g > 0:
                roots_text.append(f'depth {depth}: {r // g} groups of {g}')
        if len(roots_text) == 0:
            roots_text.append('no chunked depth at this R')
        notes.append(f'chunk_roots_by_depth={chunk_by_depth!r}: ' + '; '.join(roots_text)
                     + ' (rows are for all roots).')
    if r > 1:
        notes.append(f'batch_size={r}: one round of {r} independent roots (rows and FLOPs are for all roots); '
                     'per planning request = time / R.')

    print(f"  sum of stage medians {sum_of_medians:.4f} ms | staged_chain {chain['median_ms']:.4f} | "
          f"staged_one_graph {one_rec['median_ms']:.4f} | full_round_fused {fused_rec['median_ms']:.4f} ms")
    print(f"  check: {check}")
    result = dict(
        kind=config_kind(name),
        layout=layout,
        use_cuda_attn=use_cuda_attn,
        use_shared_window=use_shared_window,
        runner_options=dict(options),
        hoist_conditioning=hoist,
        mlp_impl=mlp_impl,
        merge_shared_window=merge,
        slot_share_window=slot_share,
        gemm_impl=gemm_impl,
        attn_impl=attn_impl,
        lt_nocopy=lt_nocopy,
        lt_gelu_epilogue=lt_gelu_epilogue,
        lt_search=lt_search,
        lt_report=getattr(runner, 'lt_report', None),
        l2_persist=l2_persist,
        l2_persist0=l2_persist0,
        l2_persist0_window=l2_persist0_window,
        l2_persist0_max_r=l2_persist0_max_r,
        l2_persist0_order=l2_persist0_order,
        l2_report=getattr(runner, 'l2_report', None),
        prefix_impl=prefix_impl,
        persist_variant=prefix_variant,
        graph_encoder=B.uses_graph_encoder(name),
        compile_mode=COMPILE_MODE,
        round_inputs='round 0 of the request: real scene z/target, mean=0, std=1, first noise draw of --seed',
        plan_counts=list(plan.counts),
        stage_order=stage_order,
        stages=stages,
        sum_of_stage_medians_ms=sum_of_medians,
        total_dense_linear_gflop=sum(flops.values()) / 1e9,
        staged_chain=chain,
        staged_one_graph=one_rec,
        full_round_fused=fused_rec,
        check=check,
        notes=notes,
        build_and_capture_s=build_s,
    )
    if r > 1:
        result['batch_size'] = r
        result['round_inputs'] = (f'round 0 of the batched request ({r} roots): batched-encode z/target of scenes '
                                  '(scene + i) % 24, mean=0, std=1, the first noise draw of seed + i per root')
        result['sum_of_stage_medians_ms_per_planning_request'] = sum_of_medians / r
    if stage_energy is not None:
        result['stage_energy'] = stage_energy
    return result


def replays_only_result(name, options, r, plan, graph_runs, graph_labels, order, skipped, build_s):
    """Config record of --stage-graph-replays-only: the profiled order (ncu result i = profiled_order[i])."""
    capture = {}
    for label in graph_labels:
        capture[label] = graph_runs[label].describe()
    return dict(
        kind=config_kind(name),
        runner_options=dict(options),
        batch_size=r,
        plan_counts=list(plan.counts),
        graph_order=list(graph_labels),
        profiled_order=order,
        skipped=skipped,
        capture=capture,
        build_and_capture_s=build_s,
        note=('--stage-graph-replays-only: one replay of every graph in profiled_order between cudaProfilerStart / '
              'Stop (ncu result i = profiled_order[i]); a stage without a graph is left out (skipped); no timing.'),
    )


def run_stages(args, model, out_dir):
    import torch._logging
    r = getattr(args, 'batch_size', 1)
    if r == 1:
        record = base_record(args, 'stages')
    else:
        record = batch_record(args, 'stages')
    limit_name = raise_recompile_limit(STAGES_RECOMPILE_LIMIT)
    record['dynamo_limit'] = {limit_name: STAGES_RECOMPILE_LIMIT}
    record['warm_replays'] = 3
    record['capture_protocol'] = ('inputs cloned into ordinary tensors; 3 side-stream + 1 current-stream warm-up '
                                  'calls; capture with dynamo error_on_recompile=True; on failure the stage is '
                                  "timed without a graph (timing_method 'events_no_graph', capture_error set)")
    # Log every dynamo recompile with its guard-failure reason.
    torch._logging.set_logs(recompiles=True)
    path = out_dir / batch_file_name('profile_stages.json', r)
    if getattr(args, 'stage_graph_replays_only', False):
        # Write only the profiled replay order; an existing profile_stages JSON in out_dir is left alone.
        record['stage_graph_replays_only'] = True
        path = out_dir / graph_order_file_name(args.configs[0], r)
    elif getattr(args, 'stage_energy_seconds', 0.0) > 0:
        record['stage_energy_seconds'] = args.stage_energy_seconds
    for name in args.configs:
        print(f'Stages for {name}...')
        try:
            record['configs'][name] = profile_round_stages(args, model, name)
        except Exception as error:  # keep the other configs; the JSON is always written
            message = f'{type(error).__name__}: {error}'
            print(f'  {name} FAILED: {message}')
            record['configs'][name] = dict(error=message, traceback=traceback.format_exc())
        write_json(path, record)
    write_json(path, record)


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', default='cuda')
    config_choices = list(B.CONFIGS) + list(B.BATCH_ONLY_CONFIGS)
    p.add_argument('--configs', nargs='+', type=B.resolve_config, choices=config_choices, default=['optimized_tree_cuda', 'baseline_compiled'],
                   help=f'{B.BATCHED_BASELINE} only with --batch-size > 1 and --mode components.')
    p.add_argument('--scene', type=int, default=12)
    p.add_argument('--seed', type=int, default=47)
    p.add_argument('--repeats', type=int, default=30)
    p.add_argument('--warmups', type=int, default=3)
    p.add_argument('--bootstrap-resamples', type=int, default=2000)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--mode', choices=MODES, default='components')
    p.add_argument('--nsys-requests', type=int, default=3, help='Requests captured in nsys mode.')
    p.add_argument('--ncu-round', type=int, default=1,
                   help='CEM round of the replay that ncu profiles (recorded; selection is by ncu flags).')
    p.add_argument('--kernels-per-round', type=int, default=None,
                   help='Kernels in one CEM round (recorded in ncu mode only).')
    p.add_argument('--batch-size', type=int, default=1,
                   help='R planning requests served as one batched request (default 1: the single-request '
                        "profile). R > 1 writes '_r<R>' file names.")
    p.add_argument('--stage-energy-seconds', type=float, default=0.0,
                   help='stages mode (T25): after the stage timing, replay every stage graph and the fused round '
                        'graph back-to-back for this many seconds each with nvidia-smi sampling (power, SM clock, '
                        "temperature) -> 'stage_energy' of each config in the stages JSON. 0 (default) = off.")
    p.add_argument('--stage-energy-cooldown', type=float, default=3.0,
                   help='Idle seconds before every graph of --stage-energy-seconds; the idle power is sampled once '
                        'for this long before the first graph.')
    p.add_argument('--stage-energy-warmup', type=float, default=1.0,
                   help='Uncounted replay seconds before each measured window of --stage-energy-seconds.')
    p.add_argument('--stage-graph-replays-only', action='store_true',
                   help='stages mode, one config (T25): after the runner build '
                        'and the graph captures, replay each stage graph and the fused round graph exactly once '
                        'between cudaProfilerStart / Stop, write their order to gsncu_order_<config>_r<R>.json and '
                        'stop (no timing, no profile_stages JSON).')
    return p


def check_stage_flags(parser, args):
    """--stage-energy-* and --stage-graph-replays-only are only valid with --mode stages."""
    durations = (args.stage_energy_seconds, args.stage_energy_cooldown, args.stage_energy_warmup)
    if min(durations) < 0:
        parser.error('--stage-energy-seconds, --stage-energy-cooldown and --stage-energy-warmup must be >= 0')
    if args.stage_energy_seconds > 0 and args.mode != 'stages':
        parser.error('--stage-energy-seconds needs --mode stages')
    if not args.stage_graph_replays_only:
        return
    if args.mode != 'stages':
        parser.error('--stage-graph-replays-only needs --mode stages')
    if len(args.configs) != 1:
        parser.error('--stage-graph-replays-only profiles exactly one config')
    if args.stage_energy_seconds > 0:
        parser.error('--stage-graph-replays-only does no timing; drop --stage-energy-seconds')


def check_batch_args(parser, args):
    """--batch-size checks: R > 1 needs cuda_whole_graph configs, or the batched baseline in components
    mode; the batched baseline needs R > 1."""
    if args.batch_size < 1:
        parser.error('--batch-size must be >= 1')
    for name in args.configs:
        if name in B.BATCH_ONLY_CONFIGS:
            if args.batch_size == 1:
                parser.error(f'{name} needs --batch-size > 1 (use baseline_compiled for a single request)')
            if args.mode != 'components':
                parser.error(f'{name} supports --mode components only')
            if not is_cuda(args.device):
                parser.error(f'{name} requires --device cuda')
            continue
        if args.batch_size == 1:
            continue
        if config_kind(name) != 'cuda_whole_graph':
            parser.error(f'--batch-size {args.batch_size} needs cuda_whole_graph configs '
                         f'(or {B.BATCHED_BASELINE} in components mode), got {name}')


def check_concurrent_configs(parser, args):
    """Reject concurrent-parts (_dual) configs: the instrumented requests only copy WholeSearchCUDAGraph.request."""
    for name in args.configs:
        if B.concurrent_parts(name) > 0:
            parser.error(f'{name} is a T06 concurrent-parts config (cuda_planner.ConcurrentRunner); '
                         f'profile_request.py does not support it (use throughput.py, or profile its base config '
                         f'{B.single_request_twin(name)})')


def check_args(parser, args):
    check_concurrent_configs(parser, args)
    check_stage_flags(parser, args)
    cuda = is_cuda(args.device)
    if args.mode != 'components' and not cuda:
        parser.error(f'--mode {args.mode} requires --device cuda')
    if cuda and not torch.cuda.is_available():
        parser.error('--device cuda requested but CUDA is not available')
    if args.repeats < 1 or args.warmups < 0 or args.nsys_requests < 1:
        parser.error('--repeats and --nsys-requests must be >= 1 and --warmups >= 0')
    check_batch_args(parser, args)
    for name in args.configs:
        if name in B.BATCH_ONLY_CONFIGS:
            continue  # checked by check_batch_args
        kind = config_kind(name)
        if not cuda and kind != 'portable':
            parser.error(f'{name} requires --device cuda (only portable configs run on {args.device})')
        if args.mode == 'stages' and kind != 'cuda_whole_graph':
            parser.error(f'--mode stages needs cuda_whole_graph configs, got {name}')
        if args.mode == 'ncu' and kind not in ('cuda_whole_graph', 'cuda_compiled_baseline'):
            parser.error(f'--mode ncu needs a CUDA-graph config, got {name}')
    if args.mode == 'ncu' and len(args.configs) != 1:
        parser.error('--mode ncu profiles exactly one config')


def main():
    parser = build_parser()
    args = parser.parse_args()
    check_args(parser, args)

    torch.set_num_threads(4 if is_cuda(args.device) else 2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model = M.load_model(args.device)
    batched = args.batch_size > 1
    if args.mode == 'components':
        if batched:
            run_components_batched(args, model, out_dir)
        else:
            run_components(args, model, out_dir)
    elif args.mode == 'nsys':
        if batched:
            run_nsys_batched(args, model, out_dir)
        else:
            run_nsys(args, model, out_dir)
    elif args.mode == 'ncu':
        if batched:
            run_ncu_batched(args, model, out_dir)
        else:
            run_ncu(args, model, out_dir)
    else:
        run_stages(args, model, out_dir)  # handles both R = 1 and R > 1


if __name__ == '__main__':
    main()
