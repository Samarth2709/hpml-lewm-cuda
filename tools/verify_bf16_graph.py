"""Paired graph tests. Run with the project's pinned simulator dependencies ahead of torch."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lewm'))

import evaluate as E  # Load the pinned PushT simulator before torch.
import benchmark as B
import model as M
import numpy as np
import precision_track as PT
import stats
import torch

PARENT = B.HOIST_SERVING_POLICY
SEARCH = PARENT + '_xpu_search_only'
FIELDS = ('actions', 'std', 'cost')
SCENES = ((12, 47), (6, 42), (20, 44))


def digest(plan):
    if plan['rounds_run'] != M.ROUNDS:
        raise ValueError('Changed planning budget')
    h = hashlib.sha256()
    for key in FIELDS:
        data = plan[key]
        if not torch.isfinite(data).all():
            raise ValueError(f'Nonfinite {key}')
        h.update(data.contiguous().numpy().tobytes())
    return h.hexdigest()


def save(path, report):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def measured(backend, operation):
    backend.synchronize()
    start = time.perf_counter_ns()
    result = operation()
    backend.synchronize()
    return result, (time.perf_counter_ns() - start) / 1e6


def compare_plans(outputs):
    fingerprints = {name: digest(plan) for name, plan in outputs.items()}
    if len(set(fingerprints.values())) != 1:
        raise ValueError(f'Plan changed: {fingerprints}')
    return next(iter(fingerprints.values()))


def quality(model, other, report, path, *, parent=PARENT):
    cohort, rows, seeds = E.SETS['eval96']
    scale, offset = E.load_normalization()
    rng = random.Random(20261213)
    cases = [(row, seed) for row in rows for seed in seeds]
    rng.shuffle(cases)
    records = report['records'] = []
    with np.load(M.asset(cohort)) as data:
        for number, (row, seed) in enumerate(cases, 1):
            order = [parent, other]
            rng.shuffle(order)
            pair = []
            for name in order:
                sim = E.create_simulator()
                try:
                    state = E.start_episode(sim, data, row)
                    plans = []
                    for replan in range(2):
                        plan = B.run(model, E.planner_pair(state), seed + replan, name)
                        plans.append(digest(plan))
                        E.execute_plan(state, plan['actions'][0], scale, offset)
                    record = E.episode_record(state, row, seed, name)
                    record['plan_sha256'] = plans
                    pair.append(record)
                finally:
                    sim.close()
            records.extend(pair)
            if any(pair[0][key] != pair[1][key] for key in pair[0] if key != 'policy'):
                save(path, report)
                raise ValueError(f'Plan or episode mismatch on row {row}, seed {seed}')
            if number % 4 == 0 or number == 1:
                save(path, report)
                print(f'{number}/{len(cases)} exact episode pairs', flush=True)
    report['quality'] = stats.quality_gate(records, parent, other)
    if report['quality']['paired_cases'] != 288 or report['quality']['clusters'] != 96:
        raise ValueError('Incomplete cohort')



def eager_encode(model, pair):
    device = next(model.parameters()).device
    if device.type == 'cuda':
        return B.get_precision_runner(model, PARENT)._encode(*pair)
    cast = PT.get_cast_model(model, 'bf16', keep_head_fp32=True)
    pixels, goal = pair
    with PT.precision_context(device, 'bf16'):
        z = cast.encode({'pixels': pixels.to(device)})['emb'].float()
        target = cast.encode({'pixels': goal.to(device)})['emb'][:, -1].float()
    return z, target


def paired_timings(operations, backend, count, rng, check, reference=PARENT):
    samples = {name: [] for name in operations}
    orders = []
    for _ in range(count):
        order = list(operations)
        rng.shuffle(order)
        outputs = {}
        for name in order:
            outputs[name], elapsed = measured(backend, operations[name])
            samples[name].append(elapsed)
        check(outputs)
        orders.append(order)
    summary = {name: stats.summarize_timings(times) for name, times in samples.items()}
    speedups = {name: stats.bootstrap_speedup_ci(samples[reference], times)
                for name, times in samples.items() if name != reference}
    return dict(raw_ms=samples, orders=orders, summary=summary, speedups=speedups)


def check_embeddings(outputs):
    for left, right in zip(outputs[PARENT], outputs[B.BF16_ENCODER_GRAPH]):
        if not torch.equal(left, right) or not torch.isfinite(right).all():
            raise ValueError('Captured encoder disagrees with eager output')


def timing(model, other, report, path, backend, trial):
    names = list(dict.fromkeys((PARENT, B.BF16_ENCODER_GRAPH, other)))
    rng = random.Random(20261213 + trial)
    report.update(trial=trial, repeats=25, warmups=3, scenes={})
    for scene, seed in SCENES:
        pair = M.image_pair(scene)
        operations = {name: lambda n=name: B.run(model, pair, seed, n) for name in names}
        for _ in range(report['warmups']):
            compare_plans({name: op() for name, op in operations.items()})
        encoder = B.get_precision_runner(model, other).encoder
        stages = {PARENT: lambda: eager_encode(model, pair),
                  B.BF16_ENCODER_GRAPH: lambda: encoder(*pair)}
        enc = paired_timings(stages, backend, 50, rng, check_embeddings)
        full = paired_timings(operations, backend, report['repeats'], rng, compare_plans)
        report['scenes'][scene] = dict(seed=seed, encoder=enc, request=full)
        save(path, report)
        print('scene', scene, 'encoder', enc['speedups'], 'planner', full['speedups'], flush=True)


def search_control(model, report, path, backend, trial):
    """Isolate encoder replay once both arms have the identical replayed XPU search."""
    rng = random.Random(20261214 + trial)
    combined = B.BF16_XPU_GRAPH
    report.update(trial=trial, repeats=25, warmups=3, scenes={}, reference=SEARCH)
    for scene, seed in SCENES:
        pair = M.image_pair(scene)
        def search_only():
            device = str(next(model.parameters()).device)
            B.apply_l2_policy(combined, device, 1)
            search = B.get_precision_runner(model, combined).search
            return search.request_latents(*eager_encode(model, pair), seed)
        operations = {SEARCH: search_only, combined: lambda: B.run(model, pair, seed, combined)}
        expected = digest(B.run(model, pair, seed, PARENT))
        def check(outputs):
            if compare_plans(outputs) != expected:
                raise ValueError('Search control disagrees with original planner')
        for _ in range(report['warmups']):
            check({name: op() for name, op in operations.items()})
        block = paired_timings(operations, backend, 25, rng, check, reference=SEARCH)
        report['scenes'][scene] = dict(seed=seed, request=block, plan_sha256=expected)
        save(path, report)
        print('scene', scene, 'encoder gain with graph search', block['speedups'], flush=True)


def first_call(model, name, report, backend):
    pair = M.image_pair(12)
    report['policy'] = name
    output, elapsed = measured(backend, lambda: B.run(model, pair, 47, name))
    report.update(first_call_ms=elapsed, plan_sha256=digest(output))
    print(name, 'first call', elapsed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'xpu'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('quality', 'timing', 'cold-parent', 'cold-candidate', 'search-control'), default='quality')
    parser.add_argument('--trial', type=int, default=0, help='Seed offset for randomized measurement order')
    args = parser.parse_args()
    if args.mode == 'search-control' and args.device != 'xpu':
        parser.error('The CUDA parent already graphs the search.')
    if args.output.exists():
        parser.error('Choose a new output file')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    backend = torch.get_device_module(args.device)
    if not backend.is_available():
        parser.error(f'No {args.device} device')
    other = B.BF16_ENCODER_GRAPH if args.device == 'cuda' else B.BF16_XPU_GRAPH
    sources = ['lewm/benchmark.py', 'lewm/precision_track.py', 'lewm/bf16_replay.py',
               'lewm/evaluate.py', 'lewm/fast_rollout.py']
    report = dict(mode=args.mode, device=backend.get_device_name(), torch=torch.__version__, backend=args.device,
                  parent=PARENT, candidate=other, complete=False, source_sha256={
                      key: hashlib.sha256((ROOT / key).read_bytes()).hexdigest() for key in sources})
    with PT.benchmark_reference_precision(args.device), torch.inference_mode():
        model = M.load_model(args.device)
        if args.mode == 'quality':
            quality(model, other, report, args.output)
        elif args.mode == 'timing':
            timing(model, other, report, args.output, backend, args.trial)
        elif args.mode == 'search-control':
            search_control(model, report, args.output, backend, args.trial)
        else:
            first_call(model, PARENT if args.mode == 'cold-parent' else other, report, backend)
        if args.device == 'cuda' and not B.get_precision_runner(model, PARENT).used_compile:
            raise RuntimeError('CUDA search fell back to eager execution')
    report['complete'] = True
    save(args.output, report)
    if 'quality' in report:
        print(report['quality'], flush=True)


if __name__ == '__main__':
    main()
