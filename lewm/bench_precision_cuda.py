"""Latency benchmark and eval96 quality gate for the reduced-precision planners on CUDA.

--mode bench runs a paired, interleaved latency benchmark. --mode eval96 runs the 288-episode PushT
quality gate against the FP32 baseline. With --device auto it picks the newest GPU (SM >= 8.0) if several exist.

Example: python lewm/bench_precision_cuda.py --mode bench --configs optimized_tree_bf16 --out bench.json
"""
import os
for _flag in ('PYTORCH_MPS_FAST_MATH', 'TORCHINDUCTOR_USE_FAST_MATH', 'PYTORCH_ENABLE_MPS_FALLBACK'):
    os.environ.setdefault(_flag, '0')

import argparse
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEWM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LEWM_DIR))

if '--mode' in sys.argv and 'eval96' in sys.argv:
    from simulator.adapter import create_simulator  # noqa: E402  # must import before torch to pin pymunk

import torch  # noqa: E402
import benchmark as B  # noqa: E402
import model as M  # noqa: E402
import precision_track as PT  # noqa: E402
import stats as S  # noqa: E402


DEFAULT_BENCH_CONFIGS = [
    'baseline',
    'baseline_tf32',
    'baseline_bf16',
    'baseline_fp16',
    'optimized_tree',
    'optimized_tree_fp32_graph',
    'optimized_tree_tf32',
    'optimized_tree_bf16',
    'optimized_tree_fp16',
    'optimized_tree_bf16_safe',
    'optimized_tree_fp16_safe',
    'fast_search_bf16_safe',
    'ultra_fast_fp16',
]

DEFAULT_EVAL96_CONFIGS = [
    'optimized_tree_tf32',
    'optimized_tree_bf16_safe',
    'optimized_tree_fp16_safe',
    'fast_search_bf16_safe',
]


def pick_cuda_device(requested):
    if requested != 'auto':
        return requested
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available')
    n = torch.cuda.device_count()
    best_idx = 0
    best_score = (-1, -1, -1)
    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        name = props.name
        is_3060 = 1 if '3060' in name else 0
        cap = (props.major, props.minor)
        score = (is_3060, cap[0] * 10 + cap[1], int(props.total_memory // (1024 ** 2)))
        if score > best_score:
            best_score = score
            best_idx = i
    return f'cuda:{best_idx}'


def gpu_metadata(device_str):
    dev = torch.device(device_str)
    props = torch.cuda.get_device_properties(dev)
    all_gpus = [
        {
            'index': i,
            'name': torch.cuda.get_device_properties(i).name,
            'capability': f'{torch.cuda.get_device_properties(i).major}.{torch.cuda.get_device_properties(i).minor}',
            'vram_gb': round(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3), 2),
        }
        for i in range(torch.cuda.device_count())
    ]
    return {
        'device': device_str,
        'gpu_name': props.name,
        'compute_capability': f'{props.major}.{props.minor}',
        'vram_gb': round(props.total_memory / (1024 ** 3), 2),
        'sm_count': props.multi_processor_count,
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'platform': platform.platform(),
        'all_gpus': all_gpus,
    }


def run_bench(args, device_str):
    with PT.benchmark_reference_precision(device_str) as reference_precision:
        _run_bench(args, device_str, reference_precision)


def _run_bench(args, device_str, reference_precision):
    torch.cuda.set_device(device_str)
    meta = gpu_metadata(device_str)
    print(f"[bench] Selected {device_str}: {meta['gpu_name']} (SM {meta['compute_capability']}, "
          f"{meta['vram_gb']} GB VRAM, PyTorch {meta['torch']}, CUDA {meta['cuda']})", flush=True)

    model = M.load_model(device_str)
    pair = M.image_pair(args.scene)
    rng = random.Random(20261208)

    cold_ms = {}
    first_outputs = {}
    used_compile = {}
    for cfg in args.configs:
        torch.cuda.synchronize(device_str)
        t0 = time.perf_counter()
        out = B.run(model, pair, args.seed, cfg)
        torch.cuda.synchronize(device_str)
        cold_ms[cfg] = round((time.perf_counter() - t0) * 1e3, 2)
        first_outputs[cfg] = out
        runner = B._RUNNER_CACHE.get((id(model), B.resolve_config(cfg), 1))
        used_compile[cfg] = bool(getattr(runner, 'used_compile', False)) if runner is not None else None
        for _ in range(args.warmups - 1):
            B.run(model, pair, args.seed, cfg)
            torch.cuda.synchronize(device_str)
        print(f"  warmed {cfg:28s} cold={cold_ms[cfg]:8.2f} ms  compile={used_compile[cfg]}", flush=True)

    samples = {cfg: [] for cfg in args.configs}
    rounds_seen = {cfg: [] for cfg in args.configs}
    for _ in range(args.repeats):
        order = list(args.configs)
        rng.shuffle(order)
        for cfg in order:
            torch.cuda.synchronize(device_str)
            t0 = time.perf_counter()
            out = B.run(model, pair, args.seed, cfg)
            torch.cuda.synchronize(device_str)
            samples[cfg].append((time.perf_counter() - t0) * 1e3)
            rounds_seen[cfg].append(int(out.get('rounds_run', M.ROUNDS)))

    ref_base = 'baseline' if 'baseline' in samples else args.configs[0]
    ref_fp32_graph = 'optimized_tree_fp32_graph' if 'optimized_tree_fp32_graph' in samples else None
    ref_tree_out = first_outputs.get('optimized_tree')

    summary = {}
    print(f"\n{'Config':28s} {'Median ms':>10s} {'95% CI':>18s} {'vs base':>9s} {'vs fp32_g':>10s} {'diff_fp32':>10s}")
    print('-' * 92)
    for cfg in args.configs:
        st = S.summarize_timings(samples[cfg])
        sp_base = (S.bootstrap_speedup_ci(samples[ref_base], samples[cfg])
                   if cfg != ref_base else dict(ratio=1.0, ci=[1.0, 1.0]))
        sp_fp32g = (S.bootstrap_speedup_ci(samples[ref_fp32_graph], samples[cfg])
                    if (ref_fp32_graph and cfg != ref_fp32_graph) else dict(ratio=1.0, ci=[1.0, 1.0]))
        diff_fp32 = None
        if ref_tree_out is not None and cfg in first_outputs:
            diff_fp32 = round(float((first_outputs[cfg]['actions'] - ref_tree_out['actions']).abs().max()), 6)
        summary[cfg] = {
            'cold_start_ms': cold_ms[cfg],
            'used_compile': used_compile[cfg],
            'median_ms': round(st['median_ms'], 2),
            'ci_95': [round(st['median_ci_ms'][0], 2), round(st['median_ci_ms'][1], 2)],
            'p95_ms': round(st['p95_ms'], 2),
            'iqr_ms': round(st['iqr_ms'], 2),
            'speedup_vs_baseline': round(sp_base['ratio'], 3),
            'speedup_vs_baseline_ci_95': [round(sp_base['ci'][0], 3), round(sp_base['ci'][1], 3)],
            'speedup_vs_fp32_graph': round(sp_fp32g['ratio'], 3) if ref_fp32_graph else None,
            'speedup_vs_fp32_graph_ci_95': ([round(sp_fp32g['ci'][0], 3), round(sp_fp32g['ci'][1], 3)]
                                            if ref_fp32_graph else None),
            'rounds_mean': round(sum(rounds_seen[cfg]) / len(rounds_seen[cfg]), 2),
            'plan_max_abs_diff_vs_fp32_tree': diff_fp32,
            'max_abs_diff_vs_reference': {
                field: float((first_outputs[cfg][field] - first_outputs[ref_base][field]).abs().max())
                for field in ('actions', 'std', 'cost')
            },
        }
        ci_s = f"[{summary[cfg]['ci_95'][0]:.1f}, {summary[cfg]['ci_95'][1]:.1f}]"
        spg_s = f"{summary[cfg]['speedup_vs_fp32_graph']:.2f}x" if ref_fp32_graph else 'n/a'
        df_s = f"{diff_fp32:.4f}" if diff_fp32 is not None else 'n/a'
        print(f"{cfg:28s} {summary[cfg]['median_ms']:10.2f} {ci_s:>18s} "
              f"{summary[cfg]['speedup_vs_baseline']:8.2f}x {spg_s:>10s} {df_s:>10s}", flush=True)

    payload = {
        'mode': 'bench',
        'hardware': meta,
        'scene': args.scene,
        'seed': args.seed,
        'warmups': args.warmups,
        'repeats': args.repeats,
        'reference_config': ref_base,
        'reference_precision': reference_precision,
        'fp32_graph_reference': ref_fp32_graph,
        'results': summary,
        'raw_ms': samples,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + '\n')
    print(f"\n[bench] Saved -> {out_path}", flush=True)


def run_eval96(args, device_str):
    with PT.benchmark_reference_precision(device_str) as reference_precision:
        _run_eval96(args, device_str, reference_precision)


def _run_eval96(args, device_str, reference_precision):
    import numpy as np
    import evaluate as E

    torch.cuda.set_device(device_str)
    meta = gpu_metadata(device_str)
    print(f"[eval96] Selected {device_str}: {meta['gpu_name']} (SM {meta['compute_capability']})", flush=True)

    frozen_path = ROOT / 'results' / 'aws_tuning/2026-12-02_quality_288_episodes' / 'eval96_final.json'
    frozen = json.loads(frozen_path.read_text())
    ref_records = [r for r in frozen['records'] if r['policy'] == 'baseline']
    assert len(ref_records) == 288, f'Expected 288 frozen baseline records, got {len(ref_records)}'
    ref_wins = sum(1 for r in ref_records if r['success'])
    print(f"[eval96] Loaded frozen L4 baseline reference: {ref_wins}/288 ({ref_wins/288:.4f})", flush=True)

    cohort_file, rows, seeds = E.SETS['eval96']
    data = np.load(M.ASSETS / cohort_file)
    scale, offset = E.load_normalization()
    model = M.load_model(device_str)
    sim = create_simulator()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        'baseline_frozen_l4': {
            'successes': f'{ref_wins}/288',
            'rate': round(ref_wins / 288.0, 4),
            'diff_vs_ref': 0.0,
            'ci_95': [0.0, 0.0],
            'gate_passed': True,
            'gained': 0,
            'lost': 0,
            'mcnemar_p': 1.0,
            'median_position_error': statistics.median(r['position_error'] for r in ref_records),
            'median_angle_error': statistics.median(r['angle_error'] for r in ref_records),
        }
    }
    all_records = {}

    for cfg in args.configs:
        t0 = time.perf_counter()
        # Warm up the runner once before the timed episodes.
        B.run(model, M.image_pair(12), 47, cfg)
        torch.cuda.synchronize(device_str)
        recs = []
        wins = 0
        for idx, row in enumerate(rows):
            for seed in seeds:
                state = E.start_episode(sim, data, row)
                for replan in range(2):
                    pair = E.planner_pair(state)
                    out = B.run(model, pair, seed + replan, cfg)
                    E.execute_plan(state, out['actions'][0], scale, offset)
                rec = E.episode_record(state, int(row), int(seed), cfg)
                recs.append(rec)
                if rec['success']:
                    wins += 1
            if (idx + 1) % 24 == 0:
                print(f"  [{cfg}] {idx + 1}/96 rows ({len(recs)}/288 eps)  wins={wins}/{len(recs)} "
                      f"({100.0 * wins / len(recs):.1f}%)  elapsed={time.perf_counter() - t0:.1f}s", flush=True)

        wall_s = round(time.perf_counter() - t0, 2)
        gate = S.quality_gate(ref_records + recs, 'baseline', cfg, margin=0.075)
        summary[cfg] = {
            'successes': f'{wins}/288',
            'rate': round(wins / 288.0, 4),
            'diff_vs_ref': round(gate['difference'], 4),
            'ci_95': [round(gate['ci_95'][0], 4), round(gate['ci_95'][1], 4)],
            'gate_passed': bool(gate['passed']),
            'gained': int(gate['gained']),
            'lost': int(gate['lost']),
            'mcnemar_p': round(float(gate['mcnemar_p']), 4),
            'median_position_error': statistics.median(r['position_error'] for r in recs),
            'median_angle_error': statistics.median(r['angle_error'] for r in recs),
            'wall_s': wall_s,
        }
        all_records[cfg] = recs
        status = 'PASS' if gate['passed'] else 'FAIL'
        print(f"[eval96] {cfg:28s} {wins}/288 ({100.0*wins/288:.2f}%)  "
              f"diff={gate['difference']*100:+.2f} pp  CI=[{gate['ci_95'][0]*100:+.2f}, {gate['ci_95'][1]*100:+.2f}] pp  "
              f"McNemar p={gate['mcnemar_p']:.4f}  {status}  ({wall_s:.1f}s)", flush=True)

        # Save results after each config so a crash keeps finished configs.
        payload = {
            'mode': 'eval96',
            'set': 'eval96',
            'episodes': 96,
            'seeds': list(seeds),
            'hardware': meta,
            'local_reference_precision': reference_precision,
            'reference_policy': 'baseline (frozen L4 artifact results/aws_tuning/2026-12-02_quality_288_episodes/eval96_final.json)',
            'margin': 0.075,
            'summary': summary,
            'records': all_records,
        }
        out_path.write_text(json.dumps(payload, indent=2) + '\n')

    sim.close()
    print(f"\n[eval96] Saved -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('bench', 'eval96'), default='bench')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--scene', type=int, default=12)
    ap.add_argument('--seed', type=int, default=47)
    ap.add_argument('--warmups', type=int, default=5)
    ap.add_argument('--repeats', type=int, default=50)
    ap.add_argument('--configs', nargs='+', default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    device_str = pick_cuda_device(args.device)
    if args.mode == 'bench':
        if not args.configs:
            args.configs = list(DEFAULT_BENCH_CONFIGS)
        run_bench(args, device_str)
    else:
        if not args.configs:
            args.configs = list(DEFAULT_EVAL96_CONFIGS)
        run_eval96(args, device_str)


if __name__ == '__main__':
    main()
