"""Paired interleaved latency benchmark for PRECISION_TRACK and search-changing configs (MPS / CUDA / CPU).

Runs warm-ups, then shuffled interleaved repeats on a fixed scene, and reports the median, p95, IQR,
bootstrap 95% CIs and paired speedups (see stats.py).

Example: python lewm/bench_precision_mps.py --device mps --out bench_mps.json
"""
import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B
import model as M
import precision_track as PT
import stats as S


def sync(device):
    dev = torch.device(device)
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    elif dev.type == 'mps':
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='mps')
    ap.add_argument('--scene', type=int, default=12)
    ap.add_argument('--seed', type=int, default=47)
    ap.add_argument('--warmups', type=int, default=3)
    ap.add_argument('--repeats', type=int, default=15)
    ap.add_argument('--configs', nargs='+', default=[
        'baseline', 'baseline_fp16', 'optimized_tree',
        'optimized_tree_fp16', 'optimized_tree_bf16',
        'fast_search_fp16', 'ultra_fast_fp16',
    ])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    with PT.benchmark_reference_precision(args.device) as reference_precision:
        run_bench(args, reference_precision)


def run_bench(args, reference_precision):
    model = M.load_model(args.device)
    pair = M.image_pair(args.scene)
    rng = random.Random(20261208)

    # Warm-up every config
    cold_ms = {}
    for cfg in args.configs:
        sync(args.device)
        t0 = time.perf_counter()
        B.run(model, pair, args.seed, cfg)
        sync(args.device)
        cold_ms[cfg] = round((time.perf_counter() - t0) * 1e3, 2)
        for _ in range(args.warmups - 1):
            B.run(model, pair, args.seed, cfg)
            sync(args.device)

    samples = {cfg: [] for cfg in args.configs}
    rounds_seen = {cfg: [] for cfg in args.configs}
    for rep in range(args.repeats):
        order = list(args.configs)
        rng.shuffle(order)
        for cfg in order:
            sync(args.device)
            t0 = time.perf_counter()
            out = B.run(model, pair, args.seed, cfg)
            sync(args.device)
            samples[cfg].append((time.perf_counter() - t0) * 1e3)
            rounds_seen[cfg].append(int(out.get('rounds_run', M.ROUNDS)))

    ref_cfg = args.configs[0]
    summary = {}
    for cfg in args.configs:
        st = S.summarize_timings(samples[cfg])
        sp = S.bootstrap_speedup_ci(samples[ref_cfg], samples[cfg]) if cfg != ref_cfg else dict(ratio=1.0, ci=[1.0, 1.0])
        summary[cfg] = {
            'cold_start_ms': cold_ms[cfg],
            'median_ms': round(st['median_ms'], 2),
            'ci_95': [round(st['median_ci_ms'][0], 2), round(st['median_ci_ms'][1], 2)],
            'p95_ms': round(st['p95_ms'], 2),
            'iqr_ms': round(st['iqr_ms'], 2),
            'speedup_vs_ref': round(sp['ratio'], 3),
            'speedup_ci_95': [round(sp['ci'][0], 3), round(sp['ci'][1], 3)],
            'rounds_mean': round(sum(rounds_seen[cfg]) / len(rounds_seen[cfg]), 2),
        }
        print(f"{cfg:24s}  median={summary[cfg]['median_ms']:7.2f} ms  "
              f"CI={summary[cfg]['ci_95']}  speedup={summary[cfg]['speedup_vs_ref']:.2f}x", flush=True)

    payload = {
        'device': args.device,
        'platform': platform.platform(),
        'torch': torch.__version__,
        'scene': args.scene,
        'seed': args.seed,
        'warmups': args.warmups,
        'repeats': args.repeats,
        'reference_config': ref_cfg,
        'reference_precision': reference_precision,
        'results': summary,
        'raw_ms': samples,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + '\n')


if __name__ == '__main__':
    main()
