#!/usr/bin/env python3
"""Print how many GPU kernels one CEM round launches in a whole-search graph replay (from nsys CSVs).

Usage: python tools/profiling/kernels_per_round.py RESULTS_DIR CONFIG [--rounds 30] [--batch-size R]

Counts kernel rows (not memcpy/memset) that start inside the first `search_replay` NVTX range and divides
by the number of rounds. Reads the nsys_<CONFIG>[_r<R>]_*.csv files written by nsys_step.sh.
Prints the integer on stdout. Exits 1 if it cannot be determined, so ncu_step.sh can skip its run.
"""
import argparse
from pathlib import Path
import sys

import analyze_profile as A


def kernels_per_round(results_dir, config, rounds, batch_size=1):
    prefix = f'nsys_{config}{A.batch_tail(batch_size)}'
    trace_path = results_dir / f'{prefix}_cuda_gpu_trace.csv'
    nvtx_path = results_dir / f'{prefix}_nvtx_pushpop_trace.csv'
    for path in (trace_path, nvtx_path):
        if not path.exists():
            raise ValueError(f'missing {path}')
    rows = A.load_gpu_trace(trace_path)
    replays = A.ranges_named(A.load_nvtx_ranges(nvtx_path), 'search_replay')
    if not rows or not replays:
        raise ValueError('no GPU trace rows or no search_replay NVTX range')
    first = min(replays, key=lambda r: r['start'])
    kernels = [k for k in A.rows_in_range(rows, first) if not k['is_copy']]
    total = len(kernels)
    per_round = total // rounds
    if per_round <= 0:
        raise ValueError(f'only {total} kernels inside the first search_replay range')
    return per_round, total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results_dir', type=Path)
    parser.add_argument('config')
    parser.add_argument('--rounds', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=1,
                        help="Batch size R of the nsys step (R > 1 reads the '_r<R>' CSVs; default 1).")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be >= 1')
    try:
        per_round, total = kernels_per_round(args.results_dir, args.config, args.rounds, args.batch_size)
    except ValueError as error:
        print(f'kernels_per_round: cannot determine: {error}', file=sys.stderr)
        return 1
    print(per_round)
    print(f'kernels_per_round: total={total} rounds={args.rounds} per_round={per_round} '
          f'remainder={total % args.rounds}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
