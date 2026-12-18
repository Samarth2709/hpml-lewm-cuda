"""Audit matched XPU planning requests from raw data. No accelerator is needed."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lewm'))
import stats

DEFAULT = ROOT / 'results/bf16_xpu_fused_2026_12_13'
OLD = ROOT / 'results/bf16_graph_2026_12_13'
PORTABLE = 'optimized_tree_bf16_safe_hoist_merge'
GRAPH = PORTABLE + '_xpu_graph'
FUSED = GRAPH + '_fused'
SCENES = {'12': 47, '6': 42, '20': 44}
FIELDS = ('source_sha256', 'torch', 'triton', 'device', 'parent', 'candidate')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def paired_records(records, policy):
    rows = [r for r in records if r['policy'] == policy]
    index = {(r['row'], r['seed']): r for r in rows}
    require(len(rows) == 288 and set(index) == {(i, s) for i in range(96) for s in (42, 43, 44)},
            f'Incomplete or duplicate cases for {policy}')
    return {key: {k: v for k, v in row.items() if k != 'policy'} for key, row in index.items()}


def audit_quality(data, frozen):
    require(len(data['records']) == 576, 'Need 288 paired case records')
    a, b = (paired_records(data['records'], p) for p in (GRAPH, FUSED))
    require(a == b, 'Plan or simulator outcome differs from current graph')
    require(a == paired_records(frozen['records'], GRAPH), 'Plan or outcome differs from the GitHub archive')
    for row in a.values():
        hashes = row['plan_sha256']
        require(len(hashes) == 2 and all(len(h) == 64 and len(bytes.fromhex(h)) == 32 for h in hashes),
                'Missing plan fingerprint')
        require(math.isfinite(row['position_error']) and math.isfinite(row['angle_error']),
                'Nonfinite simulator output')
    gate = stats.quality_gate(data['records'], GRAPH, FUSED)
    require(gate['paired_cases'] == 288 and gate['clusters'] == 96 and gate['passed'], 'Quality failed')
    return dict(cases=288, exact_plans=576, graph_successes=gate['reference_successes'],
                fused_successes=gate['variant_successes'], gained=gate['gained'], lost=gate['lost'],
                matches_archive=True)


def ratios(samples, reference=GRAPH):
    parent = samples[reference]
    new = samples[FUSED]
    info = stats.bootstrap_speedup_ci(parent, new)
    ms = [float(np.median(t)) for t in (parent, new)]
    p95 = [float(np.percentile(t, 95)) for t in (parent, new)]
    return dict(before_ms=ms[0], after_ms=ms[1], ratio=info['ratio'], ci95=info['ci'],
                reduction_pct=100 * (1 - ms[1] / ms[0]), before_p95=p95[0], after_p95=p95[1],
                wins=int(np.sum(np.asarray(new) < parent)), pairs=len(parent))


def audit_timing(data, expected, portable=False):
    count = 10 if portable else 25
    policies = {GRAPH, FUSED} | ({PORTABLE} if portable else set())
    require(data['warmups'] == 3 and data['repeats'] == count and set(data['scenes']) == set(SCENES),
            'Changed scene count or sample schedule')
    result = {}
    for key, seed in SCENES.items():
        block = data['scenes'][key]
        require(block['seed'] == seed and block['plan_sha256'] == expected[key], 'Changed plan or seed')
        samples, orders = block['request']['raw_ms'], block['request']['orders']
        require(set(samples) == policies and len(orders) == count, 'Missing timing data')
        require(all(sorted(order) == sorted(policies) for order in orders), 'Invalid order')
        require(len({tuple(o) for o in orders}) > 1, 'Missing order randomization')
        for sample in samples.values():
            require(np.shape(sample) == (count,) and np.isfinite(sample).all() and min(sample) > 0,
                    'Invalid or missing observations')
        result[key] = ratios(samples, PORTABLE if portable else GRAPH)
        if not portable:
            r = result[key]
            require(r['ci95'][0] > 1.01 and r['after_p95'] < r['before_p95'],
                    f'Warm speed or tail latency failed on scene {key}')
        else:
            result[key]['graph_ms'] = float(np.median(samples[GRAPH]))
    return result


def audit(folder):
    runs = {}
    for name, mode, trial in [('quality', 'quality', 0), ('timing_a', 'timing', 1), ('timing_b', 'timing', 2),
                              ('portable', 'portable', 3), ('first_parent', 'first-parent', 0),
                              ('first_candidate', 'first-candidate', 0)]:
        d = read(folder / (name + '.json'))
        require(d['complete'] is True and d['mode'] == mode and d['trial'] == trial, 'Wrong experiment ' + name)
        require(d['parent'] == GRAPH and d['candidate'] == FUSED, 'Unexpected policies')
        runs[name] = d
    quality = runs['quality']
    require(all(r[k] == quality[k] for r in runs.values() for k in FIELDS), 'Different environments or code')
    require(len(quality['source_sha256']) == 10 and 'lewm/bf16_xpu_fused.py' in quality['source_sha256'],
            'Missing source provenance')
    for key, digest in quality['source_sha256'].items():
        path = (ROOT / key).resolve()
        require(path.is_relative_to(ROOT) and path.suffix == '.py', 'Bad source path')
        require(hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == digest,
                'Source changed since measurement: ' + key)
    frozen = read(OLD / 'arc_eval96.json')
    require(frozen['device'] == quality['device'] and frozen['torch'] == quality['torch'], 'Different reference')
    outcome = audit_quality(quality, frozen)
    expected = {str(r['scene']): r['sha256']
                for r in read(OLD / 'arc_environment.json')['parent_spot_check']['scenes']}
    cold = {}
    for name, policy in [('first_parent', GRAPH), ('first_candidate', FUSED)]:
        c = runs[name]
        require(c['policy'] == policy and c['plan_sha256'] == expected['12'] and
                math.isfinite(c['first_call_ms']) and c['first_call_ms'] > 0, 'Incorrect first request')
        cold[name] = c['first_call_ms']
    a = audit_timing(runs['timing_a'], expected)
    b = audit_timing(runs['timing_b'], expected)
    require(runs['timing_a']['scenes'] != runs['timing_b']['scenes'], 'Duplicate trials')
    eager = read(folder / 'eager.json')
    require(eager['complete'] is True and eager['mode'] == 'eager' and eager['trial'] == 4
            and eager['scene'] == 12 and eager['seed'] == 47 and eager['repeats'] == 15
            and eager['warmups'] == 3 and eager['parent'] == 'baseline'
            and eager['plan_sha256'][FUSED] == expected['12']
            and all(eager[k] == quality[k] for k in ('torch', 'triton', 'device', 'candidate')),
            'Eager reference metadata mismatch')
    require(len(eager['warmup_sha256']) == len(eager['warmup_eager_costs']) == 3
            and all(s[FUSED] == expected['12'] for s in eager['warmup_sha256'])
            and eager['warmup_sha256'][-1] == eager['plan_sha256']
            and all(math.isfinite(n) for n in eager['warmup_eager_costs']), 'Bad eager warm-up history')
    costs = eager['timed_eager_costs']
    require(len(costs) == len(eager['timed_sha256']) == 15 and np.isfinite(costs).all()
            and all(fp[FUSED] == expected['12'] for fp in eager['timed_sha256'])
            and eager['eager_cost_range'] == max(costs) - min(costs)
            and eager['eager_bitwise_stable'] == all(fp == eager['plan_sha256'] for fp in eager['timed_sha256']),
            'Incomplete eager stability check')
    extra = 'tools/verify_bf16_eager_xpu.py'
    runner = hashlib.sha256((ROOT / extra).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    require(eager['source_sha256'] == {**quality['source_sha256'], extra: runner}, 'Stale eager script')
    raw, orders = eager['request']['raw_ms'], eager['request']['orders']
    require(set(raw) == {'baseline', FUSED} and len(orders) == 15 and
            {tuple(o) for o in orders} == {('baseline', FUSED), (FUSED, 'baseline')}, 'Unpaired eager screen')
    require(all(np.shape(t) == (15,) and np.isfinite(t).all() and min(t) > 0 for t in raw.values()),
            'Invalid eager timings')
    return dict(eager_scene12=ratios(raw, 'baseline'), eager_cost_range=eager['eager_cost_range'],
                eager_bitwise_stable=eager['eager_bitwise_stable'], device=quality['device'],
                quality=outcome, first_call_ms=cold,
                timing_a=a, timing_b=b, portable=audit_timing(runs['portable'], expected, True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=DEFAULT)
    args = parser.parse_args()
    summary = json.dumps(audit(args.folder), indent=2, allow_nan=False) + '\n'
    (args.folder / 'summary.json').write_text(summary, encoding='utf8')
    print(summary)


if __name__ == '__main__':
    main()
