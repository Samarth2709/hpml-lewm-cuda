"""Recompute a graph comparison on CPU from the raw, matched experiments."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lewm'))
import stats

FOLDER = ROOT / 'results/bf16_graph_2026_12_13'
PARENT = 'optimized_tree_bf16_safe_hoist_merge'
ENCODER = PARENT + '_encoder_graph'
COMBINED = PARENT + '_xpu_graph'
SEARCH = PARENT + '_xpu_search_only'
SCENES = {'12': 47, '6': 42, '20': 44}


def load(folder, stem, backend, candidate):
    data = json.loads((folder / (stem + '.json')).read_bytes())
    if data['complete'] is not True or data['backend'] != backend or data['candidate'] != candidate or data['parent'] != PARENT:
        raise ValueError(f'Wrong device, planner or incomplete artifact: {stem}')
    return data


def quality(records, candidate=COMBINED):
    keys = {(row, seed) for row in range(96) for seed in (42, 43, 44)}
    groups = {name: {} for name in (PARENT, candidate)}
    for record in records:
        group = groups[record['policy']]
        key = (record['row'], record['seed'])
        if key in group or not isinstance(record['success'], bool):
            raise ValueError(f'Duplicate episode or invalid label at {key}')
        first = record['first_success']
        if (first is not None) != record['success'] or (first is not None and not 1 <= first <= 50):
            raise ValueError(f'Invalid success step at {key}')
        if not np.isfinite([record['position_error'], record['angle_error']]).all():
            raise ValueError(f'Invalid final errors at {key}')
        plans = record['plan_sha256']
        if len(plans) != 2 or any(len(bytes.fromhex(h)) != 32 for h in plans):
            raise ValueError('Expected hashes for both replans')
        group[key] = {k: v for k, v in record.items() if k != 'policy'}
    if any(set(group) != keys for group in groups.values()):
        raise ValueError('Expected exactly 96 rows and seeds 42, 43 and 44 for each policy')
    if groups[PARENT] != groups[candidate]:
        raise ValueError('The graph changed at least one plan or episode outcome')
    return stats.quality_gate(records, PARENT, candidate)


def timing(block, names, n, reference=PARENT):
    orders, raw = block['orders'], block['raw_ms']
    if set(raw) != set(names) or len(orders) != n or any(sorted(order) != sorted(names) for order in orders):
        raise ValueError('The timing block is not paired')
    for values in raw.values():
        if np.shape(values) != (n,) or not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError('Missing or invalid measurements')
    result = {}
    for name, values in raw.items():
        speedup = stats.bootstrap_speedup_ci(raw[reference], values)
        result[name] = dict(median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)),
                            ratio=speedup['ratio'], ci=speedup['ci'])
        if 'summary' in block and not np.allclose(
                [result[name][k] for k in ('median_ms', 'p95_ms')],
                [block['summary'][name][k] for k in ('median_ms', 'p95_ms')], rtol=1e-9):
            raise ValueError('Reported latency disagrees with raw samples')
        if 'speedups' in block and name != reference:
            saved = block['speedups'][name]
            if not np.allclose([speedup['ratio'], *speedup['ci']], [saved['ratio'], *saved['ci']], rtol=1e-9):
                raise ValueError('Reported speedup disagrees with raw pairs')
    return result


def check_original(cohort, control, environment):
    """Check the archived spot checks run using the untouched GitHub planner."""
    if environment['source_sha256'] != cohort['source_sha256'] or environment['device'] != cohort['device']:
        raise ValueError('Recorded environment differs from experiment')
    check = environment['parent_spot_check']
    if check['revision'] != '07d8442587e04ab938a3081e0a5173f255fbcbc6':
        raise ValueError('Unexpected GitHub baseline')
    observed = {(row['row'], row['seed']): row['plan_sha256'][0]
                for row in cohort['records'] if row['policy'] == PARENT}
    pairs = {(row['row'], row['seed']): row['sha256'] for row in check['episodes']}
    if len(pairs) != 3 or any(observed.get(key) != value for key, value in pairs.items()):
        raise ValueError('GitHub baseline episode mismatch')
    expected = {(str(row['scene']), row['seed']): row['sha256'] for row in check['scenes']}
    timed = {(scene, row['seed']): row['plan_sha256'] for scene, row in control['scenes'].items()}
    if expected != timed:
        raise ValueError('GitHub baseline scene mismatch')


def audit(folder, backend='xpu'):
    prefix, candidate = ('arc', COMBINED) if backend == 'xpu' else ('cuda', ENCODER)
    def read(name):
        return load(folder, f'{prefix}_{name}', backend, candidate)
    cohort = read('eval96')
    report = read('timing')
    cold = [read(name) for name in ('cold_parent', 'cold_candidate')]
    control = read('search_control') if backend == 'xpu' else None
    for run in [report] + cold + ([control] if control is not None else []):
        for field in ('device', 'torch', 'source_sha256'):
            if run[field] != cohort[field]:
                raise ValueError(f'Mismatched {field}')
    if [run['policy'] for run in cold] != [PARENT, candidate] or cold[0]['plan_sha256'] != cold[1]['plan_sha256']:
        raise ValueError('First-call plans or configurations differ')
    if any(not np.isfinite(run['first_call_ms']) or run['first_call_ms'] <= 0 for run in cold):
        raise ValueError('Invalid first call')
    if control is not None and (control['reference'] != SEARCH or
                                control['scenes']['12']['plan_sha256'] != cold[0]['plan_sha256']):
        raise ValueError('Search-only control disagrees with the first request')
    for run in (report, control):
        if run is not None and (set(run['scenes']) != set(SCENES) or (run['warmups'], run['repeats']) != (3, 25)):
            raise ValueError('Expected three scenes, three warm-ups and 25 request pairs')
    gate = quality(cohort['records'], candidate)
    if gate != cohort['quality']:
        raise ValueError('Saved quality summary disagrees with episode records')
    environment = folder / 'arc_environment.json'
    if control is not None and environment.exists():
        check_original(cohort, control, json.loads(environment.read_bytes()))
    scenes = {}
    for scene, seed in SCENES.items():
        row = report['scenes'][scene]
        if row['seed'] != seed:
            raise ValueError('Changed seed')
        names = [PARENT, ENCODER, COMBINED] if backend == 'xpu' else [PARENT, ENCODER]
        scenes[scene] = dict(encoder=timing(row['encoder'], [PARENT, ENCODER], 50),
                             request=timing(row['request'], names, 25))
        if control is not None:
            extra = control['scenes'][scene]
            if extra['seed'] != seed:
                raise ValueError('Changed control seed')
            scenes[scene]['search_control'] = timing(extra['request'], [SEARCH, COMBINED], 25, SEARCH)

    def passes(name, stage='request', reference=PARENT):
        return all(d[stage][name]['ci'][0] > 1.01 and
                   d[stage][name]['p95_ms'] < d[stage][reference]['p95_ms'] for d in scenes.values())

    return dict(device=cohort['device'], torch=cohort['torch'], quality=gate, exact_replans=2*gate['paired_cases'],
                cold_ms={run['policy']: run['first_call_ms'] for run in cold}, scenes=scenes,
                encoder_only_request_timing_pass=passes(ENCODER),
                encoder_after_search_pass=passes(COMBINED, 'search_control', SEARCH) if control is not None else None,
                candidate_pass=gate['passed'] and passes(candidate))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=FOLDER)
    parser.add_argument('--device', choices=('xpu', 'cuda'), default='xpu')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    text = json.dumps(audit(args.folder, args.device), indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(text, encoding='utf-8')
    else:
        print(text, end='')
