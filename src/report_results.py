"""Compute the report's paired comparisons from the recorded GPU runs."""
import json
from pathlib import Path

import numpy as np

from lewm.stats import bootstrap_speedup_ci, quality_gate
from src.l4_evidence import FOLDER, read_l4


REPO = Path(__file__).resolve().parents[1]
MODAL = FOLDER / 'modal'
RUNS = json.loads((REPO / 'configs/report_runs.json').read_bytes())
I45 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms_as_rt1_p27'
T29 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4g2'
PARENT = 'optimized_tree_bf16_safe'
HOIST = PARENT + '_hoist_merge'


def load(path):
    if path.is_relative_to(MODAL):
        return read_l4(REPO, path)
    return json.loads((REPO / path).read_bytes())


def artifact(case):
    return MODAL / (case + '.json')


def timing(source, panel, name, launch, scenes, seed, roots, precision, ref, variant, pairs, stored):
    a, b = (np.asarray(x, dtype=float) for x in pairs)
    assert len(a) == len(b) >= 8 and np.isfinite([a, b]).all() and np.min([a, b]) > 0
    stats = bootstrap_speedup_ci(a, b)
    # The precision CLI writes published speedup intervals rounded to 3 decimals.
    atol = .000501 if precision == 'safe BF16' else 1e-10
    assert np.allclose([stats['ratio'], *stats['ci']], stored, rtol=0, atol=atol), source
    ratio = stats['ratio']
    return dict(panel=panel, label=name, launch=launch, scenes=scenes, seed=seed,
                requests_per_batch=roots, precision=precision, n_pairs=len(a), reference_config=ref,
                candidate_config=variant, reference_median_ms=float(np.median(a)), candidate_median_ms=float(np.median(b)),
                reference_p95_ms=float(np.percentile(a, 95)), candidate_p95_ms=float(np.percentile(b, 95)),
                speedup=ratio, ci95_low=stats['ci'][0], ci95_high=stats['ci'][1],
                latency_reduction_pct=100 * (1 - 1 / ratio), source=source.as_posix())


def timing_rows():
    result = []
    source = artifact(RUNS['strict_latency'])
    d = load(source)
    ref = 'baseline_compiled'
    for candidate, label in [('optimized_cuda', 'Same-search flat'), ('optimized_tree_cuda', 'Prefix tree'), (I45, 'I45')]:
        samples = [np.concatenate([d['scenes'][s]['samples_ms'][k] for s in d['pooled']['scenes']]) for k in (ref, candidate)]
        saved = d['pooled']['speedups_vs_baseline_compiled'][candidate]
        result.append(timing(source, 'single request', label, 'B', '12,20', d['seed'], 1, 'strict FP32',
                             ref, candidate, samples, [saved['ratio'], *saved['ci']]))
    ref = 'baseline_compiled_batched'
    for launch, case in RUNS['serving_at_eight'].items():
        source = artifact(case)
        data = load(source)
        point = data['points']['8']
        samples = [np.concatenate([scene[key]['samples_ms'] for scene in point['per_scene'].values()]) for key in (ref, T29)]
        saved = point['pooled'][T29]['vs_baseline']
        result.append(timing(source, 'eight requests', 'T29', launch, '12', data['seed'], 8, 'strict FP32',
                             ref, T29, samples, [saved['ratio'], *saved['ci']]))
    for launch, cases in RUNS['bf16'].items():
        for scene_id, case in cases['latency'].items():
            scene = int(scene_id)
            source = artifact(case)
            d = load(source)
            assert d['scene'] == scene and all(d['results'][k]['used_compile'] for k in (PARENT, HOIST))
            saved = d['results'][HOIST]
            result.append(timing(source, 'BF16 hoist and merge', 'Hoist + merge', launch, str(scene), d['seed'], 1,
                                 'safe BF16', PARENT, HOIST, [d['raw_ms'][k] for k in (PARENT, HOIST)],
                                 [saved['speedup_vs_baseline'], *saved['speedup_vs_baseline_ci_95']]))
    return result


def quality_rows():
    def records(path, policy):
        data = load(path)['records']
        rows = data[policy] if isinstance(data, dict) else [r for r in data if r['policy'] == policy]
        keys = {(r['row'], r['seed']) for r in rows}
        assert len(rows) == len(keys) == 288 and len({k[0] for k in keys}) == 96
        return rows, keys

    def check(launch, ref_path, var_path, ref, variant):
        base, keys = records(ref_path, ref)
        var, var_keys = records(var_path, variant)
        assert keys == var_keys
        q = quality_gate(base + var, ref, variant)
        return dict(launch=launch, reference_config=ref, candidate_config=variant, pairs=q['paired_cases'],
                    scenes=q['clusters'], reference_successes=q['reference_successes'], candidate_successes=q['variant_successes'],
                    gained=q['gained'], lost=q['lost'], difference_pp=100*q['difference'], ci95_low_pp=100*q['ci_95'][0],
                    ci95_high_pp=100*q['ci_95'][1], margin_pp=-7.5, passed=q['passed'],
                    reference_source=ref_path.as_posix(), candidate_source=var_path.as_posix())

    result = []
    for launch, case in RUNS['strict_quality'].items():
        source = artifact(case)
        for variant in ['optimized_cuda', I45] + ([T29+'@R16'] if launch == 'D' else []):
            result.append(check(launch, source, source, 'baseline', variant))
    frozen = Path(RUNS['archived_flat_quality'])
    for launch, cases in RUNS['bf16'].items():
        path = artifact(cases['quality'])
        result.append(check(launch, path, path, PARENT, HOIST))
        result.append(check(launch, frozen if launch=='N' else path, path, 'baseline', HOIST))
    return result
