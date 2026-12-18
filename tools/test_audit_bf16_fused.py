"""Negative controls for the offline XPU timing and quality audit.

Run from the repo root: python -m pytest -q tools/test_audit_bf16_fused.py
"""
import copy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_bf16_fused as A


def cohort():
    archive = A.read(A.OLD / 'arc_eval96.json')
    rows = [r for r in archive['records'] if r['policy'] == A.GRAPH]
    return dict(records=rows + [dict(copy.deepcopy(r), policy=A.FUSED) for r in rows]), archive


def test_checks_both_replans_even_with_unchanged_wins():
    d, old = cohort()
    assert A.audit_quality(d, old)['exact_plans'] == 576
    d['records'][-1]['plan_sha256'][1] = '0' * 64
    with pytest.raises(ValueError, match='differs'):
        A.audit_quality(d, old)


def test_duplicate_rejected_and_reference_cannot_drift():
    d, old = cohort()
    d['records'][-1] = d['records'][-2]
    with pytest.raises(ValueError, match='duplicate'):
        A.audit_quality(d, old)
    d, old = cohort()
    d = copy.deepcopy(d)
    for row in [d['records'][0], d['records'][288]]:
        row['position_error'] += 0.25
    with pytest.raises(ValueError, match='archive'):
        A.audit_quality(d, old)


def timing():
    hashes = {key: str(i) * 64 for i, key in enumerate(A.SCENES)}
    data = dict(warmups=3, repeats=25, scenes={})
    for key, seed in A.SCENES.items():
        data['scenes'][key] = dict(seed=seed, plan_sha256=hashes[key], request=dict(
            orders=[[A.GRAPH, A.FUSED][::(-1)**i] for i in range(25)],
            raw_ms={A.GRAPH: [450.] * 25, A.FUSED: [300.] * 25}))
    return data, hashes


def test_recomputes_speed_and_rejects_high_tail_latency():
    d, hashes = timing()
    assert A.audit_timing(d, hashes)['6']['ratio'] == 1.5
    d['scenes']['6']['request']['raw_ms'][A.FUSED][-3:] = [510.] * 3
    with pytest.raises(ValueError, match='tail'):
        A.audit_timing(d, hashes)


@pytest.mark.parametrize('change', ['bad_plan', 'seed', 'scene', 'order', 'nan', 'count', 'noise'])
def test_timing_negative_controls(change):
    d, hashes = timing()
    row = d['scenes']['12']
    samples = row['request']['raw_ms'][A.FUSED]
    if change == 'bad_plan':
        row['plan_sha256'] = 'f' * 64
    if change == 'seed':
        row['seed'] += 1
    if change == 'scene':
        d['scenes'].pop('6')
    if change == 'order':
        row['request']['orders'][8] = [A.FUSED, A.FUSED]
    if change == 'nan':
        samples[0] = float('nan')
    if change == 'count':
        samples.pop()
    if change == 'noise':
        samples[:] = [449.] * 25
    with pytest.raises(ValueError):
        A.audit_timing(d, hashes)
