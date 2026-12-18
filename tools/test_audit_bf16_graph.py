"""Negative controls for the graph experiment's completeness and exact-match gates.

Run from the repo root: python -m pytest -q tools/test_audit_bf16_graph.py
"""
import copy
import json
import pytest

import audit_bf16_graph as audit


def records():
    return [dict(row=r, seed=s, success=(r % 2 == 0), policy=policy, plan_sha256=['01'*32, '02'*32],
                 first_success=30 if r % 2 == 0 else None, position_error=0., angle_error=0.)
            for r in range(96) for s in (42, 43, 44) for policy in (audit.PARENT, audit.COMBINED)]


def test_removing_or_replacing_a_pair_is_detected():
    data = records()
    assert audit.quality(data)['paired_cases'] == 288
    with pytest.raises(ValueError, match='Expected exactly'):
        audit.quality(data[:-2])
    with pytest.raises(ValueError, match='Duplicate'):
        audit.quality(data[:-1] + [data[1]])


def test_unchanged_aggregate_cannot_hide_a_changed_plan():
    data = records()
    data[-1]['plan_sha256'][1] = 'aa'*32
    with pytest.raises(ValueError, match='changed'):
        audit.quality(data)


def test_shuffling_success_labels_cannot_hide_episode_regressions():
    data = records()
    for key in ['success', 'first_success']:
        data[1][key], data[7][key] = data[7][key], data[1][key]
    with pytest.raises(ValueError, match='changed'):
        audit.quality(data)


def test_unpaired_or_nonfinite_timings_are_rejected():
    names = [audit.PARENT, audit.COMBINED]
    block = dict(raw_ms={name: [10., 11., 12.] for name in names}, orders=[names, names[::-1], names])
    assert audit.timing(block, names, 3)[audit.COMBINED]['ratio'] == 1.0
    bad = copy.deepcopy(block)
    bad['orders'][0] = [names[0]] * 2
    with pytest.raises(ValueError, match='not paired'):
        audit.timing(bad, names, 3)
    for x in (0., -1., float('nan'), float('inf')):
        bad = copy.deepcopy(block)
        bad['raw_ms'][audit.COMBINED][1] = x
        with pytest.raises(ValueError, match='invalid measurements'):
            audit.timing(bad, names, 3)


def test_invalid_success_step_and_nonfinite_errors_are_rejected():
    for key, value in [('first_success', 51), ('first_success', None), ('angle_error', float('inf'))]:
        data = records()
        data[0][key] = data[1][key] = value
        with pytest.raises(ValueError, match='Invalid'):
            audit.quality(data)


def test_forged_reported_speedup_is_detected():
    names = [audit.PARENT, audit.ENCODER]
    block = dict(raw_ms={name: [10., 11., 12.] for name in names}, orders=[names] * 3,
                 speedups={audit.ENCODER: dict(ratio=2., ci=[1.8, 2.2])})
    with pytest.raises(ValueError, match='speedup disagrees'):
        audit.timing(block, names, 3)


def test_arc_data_cannot_substitute_for_a_cuda_run(tmp_path):
    path = tmp_path / 'cuda_eval96.json'
    path.write_text(json.dumps(dict(complete=True, backend='xpu', parent=audit.PARENT,
                                    candidate=audit.ENCODER)))
    with pytest.raises(ValueError, match='Wrong device'):
        audit.load(tmp_path, 'cuda_eval96', 'cuda', audit.ENCODER)


def test_search_reference_is_relative_to_its_own_measurements():
    names = [audit.SEARCH, audit.COMBINED]
    block = dict(raw_ms={audit.SEARCH: [10., 12., 11.], audit.COMBINED: [5., 6., 5.5]},
                 orders=[names, names[::-1], names])
    result = audit.timing(block, names, 3, reference=audit.SEARCH)
    assert result[audit.SEARCH]['ratio'] == 1
    assert result[audit.COMBINED]['ci'] == [2., 2.]


def test_original_commit_spot_checks_cannot_drift():
    cohort = dict(records=records(), device='xpu', source_sha256={})
    control = dict(scenes={'12': dict(seed=47, plan_sha256='03'*32)})
    check = dict(revision='07d8442587e04ab938a3081e0a5173f255fbcbc6',
                 episodes=[dict(row=i, seed=42, sha256='01'*32) for i in range(3)],
                 scenes=[dict(scene=12, seed=47, sha256='03'*32)])
    env = dict(source_sha256={}, device='xpu', parent_spot_check=check)
    audit.check_original(cohort, control, env)
    check['episodes'][1]['sha256'] = '04'*32
    with pytest.raises(ValueError, match='baseline episode mismatch'):
        audit.check_original(cohort, control, env)
