"""Isolate capture and scheduling differences in the 30-round two-stream trial."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'lewm'))
import benchmark as B
import model as M


FIELDS = ('actions', 'std', 'cost')
INPUT_BUFFERS = ('_z', '_target', '_noise')


def differences(a, b, fields):
    return {field: float((a[field] - b[field]).abs().max()) for field in fields}


def capture_state(runner):
    return {field: getattr(runner, field).clone() for field in INPUT_BUFFERS}


def serial_reference(source, pixels, goals, seeds):
    plans, inputs = [], []
    for i, seed in enumerate(seeds):
        plans.append(source.request(pixels[i:i+1], goals[i:i+1], seed))
        inputs.append(capture_state(source))
    return plans, inputs


def capture_layout(source, runners):
    parts = [source, *runners]
    fields = (*INPUT_BUFFERS, '_out_mean', '_out_std', '_out_cost')
    buffers = [getattr(part, field).data_ptr() for part in parts for field in fields]
    return dict(distinct_storage_across_all_graph_inputs_and_outputs=len(set(buffers)) == len(buffers),
                same_compiled_round=all(part._compiled_round is source._compiled_round for part in runners),
                same_model=all(part._m_exec is source._m_exec for part in runners),
                distinct_graphs=len({id(part._graph) for part in parts}) == len(parts))


def record_mode(mode, group, pixels, goals, seeds, truth, truth_inputs):
    streams = group.streams
    try:
        if mode == 'private_main_stream':
            group.streams = None
        if mode == 'private_own_stream_serialized':
            results = []
            for i, (part, stream) in enumerate(zip(group.runners, streams)):
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    part.launch(pixels[i:i+1], goals[i:i+1], seeds[i:i+1])
                stream.synchronize()  # Hold the second launch until the first search finishes.
                results.append(part.outputs())
        else:
            output = group.request(pixels, goals, seeds)
            results = [{field: output[field][i:i+1] for field in FIELDS} for i in range(len(seeds))]
        return [
            dict(plan=differences(result, truth[i], FIELDS),
                 graph_inputs=differences(capture_state(group.runners[i]), truth_inputs[i], INPUT_BUFFERS))
            for i, result in enumerate(results)
        ]
    finally:
        group.streams = streams


def cohort_fixture():
    import evaluate as E
    asset, _, _ = E.SETS['eval96']
    pairs = []
    with np.load(M.asset(asset)) as data:
        for row in (0, 1):
            sim = E.create_simulator()
            try:
                pairs.append(E.planner_pair(E.start_episode(sim, data, row)))
            finally:
                sim.close()
    # The second actual eval96 group in row-major, seed-major order.
    return pairs, torch.cat([p[0] for p in pairs]), torch.cat([p[1] for p in pairs]), [44, 42]


@torch.inference_mode()
def measure(scenes, repeats, policy, control_only):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = M.load_model('cuda')
    serial = B.get_batch_runner(model, policy + '_serial', 2)
    group = B.get_batch_runner(model, policy + '_streams', 2)
    # Match the order of throughput.py's first cold-start checks before allocating diagnostic buffers.
    pairs, pixels, goals, seeds = B.batch_inputs(6, 47, 2)
    serial.request(pixels, goals, seeds)
    B.run(model, pairs[0], seeds[0], policy)
    if not control_only:
        group.request(pixels, goals, seeds)
    report = dict(torch=torch.__version__, cuda=torch.version.cuda, policy=policy,
                  cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                  deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  source_is_canonical=serial.runner is B._RUNNER_CACHE[(id(model), policy, 1)],
                  graph_layout=None if control_only else capture_layout(serial.runner, group.runners), scenes={})
    fixtures = [(scene, B.batch_inputs(scene, 47, 2)) for scene in scenes]
    fixtures.append(('eval96_rows_0_1_seeds_44_42', cohort_fixture()))
    for scene, (pairs, pixels, goals, seeds) in fixtures:
        truth, buffers = serial_reference(serial.runner, pixels, goals, seeds)
        canonical = [B.run(model, pair, seed, policy) for pair, seed in zip(pairs, seeds)]
        canonical_batched_inputs = [B.run(model, (pixels[i:i+1], goals[i:i+1]), seed, policy)
                                    for i, seed in enumerate(seeds)]
        record = dict(serial_vs_independent=[differences(a, b, FIELDS) for a, b in zip(truth, canonical)],
                      canonical_cat_slice_vs_individual=[differences(a, b, FIELDS)
                                                          for a, b in zip(canonical_batched_inputs, canonical)],
                      tests=[])
        report['scenes'][scene] = record
        if control_only:
            continue
        for i in range(repeats):
            for reversed_order in (False, True):
                x, y, s, plans, captures = pixels, goals, seeds, truth, buffers
                if reversed_order:
                    x, y, s, plans, captures = x.flip(0), y.flip(0), s[::-1], plans[::-1], captures[::-1]
                for mode in ('concurrent', 'private_main_stream', 'private_own_stream_serialized'):
                    diffs = record_mode(mode, group, x, y, s, plans, captures)
                    record['tests'].append(dict(repeat=i, reverse=reversed_order, mode=mode, seeds=s, roots=diffs))
        print('Completed scene', scene, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', nargs='+', type=int, default=[6, 12, 20])
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--policy', choices=[B.HOIST_SERVING_POLICY, B.PRECISION_SERVING_POLICY],
                        default=B.HOIST_SERVING_POLICY)
    parser.add_argument('--serial-control-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('A CUDA GPU is required')
    with torch._dynamo.config.patch(recompile_limit=64):
        report = measure(args.scenes, args.repeats, args.policy, args.serial_control_only)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf8')
