"""Compare the opt-in fused Intel BF16 policy to the exact GitHub graph policy."""
import argparse
import hashlib
import random
from pathlib import Path

import verify_bf16_graph as V

PARENT = V.B.BF16_XPU_GRAPH
CANDIDATE = V.B.BF16_XPU_FUSED
PORTABLE = V.PARENT
SOURCES = ('lewm/benchmark.py', 'lewm/bf16_replay.py', 'lewm/bf16_xpu_fused.py',
           'lewm/precision_track.py', 'lewm/optimized.py', 'lewm/fast_rollout.py',
           'lewm/model.py', 'lewm/evaluate.py', 'tools/verify_bf16_graph.py', 'tools/verify_bf16_fused.py')


def timing(model, report, path, include_portable):
    names = ([PORTABLE] if include_portable else []) + [PARENT, CANDIDATE]
    rng = random.Random(2413 + report['trial'])
    count = 10 if include_portable else 25
    report.update(warmups=3, repeats=count, scenes={})
    for scene, seed in V.SCENES:
        pair = V.M.image_pair(scene)
        operations = {name: lambda n=name: V.B.run(model, pair, seed, n) for name in names}
        expected = V.compare_plans({name: op() for name, op in operations.items()})

        def check(outputs):
            if V.compare_plans(outputs) != expected:
                raise ValueError('Warm plan changed')

        for _ in range(report['warmups'] - 1):
            check({name: op() for name, op in operations.items()})
        block = V.paired_timings(operations, V.torch.xpu, count, rng, check, reference=PARENT)
        report['scenes'][scene] = dict(seed=seed, plan_sha256=expected, request=block)
        V.save(path, report)
        print(scene, block['speedups'][CANDIDATE], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['quality', 'timing', 'portable', 'first-parent', 'first-candidate'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--trial', type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a fresh output path')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import triton
    report = dict(mode=args.mode, trial=args.trial, parent=PARENT, candidate=CANDIDATE,
                  complete=False, torch=V.torch.__version__, triton=triton.__version__,
                  device=V.torch.xpu.get_device_name(),
                  source_sha256={k: hashlib.sha256((V.ROOT / k).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                                 for k in SOURCES})
    with V.PT.benchmark_reference_precision('xpu'), V.torch.inference_mode():
        model = V.M.load_model('xpu')
        if args.mode == 'quality':
            V.quality(model, CANDIDATE, report, args.output, parent=PARENT)
        elif args.mode.startswith('first-'):
            name = PARENT if args.mode == 'first-parent' else CANDIDATE
            V.first_call(model, name, report, V.torch.xpu)
        else:
            timing(model, report, args.output, args.mode == 'portable')
    report['complete'] = True
    V.save(args.output, report)


if __name__ == '__main__':
    main()
