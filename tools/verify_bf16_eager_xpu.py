"""Matched timing screen for the original eager FP32 flat search and the fused BF16 tree.

The policies use different proposals. Their outputs are compared for stability
within each policy, never for equality between the two policies.
"""
import argparse
import random
from pathlib import Path
import hashlib

import verify_bf16_graph as V
from verify_bf16_fused import CANDIDATE, SOURCES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a fresh output file')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    backend = V.torch.xpu
    names = ['baseline', CANDIDATE]
    import triton
    report = dict(parent=names[0], candidate=names[1], device=backend.get_device_name(),
                  trial=4, mode='eager', torch=V.torch.__version__, triton=triton.__version__,
                  scene=12, seed=47, warmups=3, repeats=15,
                  source_sha256={k: hashlib.sha256((V.ROOT / k).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                                 for k in SOURCES + ('tools/verify_bf16_eager_xpu.py',)})
    with V.PT.benchmark_reference_precision('xpu'), V.torch.inference_mode():
        model = V.M.load_model('xpu')
        pair = V.M.image_pair(report['scene'])
        ops = {name: lambda n=name: V.B.run(model, pair, report['seed'], n) for name in names}

        def fingerprints(outputs):
            # The original solver returns three fields and runs a fixed M.ROUNDS loop.
            if V.M.ROUNDS != 30 or any(not V.torch.isfinite(outputs['baseline'][k]).all() for k in V.FIELDS):
                raise ValueError('Invalid eager control')
            h = hashlib.sha256()
            for key in V.FIELDS:
                h.update(outputs['baseline'][key].contiguous().numpy().tobytes())
            return {'baseline': h.hexdigest(), CANDIDATE: V.digest(outputs[CANDIDATE])}

        def check(outputs):
            fp = fingerprints(outputs)
            report['timed_sha256'].append(fp)
            report['timed_eager_costs'].append(outputs['baseline']['cost'].item())
            if (fp[CANDIDATE] != report['plan_sha256'][CANDIDATE] or
                    any(not V.torch.equal(outputs['baseline'][key], warm[-1]['baseline'][key])
                        for key in ('actions', 'std'))):
                raise ValueError('Timed plan or fused output changed')

        # The flat search varies slightly in its reported final cost even
        # when actions and standard deviations match. Record the variation.
        # This is a timing screen only. The graph comparison remains bitwise.
        report.update(timed_sha256=[], timed_eager_costs=[])
        warm = [{name: op() for name, op in ops.items()} for _ in range(report['warmups'])]
        report['warmup_sha256'] = [fingerprints(row) for row in warm]
        report['warmup_eager_costs'] = [row['baseline']['cost'].item() for row in warm]
        report['plan_sha256'] = report['warmup_sha256'][-1]
        for row in warm:
            if (V.digest(row[CANDIDATE]) != report['plan_sha256'][CANDIDATE] or
                    any(not V.torch.equal(row['baseline'][key], warm[-1]['baseline'][key])
                        for key in ('actions', 'std'))):
                raise ValueError('Warm-up plan changed')
        report['request'] = V.paired_timings(ops, backend, report['repeats'], random.Random(4516), check,
                                             reference='baseline')
        report['eager_cost_range'] = max(report['timed_eager_costs']) - min(report['timed_eager_costs'])
        report['eager_bitwise_stable'] = all(t == report['plan_sha256'] for t in report['timed_sha256'])
        report['complete'] = True
        V.save(args.output, report)
        print(report['request']['speedups'], flush=True)


if __name__ == '__main__':
    main()
