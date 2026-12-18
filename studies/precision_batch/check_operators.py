"""Check safe-BF16 rollout work and root permutation on one CEM update, without compilation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

SOURCE = Path(os.environ.get('HPML_LEWM_PATH') or Path(__file__).resolve().parent / '../../lewm').resolve()
sys.path.insert(0, str(SOURCE))
import cuda_planner as C
import model as M
import optimized as O
import precision_track as PT


def noise(runner, seeds, device):
    runner._noise = torch.empty(runner.max_rounds, runner.batch_size, M.CANDIDATES,
                                M.HORIZON, M.ACTION_DIM, device=device)
    C.fill_request_noise(runner, seeds, device)
    return runner._noise


def runner(model, roots):
    spec = PT.PRECISION_CONFIGS['fast_search_bf16_safe']
    return PT.CompiledPrecisionCUDARunner(model, precision=spec['precision'], layout=spec['layout'],
                                          max_rounds=spec['max_rounds'], keep_head_fp32=spec['keep_head_fp32'],
                                          batch_size=roots)


def check_batch(model, device):
    seeds = [73, 17]
    pairs = [M.image_pair(scene) for scene in (6, 12)]
    pixels, goals = [torch.cat(items) for items in zip(*pairs)]
    batch = runner(model, 2)
    with patch.object(batch, 'request_latents', side_effect=lambda z, target, seeds: (z, target, seeds)):
        z, target, original_seeds = batch.request(pixels, goals, seeds)
        rz, rt, reversed_seeds = batch.request(pixels.flip(0), goals.flip(0), seeds[::-1])
    draws = noise(batch, seeds, device)
    per_root = torch.cat([noise(runner(model, 1), s, device) for s in seeds], dim=1)
    reversed_draws = noise(batch, seeds[::-1], device)
    step = batch._make_round(device)
    mean = torch.zeros(2, M.HORIZON, M.ACTION_DIM, device=device)
    std = torch.ones_like(mean)
    base = step(z, target, mean, std, draws[0])
    reversed_result = step(rz, rt, mean, std, reversed_draws[0])
    fields = zip(('obs_latent', 'goal_latent', 'actions', 'std', 'cost'), (z, target, *base),
                 (rz, rt, *reversed_result))
    diffs = {k: (a - b.flip(0)).abs().max().item() for k, a, b in fields}
    noise_ok = torch.equal(draws, per_root) and torch.equal(draws, reversed_draws.flip(1))
    roots_ok = not torch.equal(pixels[0], pixels[1]) and original_seeds == seeds and reversed_seeds == seeds[::-1]
    distinct = not torch.equal(base[0][0], base[0][1])
    return z[:1], dict(policy='fast_search_bf16_safe', noise_rounds=batch.max_rounds, tested_updates=1,
        seeds=seeds, scenes=[6, 12], per_root_noise_exact=noise_ok, distinct_root_actions=distinct,
        reversed_max_abs_diff={k: value if math.isfinite(value) else None for k, value in diffs.items()},
        absolute_tolerance=1e-5,
        passed=batch.max_rounds == 20 and roots_ok and distinct and noise_ok and all(x <= 1e-5 for x in diffs.values()))


def check_hoist(model, z, device):
    spec = PT.PRECISION_CONFIGS['optimized_tree_bf16_safe_hoist_merge']
    parent = PT.PRECISION_CONFIGS['optimized_tree_bf16_safe']
    spec_ok = spec.get('hoist_merge') and {k:v for k,v in spec.items() if k != 'hoist_merge'} == parent
    cast = PT.get_cast_model(model, spec['precision'], keep_head_fp32=spec['keep_head_fp32'])
    plan = O.tree_plan(spec['layout'], str(device))
    actions = plan.materialize(torch.randn(300, 5, 10, device=device,
        generator=torch.Generator(device=device).manual_seed(47)))
    batch_shapes = []
    hook = cast.action_encoder.register_forward_pre_hook(lambda _, args: batch_shapes.append(list(args[0].shape)))
    try:
        with PT.precision_context(device, spec['precision']):
            reference = O.rollout(cast, z, actions, layout=spec['layout'], raw_ops=True, plan=plan)
            old = list(batch_shapes)
            batch_shapes.clear()
            changed = PT.prepare_hoist_merge_rollout(cast, spec['layout'], plan)(z, actions)
    finally:
        hook.remove()
    error = ((changed.float() - reference.float()).norm() / reference.float().norm()).item()
    tol = torch.finfo(torch.bfloat16).eps
    return dict(parent='optimized_tree_bf16_safe', candidate='optimized_tree_bf16_safe_hoist_merge',
        policy_round_budget=spec.get('max_rounds', M.ROUNDS), tested_rollouts=1, action_seed=47,
        parent_action_encoder_inputs=old, candidate_action_encoder_inputs=batch_shapes,
        relative_l2_error=error if math.isfinite(error) else None, relative_l2_tolerance=tol,
        prediction_shape=list(changed.shape),
        passed=bool(spec_ok and spec.get('max_rounds', M.ROUNDS)==30 and len(old)==5 and
                    batch_shapes==[[sum(plan.counts),1,10]] and changed.shape==reference.shape and error<tol))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    with PT.benchmark_reference_precision(device) as settings:
        model = M.load_model(device)
        z, batch = check_batch(model, device)
        hoist = check_hoist(model, z, device)
    files = ('cuda_planner.py','precision_track.py','optimized.py','fast_rollout.py','model.py')
    report = dict(device=str(device), gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        torch=str(torch.__version__), reference_precision=settings, checkpoint_sha256=M.SHA256['weights.pt'],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_sha256={name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in files},
        safe_bf16_batch=batch, safe_bf16_hoist=hoist)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Batched permutation', batch['passed'], 'hoisted rollout', hoist['passed'])
    return 0 if batch['passed'] and hoist['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
