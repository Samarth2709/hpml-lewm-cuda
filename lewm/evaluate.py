"""Closed-loop PushT task success for each planner, using the pinned stable-worldmodel 0.0.6 simulator.

Each episode resets to a recorded start, uses the recorded state 25 commands later as the goal, plans and
executes 25 commands, replans once and executes 25 more. Success means the simulator's success region was
reached at any command. `--set eval96` is the frozen 288-episode cohort; a policy passes the quality gate if
the 95% cluster-bootstrap CI lower bound of its success difference vs the first policy is above -7.5 pp.
`--batch-policies` plays R episodes in lockstep, one batched planner request per replan.

Example: python lewm/evaluate.py --set eval96 --policies baseline optimized_tree --output eval.json
"""
import os
for flag in ('PYTORCH_MPS_FAST_MATH', 'TORCHINDUCTOR_USE_FAST_MATH', 'PYTORCH_ENABLE_MPS_FALLBACK'):
    os.environ.setdefault(flag, '0')

import argparse
import gc
import json
from pathlib import Path
import statistics
import time

from simulator.adapter import create_simulator  # import before torch: it pins its own pymunk
import numpy as np
import torch
import benchmark as B
import model as M
import stats as S
from vendor.encoder import preprocess
from benchmark import CONFIGS, run

# Cohorts: (data file, episode rows, solver seeds).
# - 'dev': 6 development scenes x 2 seeds = 12 pairs, a quick check
# - 'dev24': 24 development episodes x 2 seeds = 48 pairs
# - 'fresh': 32 starts not used during development x 2 seeds = 64 pairs
# - 'eval96': 96 stratified episodes x 3 seeds = 288 pairs, the final quality gate
SETS = {
    'dev': ('development_scenes.npz', (2, 5, 8, 13, 15, 17), (101, 103)),
    'dev24': ('development_scenes.npz', tuple(range(24)), (42, 43)),
    'fresh': ('eval_starts.npz', tuple(range(32)), (301, 307)),
    'eval96': ('cohort/pusht_96_episode_evaluation_cohort.npz', tuple(range(96)), (42, 43, 44)),
}

# Configs that benchmark.get_batch_runner can build at any batch size R.
BATCH_CHOICES = B.batch_sweep_configs(list(CONFIGS) + list(B.BATCH_ONLY_CONFIGS))

# A batched replan-0 plan that differs from the single-request plan by more than this counts as different.
PLAN_TOLERANCE = 1e-5


def load_normalization():
    """(scale, offset) of the inverse action normalization."""
    norm = json.loads((M.ASSETS / 'normalization.json').read_text())
    return np.array(norm['scale']), np.array(norm['mean'])


def start_episode(sim, data, row):
    """Reset `sim` to the recorded start of `row`. Returns the episode state (a dict)."""
    start, goal = data['states'][row, 0], data['states'][row, 25]
    obs, info = sim.reset(start, goal, 42)
    goal_image = np.asarray(info['goal']).copy()
    return dict(sim=sim, goal=goal, obs=obs, goal_image=goal_image, hits=[], commands=0)


def planner_pair(state):
    """(current image, goal image) of an episode as planner input: two [1, 1, 3, 224, 224] CPU tensors."""
    pixels = preprocess(state['obs']['pixels'][None]).unsqueeze(1)
    goal = preprocess(state['goal_image'][None]).unsqueeze(1)
    return pixels, goal


def execute_plan(state, actions, scale, offset):
    """Execute one plan (normalized actions [5, 10] = 25 commands) in the episode's own simulator."""
    raw = actions.reshape(25, 2).numpy().copy()
    raw *= scale  # inverse action normalization, in place in FP32 exactly as the original protocol
    raw += offset
    for action in raw:
        obs, _, success, truncated, _ = state['sim'].step(action)
        assert not truncated and np.isfinite(obs['state']).all()
        state['obs'] = obs
        state['commands'] += 1
        if success:
            state['hits'].append(state['commands'])


def episode_record(state, row, seed, policy):
    """The result record of a finished episode."""
    final = np.asarray(state['obs']['state'])
    goal = state['goal']
    hits = state['hits']
    angle = abs(float(final[4] - goal[4]))
    return dict(row=row, seed=seed, policy=policy, success=bool(hits), first_success=hits[0] if hits else None,
                position_error=float(np.linalg.norm(final[:4] - goal[:4])), angle_error=min(angle, 2 * np.pi - angle))


def episode(data, row, policy, model, seed, plans=None):
    sim = create_simulator()  # fresh simulator per episode, as in the original protocol
    try:
        return _episode(sim, data, row, policy, model, seed, plans)
    finally:
        sim.close()


def _episode(sim, data, row, policy, model, seed, plans=None):
    """One single-request episode. plans: optional dict, gets plans[(row, seed)] = the replan-0 actions [5, 10]."""
    scale, offset = load_normalization()
    state = start_episode(sim, data, row)
    for replan in range(2):
        plan = run(model, planner_pair(state), seed + replan, policy)
        actions = plan['actions'][0]
        if replan == 0 and plans is not None:
            plans[(row, seed)] = actions.clone()
        execute_plan(state, actions, scale, offset)
    return episode_record(state, row, seed, policy)


def episode_cases(rows, seeds):
    """The cohort's (row, seed) cases in the order of the single-request loop."""
    cases = []
    for row in rows:
        for seed in seeds:
            cases.append((row, seed))
    return cases


def batch_groups(cases, batch_size):
    """Consecutive groups of batch_size cases. The last group is padded with copies of its last case.

    Returns (groups, padded): groups is a list of (cases of the group, number of real cases); padded is the
    number of copies added.
    """
    groups = []
    padded = 0
    for start in range(0, len(cases), batch_size):
        group = list(cases[start:start + batch_size])
        real = len(group)
        while len(group) < batch_size:
            group.append(group[-1])
            padded += 1
        groups.append((group, real))
    return groups, padded


def batched_policy_name(config, batch_size):
    """The 'policy' of a batched run's records, distinct from a single-request run of the same config."""
    return f'{config}@R{batch_size}'


def model_device(model):
    return str(next(model.parameters()).device)


def batched_group(data, group, config, model, runner, scale, offset):
    """Play the episodes of one group in lockstep: ONE batched request of R roots per replan.

    group: R (row, seed) cases. Returns (episode states, replan-0 actions [R, 5, 10]).
    Every simulator is closed before this returns.
    """
    sims = []
    try:
        states = []
        for row, _ in group:
            sim = create_simulator()  # fresh simulator per episode, as in episode()
            sims.append(sim)
            states.append(start_episode(sim, data, row))
        first_actions = None
        for replan in range(2):
            pixel_list = []
            goal_list = []
            for state in states:
                pixels, goal = planner_pair(state)
                pixel_list.append(pixels)
                goal_list.append(goal)
            pixels = torch.cat(pixel_list, dim=0)  # [R, 1, 3, 224, 224]
            goals = torch.cat(goal_list, dim=0)
            seeds = []
            for _, seed in group:
                seeds.append(seed + replan)
            # runner.request skips benchmark.run, so set the device-wide L2 persistence limit here.
            B.apply_l2_policy(config, model_device(model), len(group))
            plan = runner.request(pixels, goals, seeds)
            actions = plan['actions']  # [R, 5, 10]
            if replan == 0:
                first_actions = actions.clone()
            for i, state in enumerate(states):
                execute_plan(state, actions[i], scale, offset)
        return states, first_actions
    finally:
        for sim in sims:
            sim.close()


def evaluate_batched(data, cases, config, model, batch_size, plans=None):
    """Closed-loop episodes of every case with config `config` served as batched requests of R = batch_size.

    plans: optional dict, gets plans[(row, seed)] = the replan-0 actions [5, 10] of every real case.
    Returns (records, info). The padded copies of the last group make no record.
    """
    name = batched_policy_name(config, batch_size)
    scale, offset = load_normalization()
    groups, padded = batch_groups(cases, batch_size)
    runner = B.get_batch_runner(model, config, batch_size)
    records = []
    for index, (group, real) in enumerate(groups):
        states, first_actions = batched_group(data, group, config, model, runner, scale, offset)
        for slot in range(real):
            row, seed = group[slot]
            record = episode_record(states[slot], row, seed, name)
            record['batch_size'] = batch_size
            record['batch_index'] = index  # which batched request group
            record['batch_slot'] = slot  # root of the case inside its group
            records.append(record)
            print(json.dumps(record), flush=True)
            if plans is not None:
                plans[(row, seed)] = first_actions[slot].clone()
    info = dict(config=config, batch_size=batch_size, cases=len(cases), groups=len(groups),
                requests=2 * len(groups), padded_cases=padded)
    return records, info


def free_batch_runner(model, config, batch_size):
    """Drop the cached batched runner and give its GPU memory back."""
    B.drop_runner(model, config, batch_size)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def plan_agreement(single_plans, batched_plans, single_policy, tolerance=PLAN_TOLERANCE):
    """Replan-0 plans of a batched policy vs the single-request plans of `single_policy`, case by case.

    Both plan dicts: {(row, seed): actions [5, 10]}. At replan 0 both runs see the same reset image, goal image
    and seed, so a difference comes from batching alone. Returns None when no case is in both.
    """
    keys = []
    for key in batched_plans:
        if key in single_plans:
            keys.append(key)
    if not keys:
        return None
    differing = 0
    max_diff = 0.0
    for key in keys:
        diff = float((batched_plans[key] - single_plans[key]).abs().max())
        max_diff = max(max_diff, diff)
        if diff > tolerance:
            differing += 1
    return dict(single_policy=single_policy, cases=len(keys), differing_cases=differing,
                fraction_differing=differing / len(keys), max_abs_diff=max_diff, tolerance=tolerance)


def run_control(data, row, kind):
    """Sanity controls: 'expert_25' (recorded 25 commands) or 'zero_50' (50 zero commands)."""
    sim = create_simulator()
    try:
        start, goal = data['states'][row, 0], data['states'][row, 25]
        obs, _ = sim.reset(start, goal, 42)
        actions = data['raw_actions'][row, :25] if kind == 'expert_25' else np.zeros((50, 2), dtype=np.float32)
        hits = []
        for step, action in enumerate(actions, start=1):
            obs, _, success, truncated, _ = sim.step(action)
            assert not truncated and np.isfinite(obs['state']).all()
            if success:
                hits.append(step)
        return dict(row=row, control=kind, success=bool(hits), first_success=hits[0] if hits else None)
    finally:
        sim.close()


def unique(values):
    """Copy of `values` without repeats (first-seen order kept)."""
    out = []
    for value in values:
        if value not in out:
            out.append(value)
    return out


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    default_dev = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    p.add_argument('--device', default=default_dev)
    p.add_argument('--set', choices=SETS, default='dev')
    p.add_argument('--policies', nargs='+', type=B.resolve_config, choices=CONFIGS, default=['baseline', 'optimized', 'optimized_tree'])
    p.add_argument('--max-rows', type=int, default=None, help='Optional cap on number of episodes (for smoke tests).')
    p.add_argument('--controls', action=argparse.BooleanOptionalAction, default=None,
                   help='Run expert_25 and zero_50 simulator sanity controls (default: True for dev24/eval96).')
    p.add_argument('--margin', type=float, default=0.075, help='Quality gate non-inferiority margin (default 0.075).')
    p.add_argument('--bootstrap-resamples', type=int, default=10000)
    p.add_argument('--batch-size', type=int, default=1,
                   help='R: each --batch-policies config plays R episodes in lockstep, one batched planner '
                        'request of R roots per replan (default 1; > 1 needs --batch-policies).')
    p.add_argument('--batch-policies', nargs='+', type=B.resolve_config, choices=BATCH_CHOICES, default=[], metavar='CONFIG',
                   help='Configs evaluated as batched requests of R = --batch-size (a cuda_whole_graph config, '
                        'incl. the T06 _dual configs at an even R, or baseline_compiled_batched). Their records '
                        'have policy <config>@R<R> and are gated vs the first --policies entry.')
    p.add_argument('--output', type=Path, required=True)
    return p


def parse_args(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    if args.batch_size < 1:
        p.error(f'--batch-size must be >= 1, got {args.batch_size}')
    args.batch_policies = unique(args.batch_policies)
    if args.batch_size > 1 and not args.batch_policies:
        p.error('--batch-size > 1 needs --batch-policies (the --policies always run as single requests)')
    if args.batch_policies and not args.device.startswith('cuda'):
        p.error('--batch-policies need --device cuda')
    for config in args.batch_policies:
        parts = B.concurrent_parts(config)
        if parts > 0 and args.batch_size % parts != 0:
            p.error(f'{config} serves R requests as {parts} concurrent parts, so --batch-size must be a multiple '
                    f'of {parts}; got {args.batch_size}')
    return args


def main(argv=None):
    args = parse_args(argv)

    torch.set_num_threads(4 if args.device.startswith('cuda') else 2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    name, rows, seeds = SETS[args.set]
    if args.max_rows is not None:
        rows = rows[:args.max_rows]
    run_controls = args.controls if args.controls is not None else (args.set in ('dev24', 'eval96'))

    with np.load(M.asset(name)) as f:
        data = {k: f[k] for k in ('states', 'raw_actions')}

    controls = {}
    if run_controls:
        for kind in ('expert_25', 'zero_50'):
            crecs = [run_control(data, row, kind) for row in rows]
            controls[kind] = dict(successes=f"{sum(r['success'] for r in crecs)}/{len(crecs)}", records=crecs)
            print(f"Control {kind}: {controls[kind]['successes']}", flush=True)

    # Single-request policies: one planner request per replan. Wall time is recorded for information only.
    model, records = M.load_model(args.device), []
    wall_s = {}
    single_plans = {}
    for policy in args.policies:
        wall_s[policy] = 0.0
        single_plans[policy] = {}
    for row in rows:
        for seed in seeds:
            for policy in args.policies:
                start = time.perf_counter()
                records.append(episode(data, row, policy, model, seed, single_plans[policy]))
                wall_s[policy] += time.perf_counter() - start
                print(json.dumps(records[-1]), flush=True)

    # Batched policies: R episodes in lockstep per batched request.
    batch_info = {}
    padded = 0
    if args.batch_policies:
        cases = episode_cases(rows, seeds)
        # Each (config, R) runner compiles the same code object again, so raise Dynamo's recompile limit.
        with torch._dynamo.config.patch(recompile_limit=B.BATCH_SWEEP_RECOMPILE_LIMIT):
            for config in args.batch_policies:
                policy = batched_policy_name(config, args.batch_size)
                plans = {}
                start = time.perf_counter()
                batch_records, info = evaluate_batched(data, cases, config, model, args.batch_size, plans)
                wall_s[policy] = time.perf_counter() - start
                free_batch_runner(model, config, args.batch_size)
                # Compare replan-0 plans with the same config run as single requests, when that was run.
                twin = B.single_request_twin(config)
                info['replan0_vs_single'] = None
                if twin in single_plans:
                    info['replan0_vs_single'] = plan_agreement(single_plans[twin], plans, twin)
                info['wall_s'] = wall_s[policy]
                records.extend(batch_records)
                batch_info[policy] = info
                padded = info['padded_cases']

    ref_policy = args.policies[0]
    summary, gates = {}, {}
    for policy in list(args.policies) + list(batch_info):
        rs = [r for r in records if r['policy'] == policy]
        gate = S.quality_gate(records, ref_policy, policy, margin=args.margin,
                              resamples=args.bootstrap_resamples)
        gates[policy] = gate
        summary[policy] = dict(
            successes=f"{gate['variant_successes']}/{gate['paired_cases']}",
            rate=round(gate['variant_rate'], 4),
            diff_vs_ref=round(gate['difference'], 4),
            ci_95=[round(x, 4) for x in gate['ci_95']],
            gate_passed=gate['passed'],
            gained=gate['gained'],
            lost=gate['lost'],
            mcnemar_p=round(gate['mcnemar_p'], 4),
            median_position_error=statistics.median(r['position_error'] for r in rs),
            median_angle_error=statistics.median(r['angle_error'] for r in rs),
            wall_s=round(wall_s[policy], 2),
        )
    print(json.dumps(summary, indent=2))
    for policy, info in batch_info.items():
        line = f"{policy}: {info['groups']} groups of R={info['batch_size']}, {info['padded_cases']} padded"
        check = info['replan0_vs_single']
        if check is not None:
            line += (f"; replan-0 plans differing from {check['single_policy']}: "
                     f"{check['differing_cases']}/{check['cases']} (max |diff| {check['max_abs_diff']:.2e})")
        print(line, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        set=args.set,
        episodes=len(rows),
        seeds=list(seeds),
        device=args.device,
        torch=torch.__version__,
        reference_policy=ref_policy,
        margin=args.margin,
        batch_size=args.batch_size,
        batch_policies=batch_info,
        padded_cases=padded,
        controls={k: v['successes'] for k, v in controls.items()},
        summary=summary,
        gates=gates,
        records=records,
    ), indent=2) + '\n')


if __name__ == '__main__':
    main()
