"""Tests for the batched closed-loop quality evaluation (evaluate.py --batch-size R --batch-policies ...).

CPU only. Fake simulators, a fake single-request planner and a fake batched runner stand in for the real ones.
The tests check case grouping and padding, the seed of every batched request, that each episode's commands reach
its own simulator, the record fields and '<config>@R<R>' policy names, the quality gate of a batched policy, the
replan-0 agreement check, the argument checks, and that the R = 1 path gives the same records as before.

Run: cd lewm && python -m unittest test_eval_batched -v
"""
import evaluate as E  # first: evaluate imports the simulator adapter before torch

import contextlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch
import benchmark as B
import model as M
import stats as S
from vendor.encoder import preprocess

CONFIG = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4'
DUAL_CONFIG = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4_dual'
DUAL_BASE = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4'
SUCCESS_LEVEL = 0.4  # a raw command with x above this "reaches the goal" in the fake simulator
RECORD_FIELDS = ('row', 'seed', 'policy', 'success', 'first_success', 'position_error', 'angle_error')
OLD_REPORT_KEYS = ('set', 'episodes', 'seeds', 'device', 'torch', 'reference_policy', 'margin', 'controls',
                   'summary', 'gates', 'records')
OLD_SUMMARY_KEYS = ('successes', 'rate', 'diff_vs_ref', 'ci_95', 'gate_passed', 'gained', 'lost', 'mcnemar_p',
                    'median_position_error', 'median_angle_error')


def fake_model():
    """Stands in for the model: only parameters() -> one 'cpu' device is used (the L2 policy is a no-op)."""
    param = types.SimpleNamespace(device='cpu')
    return types.SimpleNamespace(parameters=lambda: iter([param]))


def image_of(state):
    """A small uint8 RGB image that changes with the state (so the plans depend on the observation)."""
    value = int(abs(state[0] * 13 + state[1] * 7 + state[2] * 3)) % 256
    image = np.full((8, 8, 3), value, dtype=np.uint8)
    image[:, :4, 0] = (value * 3) % 256
    return image


class FakeSim:
    """Stands in for the PushT simulator: the commands move a 7-D state, the images show the state."""

    def __init__(self, log):
        self.state = None
        self.goal = None
        self.reset_args = None
        self.commands = []
        self.closed = False
        log.append(self)

    def reset(self, start, goal, seed):
        self.reset_args = (np.array(start), np.array(goal), seed)
        self.state = np.array(start, dtype=np.float64)
        self.goal = np.array(goal, dtype=np.float64)
        return self.obs(), {'goal': image_of(self.goal)}

    def step(self, action):
        self.commands.append(np.array(action))
        self.state[:2] += 0.5 * action
        self.state[4] += 0.1 * float(action[0])
        success = bool(action[0] > SUCCESS_LEVEL)
        return self.obs(), 0.0, success, False, {}

    def obs(self):
        return {'pixels': image_of(self.state), 'state': self.state.copy()}

    def close(self):
        self.closed = True


def fake_plan(pixels, goal, seed, config):
    """Normalized actions [5, 10] from one request's images, its seed and the config (deterministic)."""
    gen = torch.Generator().manual_seed(int(seed))
    actions = torch.randn(5, 10, generator=gen)
    actions += 0.2 * float(pixels.mean()) - 0.1 * float(goal.mean())
    if config != 'baseline':
        actions += 0.15
    return actions


def fake_run(model, pair, seed, name):
    """Stands in for benchmark.run (one single request)."""
    pixels, goal = pair
    assert tuple(pixels.shape) == (1, 1, 3, 224, 224)
    assert tuple(goal.shape) == (1, 1, 3, 224, 224)
    return {'actions': fake_plan(pixels, goal, seed, name)[None]}


class FakeBatchRunner:
    """Stands in for a batched runner: root i is planned exactly as a single request of (images i, seeds[i]).

    perturb: added to every root but root 0 (to make batched plans differ from the single-request ones).
    """

    def __init__(self, config, batch_size, calls, perturb):
        self.config = config
        self.batch_size = batch_size
        self.calls = calls
        self.perturb = perturb

    def request(self, pixels, goal, seeds):
        r = self.batch_size
        assert tuple(pixels.shape) == (r, 1, 3, 224, 224)
        assert tuple(goal.shape) == (r, 1, 3, 224, 224)
        assert len(seeds) == r
        self.calls.append(dict(config=self.config, pixels=pixels.clone(), goal=goal.clone(), seeds=list(seeds)))
        plans = []
        for i in range(r):
            plans.append(fake_plan(pixels[i:i + 1], goal[i:i + 1], seeds[i], self.config))
        actions = torch.stack(plans)
        actions[1:] += self.perturb
        return {'actions': actions}


class Fakes:
    """Patches the simulator, the planners and the model loader. Logs every simulator and batched request."""

    def __init__(self, perturb=0.0, allow_batched=True):
        self.sims = []
        self.calls = []
        self.runner_builds = []
        self.perturb = perturb
        self.allow_batched = allow_batched
        self.model = fake_model()
        self.stack = None

    def make_sim(self):
        return FakeSim(self.sims)

    def get_batch_runner(self, model, name, batch_size):
        if not self.allow_batched:
            raise AssertionError('the single-request path must not build a batched runner')
        self.runner_builds.append((name, batch_size))
        return FakeBatchRunner(name, batch_size, self.calls, self.perturb)

    def __enter__(self):
        self.stack = contextlib.ExitStack()
        self.stack.enter_context(mock.patch.object(E, 'create_simulator', self.make_sim))
        self.stack.enter_context(mock.patch.object(E, 'run', fake_run))
        self.stack.enter_context(mock.patch.object(B, 'get_batch_runner', self.get_batch_runner))
        self.stack.enter_context(mock.patch.object(M, 'load_model', lambda device: self.model))
        return self

    def __exit__(self, *exc):
        self.stack.close()
        return False


def synthetic_data(rows=6):
    rng = np.random.default_rng(7)
    states = rng.uniform(50.0, 400.0, size=(rows, 26, 7)).astype(np.float32)
    states[:, :, 4] = rng.uniform(0.0, 6.0, size=(rows, 26))
    return {'states': states, 'raw_actions': np.zeros((rows, 25, 2), dtype=np.float32)}


def strip_batch_fields(record):
    out = {}
    for key in RECORD_FIELDS:
        if key != 'policy':
            out[key] = record[key]
    return out


def legacy_episode(sim, data, row, policy, model, seed):
    """Copy of evaluate._episode before the batched setting (the R = 1 reference), with fake_run as the planner."""
    start, goal = data['states'][row, 0], data['states'][row, 25]
    norm = json.loads((M.ASSETS / 'normalization.json').read_text())
    scale, offset = np.array(norm['scale']), np.array(norm['mean'])
    obs, info = sim.reset(start, goal, 42)
    goal_image, hits, commands = np.asarray(info['goal']).copy(), [], 0
    for replan in range(2):
        pair = preprocess(obs['pixels'][None]).unsqueeze(1), preprocess(goal_image[None]).unsqueeze(1)
        plan = fake_run(model, pair, seed + replan, policy)
        raw = plan['actions'][0].reshape(25, 2).numpy().copy()
        raw *= scale
        raw += offset
        for action in raw:
            obs, _, success, truncated, _ = sim.step(action)
            assert not truncated and np.isfinite(obs['state']).all()
            commands += 1
            if success:
                hits.append(commands)
    final = np.asarray(obs['state'])
    angle = abs(float(final[4] - goal[4]))
    return dict(row=row, seed=seed, policy=policy, success=bool(hits), first_success=hits[0] if hits else None,
                position_error=float(np.linalg.norm(final[:4] - goal[:4])), angle_error=min(angle, 2 * np.pi - angle))


def run_main(argv):
    """evaluate.main(argv) with its stdout captured. Returns the written report."""
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / 'eval.json'
        with contextlib.redirect_stdout(io.StringIO()):
            E.main(list(argv) + ['--output', str(output)])
        return json.loads(output.read_text())


def parse_fails(argv):
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            E.parse_args(list(argv) + ['--output', 'unused.json'])
        except SystemExit:
            return True
    return False


class GroupingTest(unittest.TestCase):

    def test_cases_follow_the_single_request_order(self):
        cases = E.episode_cases((2, 5), (101, 103))
        self.assertEqual(cases, [(2, 101), (2, 103), (5, 101), (5, 103)])

    def test_groups_are_consecutive_and_the_last_one_is_padded(self):
        cases = []
        for i in range(10):
            cases.append((i, 40 + i))
        groups, padded = E.batch_groups(cases, 4)
        self.assertEqual(padded, 2)
        self.assertEqual(len(groups), 3)
        self.assertEqual(groups[0], (cases[0:4], 4))
        self.assertEqual(groups[1], (cases[4:8], 4))
        self.assertEqual(groups[2], ([cases[8], cases[9], cases[9], cases[9]], 2))

    def test_no_padding_when_the_count_is_a_multiple(self):
        cases = E.episode_cases(tuple(range(96)), (42, 43, 44))
        groups, padded = E.batch_groups(cases, 16)
        self.assertEqual((len(groups), padded), (18, 0))
        flat = []
        for group, real in groups:
            self.assertEqual(real, 16)
            flat.extend(group)
        self.assertEqual(flat, cases)
        groups, padded = E.batch_groups(cases[:5], 1)
        self.assertEqual((len(groups), padded), (5, 0))

    def test_policy_name(self):
        self.assertEqual(E.batched_policy_name(CONFIG, 16), CONFIG + '@R16')

    def test_batch_choices(self):
        self.assertIn(CONFIG, E.BATCH_CHOICES)
        self.assertIn(DUAL_CONFIG, E.BATCH_CHOICES)
        self.assertIn(B.BATCHED_BASELINE, E.BATCH_CHOICES)
        self.assertNotIn('baseline', E.BATCH_CHOICES)
        self.assertNotIn('optimized_tree', E.BATCH_CHOICES)


class BatchedEpisodesTest(unittest.TestCase):
    """evaluate_batched on 5 synthetic cases at R = 2: 3 groups, the last one padded with 1 copy."""

    def setUp(self):
        self.data = synthetic_data()
        self.cases = [(0, 42), (0, 43), (3, 42), (3, 43), (5, 44)]

    def run_batched(self, r=2, perturb=0.0):
        fakes = Fakes(perturb=perturb)
        plans = {}
        with fakes, contextlib.redirect_stdout(io.StringIO()):
            records, info = E.evaluate_batched(self.data, self.cases, CONFIG, fakes.model, r, plans)
        return fakes, records, info, plans

    def single_records(self, config):
        """Single-request episodes of every case (E.episode with fake_run) and their simulators."""
        fakes = Fakes(allow_batched=False)
        records = []
        with fakes:
            for row, seed in self.cases:
                records.append(E.episode(self.data, row, config, fakes.model, seed))
        return records, fakes.sims

    def test_one_runner_and_one_request_per_group_and_replan(self):
        fakes, _, info, _ = self.run_batched()
        self.assertEqual(fakes.runner_builds, [(CONFIG, 2)])
        self.assertEqual(len(fakes.calls), 6)
        self.assertEqual(info, dict(config=CONFIG, batch_size=2, cases=5, groups=3, requests=6, padded_cases=1))

    def test_seeds_are_case_seed_plus_replan(self):
        fakes, _, _, _ = self.run_batched()
        expected = []
        groups = [[(0, 42), (0, 43)], [(3, 42), (3, 43)], [(5, 44), (5, 44)]]
        for group in groups:
            for replan in (0, 1):
                seeds = []
                for _, seed in group:
                    seeds.append(seed + replan)
                expected.append(seeds)
        got = []
        for call in fakes.calls:
            got.append(call['seeds'])
        self.assertEqual(got, expected)

    def test_images_are_each_episode_s_own_preprocessed_images(self):
        fakes, _, _, _ = self.run_batched()
        # Replan 0 of group 1 = the reset images of cases (3, 42) and (3, 43) (row 3, same start for both).
        call = fakes.calls[2]
        sim = FakeSim([])
        obs, info = sim.reset(self.data['states'][3, 0], self.data['states'][3, 25], 42)
        pixels = preprocess(obs['pixels'][None]).unsqueeze(1)
        goal = preprocess(info['goal'][None]).unsqueeze(1)
        for i in range(2):
            self.assertTrue(torch.equal(call['pixels'][i:i + 1], pixels))
            self.assertTrue(torch.equal(call['goal'][i:i + 1], goal))

    def test_each_episode_runs_its_own_commands_in_its_own_simulator(self):
        fakes, records, _, _ = self.run_batched()
        single, single_sims = self.single_records(CONFIG)
        # 3 groups x 2 simulators (the padded copy gets its own simulator too), all closed.
        self.assertEqual(len(fakes.sims), 6)
        for sim in fakes.sims:
            self.assertTrue(sim.closed)
            self.assertEqual(len(sim.commands), 50)
            self.assertEqual(sim.reset_args[2], 42)
        # Simulator j of the batched run played case j: the same reset and the same 50 commands as the
        # single-request episode of that case.
        for j in range(5):
            batched_sim = fakes.sims[j]
            single_sim = single_sims[j]
            np.testing.assert_array_equal(batched_sim.reset_args[0], single_sim.reset_args[0])
            np.testing.assert_array_equal(batched_sim.reset_args[1], single_sim.reset_args[1])
            np.testing.assert_array_equal(np.stack(batched_sim.commands), np.stack(single_sim.commands))
        # The padded copy replays the last case.
        np.testing.assert_array_equal(np.stack(fakes.sims[5].commands), np.stack(single_sims[4].commands))
        # Same results as the single-request episodes of the same config.
        for got, want in zip(records, single):
            self.assertEqual(strip_batch_fields(got), strip_batch_fields(want))

    def test_records_fields_and_policy_name(self):
        _, records, _, plans = self.run_batched()
        self.assertEqual(len(records), 5)  # the padded copy makes no record
        positions = []
        for record in records:
            self.assertEqual(record['policy'], CONFIG + '@R2')
            self.assertEqual(record['batch_size'], 2)
            for key in RECORD_FIELDS:
                self.assertIn(key, record)
            positions.append((record['row'], record['seed'], record['batch_index'], record['batch_slot']))
        self.assertEqual(positions, [(0, 42, 0, 0), (0, 43, 0, 1), (3, 42, 1, 0), (3, 43, 1, 1), (5, 44, 2, 0)])
        self.assertEqual(sorted(plans), sorted(self.cases))
        json.dumps(records)  # JSON-safe

    def test_r1_batched_policy(self):
        fakes, records, info, _ = self.run_batched(r=1)
        self.assertEqual((info['groups'], info['padded_cases'], info['requests']), (5, 0, 10))
        for call in fakes.calls:
            self.assertEqual(len(call['seeds']), 1)
        single, _ = self.single_records(CONFIG)
        for got, want in zip(records, single):
            self.assertEqual(got['policy'], CONFIG + '@R1')
            self.assertEqual(strip_batch_fields(got), strip_batch_fields(want))

    def test_simulators_are_closed_when_a_request_fails(self):
        fakes = Fakes()

        def broken_runner(model, name, batch_size):
            runner = FakeBatchRunner(name, batch_size, fakes.calls, 0.0)
            runner.request = mock.Mock(side_effect=RuntimeError('boom'))
            return runner

        with fakes, mock.patch.object(B, 'get_batch_runner', broken_runner):
            with self.assertRaises(RuntimeError):
                E.evaluate_batched(self.data, self.cases, CONFIG, fakes.model, 2)
        self.assertEqual(len(fakes.sims), 2)
        for sim in fakes.sims:
            self.assertTrue(sim.closed)


class PlanAgreementTest(unittest.TestCase):

    def test_counts_cases_above_the_tolerance(self):
        base = torch.zeros(5, 10)
        single = {(0, 1): base, (0, 2): base, (1, 1): base}
        batched = {(0, 1): base + 1e-5, (0, 2): base + 2e-5, (1, 1): base.clone(), (9, 9): base + 1.0}
        check = E.plan_agreement(single, batched, 'cfg')
        self.assertEqual(check['single_policy'], 'cfg')
        self.assertEqual(check['cases'], 3)  # (9, 9) has no single-request plan
        self.assertEqual(check['differing_cases'], 1)  # exactly 1e-5 is not "more than 1e-5"
        self.assertAlmostEqual(check['fraction_differing'], 1 / 3)
        self.assertAlmostEqual(check['max_abs_diff'], 2e-5, places=9)
        self.assertEqual(check['tolerance'], 1e-5)

    def test_none_without_shared_cases(self):
        self.assertIsNone(E.plan_agreement({}, {(0, 1): torch.zeros(5, 10)}, 'cfg'))


class MainBatchedTest(unittest.TestCase):
    """evaluate.main with a batched policy: dev set, 3 rows x 2 seeds = 6 cases, R = 4 (2 groups, 2 padded)."""

    ARGS = ['--device', 'cuda', '--set', 'dev', '--max-rows', '3', '--bootstrap-resamples', '200']

    def test_batched_policy_is_gated_like_a_single_one(self):
        fakes = Fakes()
        with fakes:
            report = run_main(self.ARGS + ['--policies', 'baseline', CONFIG, '--batch-size', '4',
                                           '--batch-policies', CONFIG])
        name = CONFIG + '@R4'
        for key in OLD_REPORT_KEYS:
            self.assertIn(key, report)
        self.assertEqual(report['batch_size'], 4)
        self.assertEqual(report['padded_cases'], 2)
        self.assertEqual(list(report['batch_policies']), [name])
        info = report['batch_policies'][name]
        self.assertEqual((info['config'], info['groups'], info['requests'], info['cases']), (CONFIG, 2, 4, 6))
        self.assertGreaterEqual(info['wall_s'], 0.0)
        self.assertEqual(fakes.runner_builds, [(CONFIG, 4)])

        records = report['records']
        batched = [r for r in records if r['policy'] == name]
        single = [r for r in records if r['policy'] == CONFIG]
        self.assertEqual(len(batched), 6)
        self.assertEqual(len(records), 18)
        # The fake batched runner plans like the fake single planner, so the episodes are identical.
        for got, want in zip(batched, single):
            self.assertEqual(strip_batch_fields(got), strip_batch_fields(want))
        check = info['replan0_vs_single']
        self.assertEqual((check['single_policy'], check['cases'], check['differing_cases']), (CONFIG, 6, 0))

        # The gate of the batched policy = stats.quality_gate over the records, vs the reference policy.
        self.assertEqual(report['reference_policy'], 'baseline')
        want = S.quality_gate(records, 'baseline', name, margin=0.075, resamples=200)
        self.assertEqual(report['gates'][name], want)
        summary = report['summary'][name]
        for key in OLD_SUMMARY_KEYS:
            self.assertIn(key, summary)
        self.assertIn('wall_s', summary)
        self.assertEqual(summary['successes'], f"{want['variant_successes']}/6")
        self.assertEqual(summary['gate_passed'], want['passed'])
        self.assertEqual(summary['successes'], report['summary'][CONFIG]['successes'])
        # Some successes and some failures, so the gate is not trivial.
        self.assertTrue(0 < want['variant_successes'] < 6 or 0 < want['reference_successes'] < 6)

    def test_agreement_counts_batching_differences(self):
        # Every root but root 0 of each request is perturbed. Group 0 = cases 0-3 (slots 1-3 perturbed), group 1 =
        # cases 4, 5 + 2 padded copies (slot 1 = case 5 perturbed), so 4 of the 6 cases differ.
        fakes = Fakes(perturb=1e-3)
        with fakes:
            report = run_main(self.ARGS + ['--policies', 'baseline', CONFIG, '--batch-size', '4',
                                           '--batch-policies', CONFIG])
        check = report['batch_policies'][CONFIG + '@R4']['replan0_vs_single']
        self.assertEqual((check['cases'], check['differing_cases']), (6, 4))
        self.assertAlmostEqual(check['fraction_differing'], 4 / 6)
        self.assertAlmostEqual(check['max_abs_diff'], 1e-3, places=6)

    def test_agreement_skipped_without_the_single_config(self):
        with Fakes():
            report = run_main(self.ARGS + ['--policies', 'baseline', '--batch-size', '2',
                                           '--batch-policies', CONFIG])
        self.assertIsNone(report['batch_policies'][CONFIG + '@R2']['replan0_vs_single'])
        self.assertIn(CONFIG + '@R2', report['gates'])

    def test_dual_config_is_compared_with_its_base(self):
        fakes = Fakes()
        with fakes:
            report = run_main(self.ARGS + ['--policies', 'baseline', DUAL_BASE, '--batch-size', '2',
                                           '--batch-policies', DUAL_CONFIG, CONFIG])
        self.assertEqual(fakes.runner_builds, [(DUAL_CONFIG, 2), (CONFIG, 2)])
        self.assertEqual(list(report['batch_policies']), [DUAL_CONFIG + '@R2', CONFIG + '@R2'])
        self.assertEqual(report['padded_cases'], 0)
        check = report['batch_policies'][DUAL_CONFIG + '@R2']['replan0_vs_single']
        self.assertEqual(check['single_policy'], DUAL_BASE)
        self.assertIsNone(report['batch_policies'][CONFIG + '@R2']['replan0_vs_single'])
        for name in ('baseline', DUAL_BASE, DUAL_CONFIG + '@R2', CONFIG + '@R2'):
            self.assertIn(name, report['summary'])
            self.assertIn(name, report['gates'])


class MainSingleRequestTest(unittest.TestCase):
    """R = 1 without --batch-policies: the same records, order and gate as the original loop."""

    def test_r1_path_unchanged(self):
        argv = ['--device', 'cpu', '--set', 'dev', '--max-rows', '2', '--policies', 'baseline', 'optimized',
                '--bootstrap-resamples', '200']
        fakes = Fakes(allow_batched=False)
        with fakes:
            report = run_main(argv)
        self.assertEqual(fakes.calls, [])

        name, rows, seeds = E.SETS['dev']
        with np.load(M.asset(name)) as f:
            data = {'states': f['states']}
        want = []
        for row in rows[:2]:
            for seed in seeds:
                for policy in ('baseline', 'optimized'):
                    want.append(legacy_episode(FakeSim([]), data, row, policy, None, seed))
        self.assertEqual(report['records'], want)

        expected_keys = set(OLD_REPORT_KEYS) | {'batch_size', 'batch_policies', 'padded_cases'}
        self.assertEqual(set(report), expected_keys)
        self.assertEqual((report['batch_size'], report['batch_policies'], report['padded_cases']), (1, {}, 0))
        self.assertEqual(report['controls'], {})
        self.assertEqual(list(report['summary']), ['baseline', 'optimized'])
        gate = S.quality_gate(want, 'baseline', 'optimized', margin=0.075, resamples=200)
        self.assertEqual(report['gates']['optimized'], gate)
        summary = report['summary']['optimized']
        self.assertEqual(summary['successes'], f"{gate['variant_successes']}/{gate['paired_cases']}")
        self.assertEqual(summary['diff_vs_ref'], round(gate['difference'], 4))
        self.assertEqual(summary['ci_95'], [round(x, 4) for x in gate['ci_95']])


class ArgumentTest(unittest.TestCase):

    def test_defaults(self):
        args = E.parse_args(['--output', 'x.json'])
        self.assertEqual(args.batch_size, 1)
        self.assertEqual(args.batch_policies, [])

    def test_bad_arguments(self):
        self.assertTrue(parse_fails(['--batch-size', '0']))
        self.assertTrue(parse_fails(['--batch-size', '4']))  # no --batch-policies
        self.assertTrue(parse_fails(['--device', 'cpu', '--batch-size', '4', '--batch-policies', CONFIG]))
        self.assertTrue(parse_fails(['--device', 'cuda', '--batch-size', '3', '--batch-policies', DUAL_CONFIG]))
        self.assertTrue(parse_fails(['--device', 'cuda', '--batch-size', '4', '--batch-policies', 'baseline']))

    def test_good_arguments(self):
        args = E.parse_args(['--device', 'cuda', '--batch-size', '16', '--batch-policies', DUAL_CONFIG, CONFIG,
                             CONFIG, '--output', 'x.json'])
        self.assertEqual(args.batch_size, 16)
        self.assertEqual(args.batch_policies, [DUAL_CONFIG, CONFIG])  # repeats removed


if __name__ == '__main__':
    unittest.main()
