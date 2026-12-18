"""T29 tests: other root-group sizes on T27 (configs only, CPU).

T27 runs depth 3 unchunked and depth 4 in groups of 4. LT24 showed that chunking depths 2-3 does not help, so both
T29 configs keep them unchunked:
  - '..._p27r1_cd4g2' = T27 + wide_chunk_roots=2 (depth 4 in groups of 2 roots = 840 rows);
  - '..._p27r1_cd4_d1g16' = T27 with chunk_roots_by_depth=((1, 16), (4, 4)) (depth 1 in two halves at R = 32).
Only GEMM M changes, so the result is exact. The tests check the registry, the option checks, that rollouts at
R = 8, 16 and 32 equal T27 bitwise, the group steps of each config, and profile_request's stage chain.

Run: cd lewm && python -m unittest test_t29_configs -v
"""
import evaluate as E  # first: evaluate imports the simulator adapter before torch

import unittest

import torch

import benchmark as B
import fast_rollout as FR
import l2_policy as L2P
import model as M
import profile_request as P
import throughput as T
from cuda_planner import WholeSearchCUDAGraph
from test_t19_merge import tree_inputs
from test_t28_depth_groups import expected_groups, rollout_options, spy_chunk_calls

T19 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa'
T24 = T19 + '_p27r1'
T27 = T24 + '_cd4'
CD4G2 = T24 + '_cd4g2'
D1G16 = T27 + '_d1g16'
DROPPED = ('wide_chunk_roots', 'wide_chunk_min_depth')
D1G16_PAIRS = ((1, 16), (4, 4))
# config name -> (base config, extra options, dropped options)
EXPECTED_T29 = {
    CD4G2: (T27, dict(wide_chunk_roots=2, wide_chunk_min_depth=4), ()),
    D1G16: (T27, dict(chunk_roots_by_depth=D1G16_PAIRS), DROPPED),
}
# _d1g16: {R: the group size of depths 0-4 (0 = all R roots)}
D1G16_ROOTS = {
    1: [0, 0, 0, 0, 0],
    2: [0, 0, 0, 0, 0],
    4: [0, 0, 0, 0, 0],
    8: [0, 0, 0, 0, 4],
    16: [0, 0, 0, 0, 4],
    32: [0, 16, 0, 0, 4],
}
CUT = ('cublaslt', 'cutlass')
CPU = torch.device('cpu')
T27_OPTIONS = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True, wide_chunk_roots=4, wide_chunk_min_depth=4, gemm_backends=CUT, graph_encoder=True,
                   d0_shortcut=True, flat_mod_gather=True, kv_slots=True, splitk_fuse='lt', narrow_gemm='simt',
                   fuse_partials=True, side_norm=True, d2_three_part=True, narrow_rows=192, encoder_fast=True,
                   merged_stream=True, narrow_async=True, window_ahead=True, l2_persist0=27, l2_persist0_max_r=1)


def group_depths_of(name, r):
    """The depth of every group step `name` should run at batch size r, in order."""
    depths = []
    if name == CD4G2:
        if r > 2:
            depths += [4] * (r // 2)
        return depths
    roots = FR.depth_chunk_roots(D1G16_PAIRS, r, 5)
    for depth, g in enumerate(roots):
        if g > 0:
            depths += [depth] * (r // g)
    return depths


# --------------------------------------------------------------------------------------------------
# Registry and runner options
# --------------------------------------------------------------------------------------------------

class T29ConfigTest(unittest.TestCase):
    def test_table(self):
        self.assertEqual(B.T29_BASE, T27)
        self.assertEqual(B.T29_CONFIGS, EXPECTED_T29)
        for name, (base, extra, dropped) in EXPECTED_T29.items():
            with self.subTest(name=name):
                self.assertIn(base, B.T27_CONFIGS)
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                expected = dict(B.RUNNER_OPTIONS[base])
                for key in dropped:
                    del expected[key]
                expected.update(extra)
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)

    def test_options_written_out(self):
        self.assertEqual(B.RUNNER_OPTIONS[T27], T27_OPTIONS)  # the base is unchanged
        self.assertEqual(B.RUNNER_OPTIONS[CD4G2], dict(T27_OPTIONS, wide_chunk_roots=2))
        d1g16 = dict(T27_OPTIONS)
        del d1g16['wide_chunk_roots']
        del d1g16['wide_chunk_min_depth']
        d1g16['chunk_roots_by_depth'] = D1G16_PAIRS
        self.assertEqual(B.RUNNER_OPTIONS[D1G16], d1g16)

    def test_only_the_chunk_options_change(self):
        """Apart from the chunk options, every option is T27's (same keys, same values)."""
        chunk_keys = {'wide_chunk_roots', 'wide_chunk_min_depth', 'chunk_roots_by_depth'}
        base = B.RUNNER_OPTIONS[T27]
        for name in EXPECTED_T29:
            options = B.RUNNER_OPTIONS[name]
            with self.subTest(name=name):
                self.assertEqual(set(options) - chunk_keys, set(base) - chunk_keys)
                for key in set(base) - chunk_keys:
                    self.assertEqual(options[key], base[key], key)
        self.assertNotIn('chunk_roots_by_depth', B.RUNNER_OPTIONS[CD4G2])
        self.assertNotIn('wide_chunk_roots', B.RUNNER_OPTIONS[D1G16])
        self.assertNotIn('wide_chunk_min_depth', B.RUNNER_OPTIONS[D1G16])

    def test_budget_is_t24s(self):
        """The R = 1 persisting budget of the base is kept (27 MiB at R = 1, none above)."""
        for name in EXPECTED_T29:
            self.assertEqual(L2P.config_max_r(name, B.RUNNER_OPTIONS), 1)
            for r in (1, 2, 8, 16, 32):
                with self.subTest(name=name, r=r):
                    self.assertEqual(L2P.config_budget_at(name, B.RUNNER_OPTIONS, r),
                                     L2P.config_budget_at(T27, B.RUNNER_OPTIONS, r))


    def test_names_are_accepted_everywhere(self):
        names = list(EXPECTED_T29)
        for name in names:
            with self.subTest(name=name):
                self.assertIn(name, B.CONFIGS)
                self.assertNotIn(name, B.DEFAULT_CUDA_CONFIGS)
                self.assertTrue(B.uses_graph_encoder(name))
                self.assertEqual(B.concurrent_parts(name), 0)
                self.assertEqual(B.config_layout(name), 'late')
                self.assertEqual(B.single_request_twin(name), name)
                self.assertEqual(B.batch_sweep_configs([name]), [name])
                self.assertEqual(T.check_layout(name), 'late')
                self.assertIn(name, T.sweep_choices())
                self.assertIn(name, E.BATCH_CHOICES)
                self.assertEqual(P.config_kind(name), 'cuda_whole_graph')
                self.assertEqual(P.stage_names_for(name), P.GRAPH_ENCODER_STAGES)
        args = T.parse_args(['--output', 'out/tp.json', '--configs'] + names + ['--reference', T27])
        self.assertEqual(args.configs, names)
        args = E.parse_args(['--device', 'cuda', '--policies', T27, '--batch-size', '8', '--batch-policies'] + names
                            + ['--output', 'unused.json'])
        self.assertEqual(args.batch_policies, names)
        args = P.build_parser().parse_args(['--output-dir', 'unused', '--configs'] + names)
        self.assertEqual(args.configs, names)


class OptionCheckTest(unittest.TestCase):
    def test_fast_rollout_checks_accept(self):
        o = B.RUNNER_OPTIONS[CD4G2]
        FR.check_chunk_options(o['wide_chunk_roots'], o['wide_chunk_min_depth'], o['hoist_conditioning'],
                               'native', 'native', False, False)
        FR.check_chunk_roots_by_depth(None, o['wide_chunk_roots'], o['hoist_conditioning'])
        o = B.RUNNER_OPTIONS[D1G16]
        FR.check_chunk_roots_by_depth(o['chunk_roots_by_depth'], 0, o['hoist_conditioning'])
        FR.check_chunk_options(0, 3, o['hoist_conditioning'])
        for name in EXPECTED_T29:
            o = B.RUNNER_OPTIONS[name]
            with self.subTest(name=name):
                FR.check_window_ahead_options(o['window_ahead'], o['hoist_conditioning'], o['d0_shortcut'],
                                              o['kv_slots'], o['d2_three_part'], o['attn_impl'], 'native', False,
                                              False, False)
                FR.check_l2_discard_options(None, o['merged_stream'], o['window_ahead'])

    def test_d1g16_depth_roots(self):
        for r, roots in D1G16_ROOTS.items():
            with self.subTest(r=r):
                self.assertEqual(FR.depth_chunk_roots(D1G16_PAIRS, r, 5), roots)

    def test_runner_constructor(self):
        """Every option check of the runner passes at R = 1, 2, 4, 8, 16, 32; the runner keeps the chunk options."""
        for r in (1, 2, 4, 8, 16, 32):
            with self.subTest(name=CD4G2, r=r):
                runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **B.RUNNER_OPTIONS[CD4G2])
                self.assertEqual((runner.wide_chunk_roots, runner.wide_chunk_min_depth), (2, 4))
                self.assertIsNone(runner.chunk_roots_by_depth)
                self.assertTrue(runner.window_ahead)
                self.assertTrue(runner.merged_stream)
                self.assertEqual(runner.rollout_impl, 'fast')
                self.assertEqual(runner.l2_persist0, 27 if r == 1 else 0)
            with self.subTest(name=D1G16, r=r):
                runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **B.RUNNER_OPTIONS[D1G16])
                self.assertEqual(runner.chunk_roots_by_depth, D1G16_PAIRS)
                self.assertEqual(runner.wide_chunk_roots, 0)
                self.assertTrue(runner.window_ahead)
                self.assertTrue(runner.merged_stream)
                self.assertEqual(runner.rollout_impl, 'fast')
                self.assertEqual(runner.l2_persist0, 27 if r == 1 else 0)

    def test_g_must_divide_r(self):
        """g = 2 must divide R once R > 2; _d1g16's g = 16 must divide R once R > 16."""
        cases = ((CD4G2, 3), (CD4G2, 7), (D1G16, 24), (D1G16, 20))
        for name, r in cases:
            with self.subTest(name=name, r=r):
                with self.assertRaisesRegex(ValueError, 'must divide the batch size'):
                    WholeSearchCUDAGraph(None, layout='late', batch_size=r, **B.RUNNER_OPTIONS[name])


# --------------------------------------------------------------------------------------------------
# CPU rollouts
# --------------------------------------------------------------------------------------------------

class RolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def rollout(self, z, actions, name):
        return FR.rollout_fast(self.model, z, actions, 'late', **rollout_options(name))

    @torch.inference_mode()
    def test_equal_t27(self):
        """Both configs vs T27 at R = 8 and 16 (_d1g16 is T27 there) and R = 32 (_d1g16 chunks depth 1 in two
        halves): within 1e-5 and bitwise (only GEMM M changes)."""
        for r in (8, 16, 32):
            z, actions = tree_inputs(r, 2900 + r)
            ref = self.rollout(z, actions, T27)
            for name in EXPECTED_T29:
                with self.subTest(r=r, name=name):
                    out = self.rollout(z, actions, name)
                    self.assertEqual(tuple(out.shape), (r, 300, 192))
                    self.assertTrue(torch.isfinite(out).all())
                    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
                    self.assertTrue(torch.equal(out, ref))

    @torch.inference_mode()
    def test_group_steps(self):
        """The group steps (depth, rows) of each config: _cd4g2 runs depth 4 in R / 2 groups; _d1g16 runs depth 4 in
        R / 4 groups and depth 1 in 2 groups at R = 32 only (480 rows each)."""
        for r in (8, 32):
            z, actions = tree_inputs(r, 2910 + r)
            for name in EXPECTED_T29:
                _, outer, groups = spy_chunk_calls(lambda: self.rollout(z, actions, name))
                with self.subTest(r=r, name=name):
                    self.assertEqual(len(outer), 5)
                    self.assertEqual([depth for depth, _ in groups], group_depths_of(name, r))
                    self.assertEqual(groups, expected_groups(outer, r))
        z, actions = tree_inputs(32, 2920)
        _, _, groups = spy_chunk_calls(lambda: self.rollout(z, actions, D1G16))
        depth1_rows = []
        for depth, rows in groups:
            if depth == 1:
                depth1_rows.append(rows)
        self.assertEqual(depth1_rows, [16 * 30, 16 * 30])


class StagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def timed_kwargs(self, name, r):
        """The timed make_stage_fns keyword arguments profile_round_stages passes for `name` (nothing runs)."""
        from test_profile_nested import timed_stage_call
        _, kwargs = timed_stage_call(name, r)
        return kwargs

    def test_profile_request_passes_the_chunk_options(self):
        kwargs = self.timed_kwargs(CD4G2, 8)
        self.assertEqual((kwargs['wide_chunk_roots'], kwargs['wide_chunk_min_depth']), (2, 4))
        self.assertIsNone(kwargs['chunk_roots_by_depth'])
        self.assertTrue(kwargs['window_ahead'])
        kwargs = self.timed_kwargs(D1G16, 32)
        self.assertEqual(kwargs['chunk_roots_by_depth'], D1G16_PAIRS)
        self.assertEqual(kwargs['wide_chunk_roots'], 0)
        self.assertTrue(kwargs['window_ahead'])

    @torch.inference_mode()
    def test_stage_chain_equals_t27(self):
        """The eager stage chain of both configs at R = 8 equals T27's (within 1e-5 and bitwise)."""
        r = 8
        gen = torch.Generator().manual_seed(2908)
        z = torch.randn(r, 1, 192, generator=gen)
        target = torch.randn(r, 192, generator=gen)
        mean = torch.zeros(r, 5, 10)
        std = torch.ones(r, 5, 10)
        eps = torch.randn(r, 300, 5, 10, generator=gen)
        fns, _ = P.make_stage_fns(self.model, 'late', False, True, CPU, **self.timed_kwargs(T27, r))
        ref = P.run_stage_chain(fns, z, target, mean, std, eps)
        for name in EXPECTED_T29:
            with self.subTest(name=name):
                fns, _ = P.make_stage_fns(self.model, 'late', False, True, CPU, **self.timed_kwargs(name, r))
                out = P.run_stage_chain(fns, z, target, mean, std, eps)
                self.assertEqual(len(out), len(ref))
                for got, want in zip(out, ref):
                    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
                    self.assertTrue(torch.equal(got, want))


if __name__ == '__main__':
    unittest.main()
