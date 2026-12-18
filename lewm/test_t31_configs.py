"""T31 tests: depth 4 one root at a time on T27 (configs only, CPU).

T27 runs depth 4 in groups of 4 roots (1680 rows). T29's _cd4g2 (groups of 2) was 1.01x over T27 in LT25, so T31
tries the smallest group:
  - '..._p27r1_cd4g1' = T27 + wide_chunk_roots=1, wide_chunk_min_depth=4 (depth 4 one root = 420 rows at a time).
Only GEMM M changes, so the result is exact. The tests check the registry, the runner's option checks at R = 1-32,
and that the rollout at R = 4 equals T27 within 1e-5 with depth 4 in 4 groups.

Run: cd lewm && python -m unittest test_t31_configs -v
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
CD4G1 = T24 + '_cd4g1'
# config name -> (base config, extra options, dropped options)
EXPECTED_T31 = {
    CD4G1: (T27, dict(wide_chunk_roots=1, wide_chunk_min_depth=4), ()),
}
CUT = ('cublaslt', 'cutlass')
T27_OPTIONS = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True, wide_chunk_roots=4, wide_chunk_min_depth=4, gemm_backends=CUT, graph_encoder=True,
                   d0_shortcut=True, flat_mod_gather=True, kv_slots=True, splitk_fuse='lt', narrow_gemm='simt',
                   fuse_partials=True, side_norm=True, d2_three_part=True, narrow_rows=192, encoder_fast=True,
                   merged_stream=True, narrow_async=True, window_ahead=True, l2_persist0=27, l2_persist0_max_r=1)
CD4G1_OPTIONS = dict(T27_OPTIONS, wide_chunk_roots=1)


# --------------------------------------------------------------------------------------------------
# Registry and runner options
# --------------------------------------------------------------------------------------------------

class T31ConfigTest(unittest.TestCase):
    def test_table(self):
        self.assertEqual(B.T31_BASE, T27)
        self.assertEqual(B.T31_CONFIGS, EXPECTED_T31)
        for name, (base, extra, dropped) in EXPECTED_T31.items():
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
        """The exact options: T27's with wide_chunk_roots=1 (min depth 4 kept, no chunk_roots_by_depth)."""
        self.assertEqual(B.RUNNER_OPTIONS[T27], T27_OPTIONS)  # the base is unchanged
        self.assertEqual(B.RUNNER_OPTIONS[CD4G1], CD4G1_OPTIONS)
        options = B.RUNNER_OPTIONS[CD4G1]
        self.assertEqual(options['wide_chunk_roots'], 1)
        self.assertEqual(options['wide_chunk_min_depth'], 4)
        self.assertNotIn('chunk_roots_by_depth', options)
        self.assertNotIn('choice_overrides', options)
        self.assertNotIn('l2_persist0_order', options)
        self.assertNotIn('l2_discard', options)

    def test_only_wide_chunk_roots_changes(self):
        base = B.RUNNER_OPTIONS[T27]
        options = B.RUNNER_OPTIONS[CD4G1]
        self.assertEqual(set(options), set(base))
        changed = []
        for key in base:
            if options[key] != base[key]:
                changed.append(key)
        self.assertEqual(changed, ['wide_chunk_roots'])

    def test_budget_is_t24s(self):
        """The R = 1 persisting budget of the base is kept (27 MiB at R = 1, none above)."""
        self.assertEqual(L2P.config_max_r(CD4G1, B.RUNNER_OPTIONS), 1)
        for r in (1, 2, 4, 8, 16, 32):
            with self.subTest(r=r):
                self.assertEqual(L2P.config_budget_at(CD4G1, B.RUNNER_OPTIONS, r),
                                 L2P.config_budget_at(T27, B.RUNNER_OPTIONS, r))


    def test_names_are_accepted_everywhere(self):
        names = list(EXPECTED_T31)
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
        o = B.RUNNER_OPTIONS[CD4G1]
        FR.check_chunk_options(o['wide_chunk_roots'], o['wide_chunk_min_depth'], o['hoist_conditioning'],
                               'native', 'native', False, False)
        FR.check_chunk_roots_by_depth(None, o['wide_chunk_roots'], o['hoist_conditioning'])

    def test_group_count(self):
        """g = 1 divides every R: R groups, and one group (no chunking) at R = 1."""
        for r in (1, 2, 3, 4, 7, 8, 16, 32):
            with self.subTest(r=r):
                self.assertEqual(FR.chunk_group_count(r, 1), r)

    def test_runner_constructor(self):
        """Every option check of the runner passes at R = 1, 2, 4, 8, 16, 32; the runner keeps the chunk options."""
        for r in (1, 2, 4, 8, 16, 32):
            with self.subTest(r=r):
                runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **B.RUNNER_OPTIONS[CD4G1])
                self.assertEqual((runner.wide_chunk_roots, runner.wide_chunk_min_depth), (1, 4))
                self.assertIsNone(runner.chunk_roots_by_depth)
                self.assertTrue(runner.window_ahead)
                self.assertTrue(runner.merged_stream)
                self.assertEqual(runner.rollout_impl, 'fast')
                self.assertEqual(runner.l2_persist0, 27 if r == 1 else 0)


# --------------------------------------------------------------------------------------------------
# CPU rollout
# --------------------------------------------------------------------------------------------------

class RolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def rollout(self, z, actions, name):
        return FR.rollout_fast(self.model, z, actions, 'late', **rollout_options(name))

    @torch.inference_mode()
    def test_equal_t27_at_r4(self):
        """_cd4g1 vs T27 at R = 4 (T27 runs depth 4 in one group of 4 roots, _cd4g1 in 4 groups of 1): within 1e-5."""
        r = 4
        z, actions = tree_inputs(r, 3100 + r)
        ref = self.rollout(z, actions, T27)
        out, outer, groups = spy_chunk_calls(lambda: self.rollout(z, actions, CD4G1))
        self.assertEqual(tuple(out.shape), (r, 300, 192))
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
        # Depth 4 only, one root per group; depths 0-3 are not chunked. The spy counts a step's input rows: one root's
        # 60 depth-3 rows (the merged step inside makes them 420 rows).
        self.assertEqual(len(outer), 5)
        self.assertEqual(groups, [(4, 60)] * r)
        self.assertEqual(groups, expected_groups(outer, r))


if __name__ == '__main__':
    unittest.main()
