"""T27 tests: T02 chunking from depth 4 instead of depth 3 on T24 (configs only, CPU).

With I38 (window_ahead) depth 3 has only 60 rows per root, so T24 runs small M = 240 GEMMs there. '_cd4' = T24 +
wide_chunk_min_depth=4 (depth 3 unchunked, depth 4 in groups of 4); '_cd4g8' also sets wide_chunk_roots=8. Only
GEMM M changes, so the result is exact.
  - the T27 configs, the option checks, and the names each script accepts;
  - rollouts at R = 8 and 16 equal T24 bitwise; spies show that depth 3 runs once over all roots;
  - profile_request's stage chain at R = 8 equals T24's.

Run: cd lewm && python -m unittest test_t27_chunk_depth -v
"""
import evaluate as E  # first: evaluate imports the simulator adapter before torch

import unittest
from unittest import mock

import torch

import benchmark as B
import cuda_planner as CP
import fast_rollout as FR
import l2_policy as L2P
import model as M
import optimized as O
import profile_request as P
import throughput as T
from cuda_planner import WholeSearchCUDAGraph
from test_t19_merge import tree_inputs

T19 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa'
T24 = T19 + '_p27r1'
CD4 = T24 + '_cd4'
CD4G8 = T24 + '_cd4g8'
# config name -> (base config, extra options, dropped options)
EXPECTED_T27 = {
    CD4: (T24, dict(wide_chunk_min_depth=4), ()),
    CD4G8: (T24, dict(wide_chunk_min_depth=4, wide_chunk_roots=8), ()),
}
# config name -> (wide_chunk_roots, wide_chunk_min_depth)
CHUNKS = {
    T24: (4, 3),
    CD4: (4, 4),
    CD4G8: (8, 4),
}
CUT = ('cublaslt', 'cutlass')
CPU = torch.device('cpu')
# Runner options that are not rollout_fast arguments (the chunk options ARE rollout_fast arguments: kept).
RUNNER_ONLY = ('graph_encoder', 'gemm_backends', 'lt_search', 'lt_tune_mode', 'encoder_fast', 'narrow_async',
               'narrow_stages6', 'narrow_cold0', 'narrow_async_prefer', 'l2_prefetch', 'l2_persist0',
               'l2_persist0_max_r', 'l2_persist0_window')


def rollout_options(name):
    """The rollout_fast keyword arguments of a config's runner options, chunk options included."""
    kept = dict(B.RUNNER_OPTIONS[name])
    for key in RUNNER_ONLY:
        kept.pop(key, None)
    return kept


# --------------------------------------------------------------------------------------------------
# Registry and runner options
# --------------------------------------------------------------------------------------------------

class T27ConfigTest(unittest.TestCase):
    def test_table(self):
        self.assertEqual(B.T27_BASE, T24)
        self.assertEqual(B.T27_CONFIGS, EXPECTED_T27)
        for name, (base, extra, dropped) in EXPECTED_T27.items():
            with self.subTest(name=name):
                self.assertEqual(dropped, ())
                self.assertIn(base, B.T24_CONFIGS)
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                self.assertEqual(B.RUNNER_OPTIONS[name], dict(B.RUNNER_OPTIONS[base], **extra))

    def test_options_written_out(self):
        t24 = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True, wide_chunk_roots=4, wide_chunk_min_depth=3, gemm_backends=CUT, graph_encoder=True,
                   d0_shortcut=True, flat_mod_gather=True, kv_slots=True, splitk_fuse='lt', narrow_gemm='simt',
                   fuse_partials=True, side_norm=True, d2_three_part=True, narrow_rows=192, encoder_fast=True,
                   merged_stream=True, narrow_async=True, window_ahead=True, l2_persist0=27, l2_persist0_max_r=1)
        self.assertEqual(B.RUNNER_OPTIONS[T24], t24)  # the base is unchanged
        self.assertEqual(B.RUNNER_OPTIONS[CD4], dict(t24, wide_chunk_min_depth=4))
        self.assertEqual(B.RUNNER_OPTIONS[CD4G8], dict(t24, wide_chunk_min_depth=4, wide_chunk_roots=8))

    def test_only_the_chunk_options_change(self):
        """Same keys as T24; the only values that differ are the two T02 chunk options."""
        base = B.RUNNER_OPTIONS[T24]
        for name in EXPECTED_T27:
            options = B.RUNNER_OPTIONS[name]
            with self.subTest(name=name):
                self.assertEqual(set(options), set(base))
                changed = set()
                for key, value in options.items():
                    if base[key] != value:
                        changed.add(key)
                expected = set(EXPECTED_T27[name][1])
                self.assertEqual(changed, expected)
                self.assertEqual((options['wide_chunk_roots'], options['wide_chunk_min_depth']), CHUNKS[name])

    def test_budget_is_t24s(self):
        """The R = 1 persisting budget of the base is kept (27 MiB at R = 1, none above)."""
        for name in EXPECTED_T27:
            self.assertEqual(L2P.config_max_r(name, B.RUNNER_OPTIONS), 1)
            for r in (1, 2, 8, 16, 32):
                with self.subTest(name=name, r=r):
                    self.assertEqual(L2P.config_budget_at(name, B.RUNNER_OPTIONS, r),
                                     L2P.config_budget_at(T24, B.RUNNER_OPTIONS, r))


    def test_names_are_accepted_everywhere(self):
        names = list(EXPECTED_T27)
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
        args = T.parse_args(['--output', 'out/tp.json', '--configs'] + names + ['--reference', T24])
        self.assertEqual(args.configs, names)
        args = E.parse_args(['--device', 'cuda', '--policies', T24, '--batch-size', '8', '--batch-policies'] + names
                            + ['--output', 'unused.json'])
        self.assertEqual(args.batch_policies, names)
        args = P.build_parser().parse_args(['--output-dir', 'unused', '--configs'] + names)
        self.assertEqual(args.configs, names)


class OptionCheckTest(unittest.TestCase):
    def test_fast_rollout_checks_accept(self):
        """The T02 chunk check and the I38 check (the ones that could couple window_ahead and chunking) pass."""
        for name in EXPECTED_T27:
            o = B.RUNNER_OPTIONS[name]
            with self.subTest(name=name):
                FR.check_chunk_options(o['wide_chunk_roots'], o['wide_chunk_min_depth'], o['hoist_conditioning'],
                                       'native', 'native', False, False)
                FR.check_window_ahead_options(o['window_ahead'], o['hoist_conditioning'], o['d0_shortcut'],
                                              o['kv_slots'], o['d2_three_part'], o['attn_impl'], 'native', False,
                                              False, False)
                FR.check_l2_discard_options(None, o['merged_stream'], o['window_ahead'])
                CP.check_l2_persist0_options(o['l2_persist0'], False, False, 0, o['l2_persist0_max_r'])
                FR.check_window_ahead_plan(O.tree_plan('late', 'cpu', batch_size=8))

    def test_runner_constructor(self):
        """Every option check of the runner passes at R = 1, 4, 8, 16, 32; the runner keeps the chunk options."""
        for name in EXPECTED_T27:
            roots, min_depth = CHUNKS[name]
            for r in (1, 4, 8, 16, 32):
                with self.subTest(name=name, r=r):
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **B.RUNNER_OPTIONS[name])
                    self.assertEqual(runner.wide_chunk_roots, roots)
                    self.assertEqual(runner.wide_chunk_min_depth, min_depth)
                    self.assertTrue(runner.window_ahead)
                    self.assertTrue(runner.merged_stream)
                    self.assertFalse(runner.slot_share_window)
                    self.assertEqual(runner.rollout_impl, 'fast')
                    self.assertEqual(runner.l2_persist0, 27 if r == 1 else 0)

    def test_group_counts(self):
        """R = 32: depth 4 runs 8 groups (g = 4) or 4 groups (g = 8); R <= g is one group (no chunking)."""
        self.assertEqual(FR.chunk_group_count(32, 4), 8)
        self.assertEqual(FR.chunk_group_count(32, 8), 4)
        self.assertEqual(FR.chunk_group_count(8, 8), 1)
        self.assertEqual(FR.chunk_group_count(8, 4), 2)

    def test_g_must_divide_r(self):
        """g = 8 must still divide R once R > 8 (and g = 4 once R > 4)."""
        cases = ((CD4G8, 12), (CD4G8, 20), (CD4, 6))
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

    @torch.inference_mode()
    def test_equal_t24(self):
        """Both configs vs T24 at R = 8 (g = 8 is one group there) and R = 16 (every config chunks depth 4): within
        1e-5 and bitwise (only GEMM M changes; on CPU each output row does not depend on M)."""
        for r in (8, 16):
            z, actions = tree_inputs(r, 2700 + r)
            ref = FR.rollout_fast(self.model, z, actions, 'late', **rollout_options(T24))
            for name in EXPECTED_T27:
                with self.subTest(r=r, name=name):
                    out = FR.rollout_fast(self.model, z, actions, 'late', **rollout_options(name))
                    self.assertEqual(tuple(out.shape), (r, 300, 192))
                    self.assertTrue(torch.isfinite(out).all())
                    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
                    self.assertTrue(torch.equal(out, ref))

    @torch.inference_mode()
    def test_depth3_runs_unchunked(self):
        """Spies at R = 16: T24 runs depth 3's I38 slot-2 step once per group of 4 (group rows, group-local
        slot0_rows); the T27 configs run it once over all 16 roots with the full plan's parents[2]. Only depth 4 runs
        per group (16 / g groups)."""
        r = 16
        z = torch.zeros(r, 1, 192)
        actions = torch.zeros(r, 300, 5, 10)
        full_plan = O.tree_plan('late', 'cpu', batch_size=r)
        for name, (roots, min_depth) in CHUNKS.items():
            group_plan = O.tree_plan('late', 'cpu', batch_size=roots)
            group_count = r // roots
            group_depths = []
            slot2_calls = []
            real_depth = FR.rollout_fast_depth
            real_slot2 = FR.window_ahead_slot2_step

            def depth_spy(*args, **kwargs):
                if 'wide_chunk_roots' not in kwargs:   # a group step (the outer call passes the chunk options)
                    group_depths.append(args[4])
                return real_depth(*args, **kwargs)

            def slot2_spy(model, x, layer_mods, cache, gemm_impl, **kwargs):
                slot2_calls.append((x.shape[0], kwargs['slot0_rows']))
                return real_slot2(model, x, layer_mods, cache, gemm_impl, **kwargs)

            with (mock.patch.object(FR, 'rollout_fast_depth', side_effect=depth_spy),
                  mock.patch.object(FR, 'window_ahead_slot2_step', side_effect=slot2_spy)):
                FR.rollout_fast(self.model, z, actions, 'late', **rollout_options(name))
            with self.subTest(name=name):
                expected_depths = []
                for depth in range(min_depth, 5):
                    expected_depths += [depth] * group_count
                self.assertEqual(group_depths, expected_depths)
                if min_depth == 3:
                    self.assertEqual(len(slot2_calls), group_count)
                    for rows, slot0_rows in slot2_calls:
                        self.assertEqual(rows, int(group_plan.counts[3]))   # 60 rows per root
                        self.assertTrue(torch.equal(slot0_rows, group_plan.parents[2]))
                else:
                    self.assertEqual(len(slot2_calls), 1)
                    rows, slot0_rows = slot2_calls[0]
                    self.assertEqual(rows, int(full_plan.counts[3]))   # 60 rows per root, all 16 roots
                    self.assertEqual(rows, 60 * r)
                    self.assertTrue(torch.equal(slot0_rows, full_plan.parents[2]))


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
        for name, (roots, min_depth) in CHUNKS.items():
            with self.subTest(name=name):
                kwargs = self.timed_kwargs(name, 8)
                self.assertEqual(kwargs['wide_chunk_roots'], roots)
                self.assertEqual(kwargs['wide_chunk_min_depth'], min_depth)
                self.assertTrue(kwargs['window_ahead'])

    @torch.inference_mode()
    def test_stage_chain_equals_t24(self):
        """The eager stage chain of both configs at R = 8 equals T24's (within 1e-5 and bitwise)."""
        r = 8
        gen = torch.Generator().manual_seed(2708)
        z = torch.randn(r, 1, 192, generator=gen)
        target = torch.randn(r, 192, generator=gen)
        mean = torch.zeros(r, 5, 10)
        std = torch.ones(r, 5, 10)
        eps = torch.randn(r, 300, 5, 10, generator=gen)
        fns, _ = P.make_stage_fns(self.model, 'late', False, True, CPU, **self.timed_kwargs(T24, r))
        ref = P.run_stage_chain(fns, z, target, mean, std, eps)
        for name in EXPECTED_T27:
            with self.subTest(name=name):
                fns, _ = P.make_stage_fns(self.model, 'late', False, True, CPU, **self.timed_kwargs(name, r))
                out = P.run_stage_chain(fns, z, target, mean, std, eps)
                self.assertEqual(len(out), len(ref))
                for got, want in zip(out, ref):
                    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
                    self.assertTrue(torch.equal(got, want))


if __name__ == '__main__':
    unittest.main()
