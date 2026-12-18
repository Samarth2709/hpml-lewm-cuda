"""T28 tests: a root-group size per depth (fast_rollout chunk_roots_by_depth) on T27's _cd4. CPU only.

The T28 configs replace the two T02 chunk options with chunk_roots_by_depth: '_d2g8' = ((2, 8), (4, 4)),
'_d2g16' = ((2, 16), (4, 4)), '_d3g16' = ((3, 16), (4, 4)). An unlisted depth, or one with g >= R, runs over all
R roots. Only GEMM M changes, so the result is exact.
  - the T28 configs, the per-depth group sizes at R = 1-32, and the option checks;
  - rollouts at R = 8, 16 and 32 equal T27 bitwise, also with mixed group sizes and l2_discard='all';
  - spies: older configs make exactly their old chunk calls, and the T28 configs chunk only their listed depths;
  - the runner build, and profile_request's stage chain at R = 32.

Run: cd lewm && python -m unittest test_t28_depth_groups -v
"""
import evaluate as E  # first: evaluate imports the simulator adapter before torch

import contextlib
import io
import unittest
from unittest import mock

import torch

import benchmark as B
import cuda_planner as CP
import fast_rollout as FR
import l2_discard as L2D
import l2_policy as L2P
import lt_gemm as LT
import model as M
import narrow_gemm as NG
import optimized as O
import profile_request as P
import throughput as T
from cuda_planner import WholeSearchCUDAGraph
from test_t19_merge import Stop, fake_summary, fake_tune_report, tree_inputs

T19 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa'
T24 = T19 + '_p27r1'
T27 = T24 + '_cd4'
T27G8 = T24 + '_cd4g8'
D2G8 = T27 + '_d2g8'
D2G16 = T27 + '_d2g16'
D3G16 = T27 + '_d3g16'
DROPPED = ('wide_chunk_roots', 'wide_chunk_min_depth')
# config name -> (base config, extra options, dropped options)
EXPECTED_T28 = {
    D2G8: (T27, dict(chunk_roots_by_depth=((2, 8), (4, 4))), DROPPED),
    D2G16: (T27, dict(chunk_roots_by_depth=((2, 16), (4, 4))), DROPPED),
    D3G16: (T27, dict(chunk_roots_by_depth=((3, 16), (4, 4))), DROPPED),
}
# config name -> {R: the group size of depths 0-4 (0 = all R roots)}
DEPTH_ROOTS = {
    D2G8: {1: [0, 0, 0, 0, 0], 4: [0, 0, 0, 0, 0], 8: [0, 0, 0, 0, 4], 16: [0, 0, 8, 0, 4], 32: [0, 0, 8, 0, 4]},
    D2G16: {1: [0, 0, 0, 0, 0], 4: [0, 0, 0, 0, 0], 8: [0, 0, 0, 0, 4], 16: [0, 0, 0, 0, 4], 32: [0, 0, 16, 0, 4]},
    D3G16: {1: [0, 0, 0, 0, 0], 4: [0, 0, 0, 0, 0], 8: [0, 0, 0, 0, 4], 16: [0, 0, 0, 0, 4], 32: [0, 0, 0, 16, 4]},
}
# The old configs: (wide_chunk_roots, wide_chunk_min_depth), as before T28.
OLD_CHUNKS = {
    T24: (4, 3),
    T27: (4, 4),
    T27G8: (8, 4),
}
CUT = ('cublaslt', 'cutlass')
CPU = torch.device('cpu')
# Runner options that are not rollout_fast arguments (the chunk options ARE rollout_fast arguments: kept).
RUNNER_ONLY = ('graph_encoder', 'gemm_backends', 'lt_search', 'lt_tune_mode', 'encoder_fast', 'narrow_async',
               'narrow_stages6', 'narrow_cold0', 'narrow_async_prefer', 'l2_prefetch', 'l2_persist0',
               'l2_persist0_max_r', 'l2_persist0_window')


def rollout_options(name, **changes):
    """The rollout_fast keyword arguments of a config's runner options (chunk options included), with `changes`."""
    kept = dict(B.RUNNER_OPTIONS[name])
    for key in RUNNER_ONLY:
        kept.pop(key, None)
    kept.update(changes)
    return kept


def plan_size(plan):
    """The batch size of a chunk plan, or None."""
    if plan is None:
        return None
    return plan.batch_size


def spy_chunk_calls(fn):
    """Run fn() with rollout_fast_depth spied. Returns (fn's result, outer calls, group calls).
    outer: (depth, wide_chunk_roots, wide_chunk_min_depth, chunk plan batch size, x rows) of every call that passes the
    chunk options (rollout_fast's per-depth calls); groups: (depth, x rows) of every group step (no chunk options)."""
    outer = []
    groups = []
    real_depth = FR.rollout_fast_depth

    def depth_spy(*args, **kwargs):
        depth = args[4]
        rows = args[1].shape[0]
        if 'wide_chunk_roots' in kwargs:
            outer.append((depth, kwargs['wide_chunk_roots'], kwargs['wide_chunk_min_depth'],
                          plan_size(kwargs['chunk_plan']), rows))
        else:
            groups.append((depth, rows))
        return real_depth(*args, **kwargs)

    with mock.patch.object(FR, 'rollout_fast_depth', side_effect=depth_spy):
        out = fn()
    return out, outer, groups


def expected_groups(outer, r):
    """The group steps the outer calls should make at batch size r: each chunked depth (a chunk plan, depth >= min
    depth) runs r / g groups of rows / (r / g) rows."""
    expected = []
    for depth, roots, min_depth, size, rows in outer:
        if size is None or depth < min_depth:
            continue
        count = r // roots
        expected += [(depth, rows // count)] * count
    return expected


def cache_tensors(cache):
    """Every tensor of a prefix cache / I38 dict cache, in a fixed order (dict keys sorted)."""
    out = []
    if cache is None:
        return out
    if isinstance(cache, torch.Tensor):
        return [cache]
    if isinstance(cache, dict):
        for key in sorted(cache):
            out += cache_tensors(cache[key])
        return out
    for entry in cache:  # a per-layer list, or a (k, v) pair
        out += cache_tensors(entry)
    return out


# --------------------------------------------------------------------------------------------------
# Registry and runner options
# --------------------------------------------------------------------------------------------------

class T28ConfigTest(unittest.TestCase):
    def test_table(self):
        self.assertEqual(B.T28_BASE, T27)
        self.assertEqual(B.T28_CONFIGS, EXPECTED_T28)
        for name, (base, extra, dropped) in EXPECTED_T28.items():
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
        t27 = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True, wide_chunk_roots=4, wide_chunk_min_depth=4, gemm_backends=CUT, graph_encoder=True,
                   d0_shortcut=True, flat_mod_gather=True, kv_slots=True, splitk_fuse='lt', narrow_gemm='simt',
                   fuse_partials=True, side_norm=True, d2_three_part=True, narrow_rows=192, encoder_fast=True,
                   merged_stream=True, narrow_async=True, window_ahead=True, l2_persist0=27, l2_persist0_max_r=1)
        self.assertEqual(B.RUNNER_OPTIONS[T27], t27)  # the base is unchanged
        t28 = dict(t27)
        del t28['wide_chunk_roots']
        del t28['wide_chunk_min_depth']
        self.assertEqual(B.RUNNER_OPTIONS[D2G8], dict(t28, chunk_roots_by_depth=((2, 8), (4, 4))))
        self.assertEqual(B.RUNNER_OPTIONS[D2G16], dict(t28, chunk_roots_by_depth=((2, 16), (4, 4))))
        self.assertEqual(B.RUNNER_OPTIONS[D3G16], dict(t28, chunk_roots_by_depth=((3, 16), (4, 4))))

    def test_only_t28_sets_the_option(self):
        """Only the T28 configs set chunk_roots_by_depth (and drop the T02 options). T29 (test_t29_configs.py) checks
        its own configs: _cd4_d1g16 sets the option too."""
        for name, options in B.RUNNER_OPTIONS.items():
            if name in B.T29_CONFIGS:
                continue   # T29: T27 _cd4 + other root-group sizes (test_t29_configs.py)
            if name in EXPECTED_T28:
                self.assertNotIn('wide_chunk_roots', options)
                self.assertNotIn('wide_chunk_min_depth', options)
                continue
            self.assertNotIn('chunk_roots_by_depth', options, name)

    def test_budget_is_t24s(self):
        """The R = 1 persisting budget of the base is kept (27 MiB at R = 1, none above)."""
        for name in EXPECTED_T28:
            self.assertEqual(L2P.config_max_r(name, B.RUNNER_OPTIONS), 1)
            for r in (1, 2, 8, 16, 32):
                with self.subTest(name=name, r=r):
                    self.assertEqual(L2P.config_budget_at(name, B.RUNNER_OPTIONS, r),
                                     L2P.config_budget_at(T24, B.RUNNER_OPTIONS, r))


    def test_names_are_accepted_everywhere(self):
        names = list(EXPECTED_T28)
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
    def test_depth_roots(self):
        for name, table in DEPTH_ROOTS.items():
            pairs = B.RUNNER_OPTIONS[name]['chunk_roots_by_depth']
            for r, roots in table.items():
                with self.subTest(name=name, r=r):
                    self.assertEqual(FR.depth_chunk_roots(pairs, r, 5), roots)

    def test_checks_accept(self):
        for name in EXPECTED_T28:
            o = B.RUNNER_OPTIONS[name]
            with self.subTest(name=name):
                FR.check_chunk_roots_by_depth(o['chunk_roots_by_depth'], 0, o['hoist_conditioning'])
                FR.check_chunk_options(0, 3, o['hoist_conditioning'])
                FR.check_window_ahead_options(o['window_ahead'], o['hoist_conditioning'], o['d0_shortcut'],
                                              o['kv_slots'], o['d2_three_part'], o['attn_impl'], 'native', False,
                                              False, False)
                FR.check_l2_discard_options('all', o['merged_stream'], o['window_ahead'])
                FR.check_chunk_conditioning_options(False, 0, o['hoist_conditioning'])
        FR.check_chunk_roots_by_depth(None, 4, False, 'fused', 'persistent', True, True)   # off: nothing checked

    def test_runner_constructor(self):
        """Every option check of the runner passes at R = 1, 4, 8, 16, 32; the runner keeps the option."""
        for name in EXPECTED_T28:
            for r in (1, 4, 8, 16, 32):
                with self.subTest(name=name, r=r):
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **B.RUNNER_OPTIONS[name])
                    self.assertEqual(runner.chunk_roots_by_depth, B.RUNNER_OPTIONS[name]['chunk_roots_by_depth'])
                    self.assertEqual(runner.wide_chunk_roots, 0)
                    self.assertTrue(runner.window_ahead)
                    self.assertTrue(runner.merged_stream)
                    self.assertEqual(runner.rollout_impl, 'fast')
                    self.assertEqual(runner.l2_persist0, 27 if r == 1 else 0)
        for name in OLD_CHUNKS:
            runner = WholeSearchCUDAGraph(None, layout='late', batch_size=8, **B.RUNNER_OPTIONS[name])
            self.assertIsNone(runner.chunk_roots_by_depth)

    def test_g_must_divide_r(self):
        """A g < R must divide R (the runner, rollout_fast and make_stage_fns); g >= R is one group."""
        cases = ((D2G8, 12), (D2G8, 6), (D2G16, 24), (D3G16, 24), (D3G16, 20))
        for name, r in cases:
            with self.subTest(name=name, r=r):
                with self.assertRaisesRegex(ValueError, 'must divide the batch size'):
                    WholeSearchCUDAGraph(None, layout='late', batch_size=r, **B.RUNNER_OPTIONS[name])
        z = torch.zeros(12, 1, 192)
        actions = torch.zeros(12, 300, 5, 10)
        with torch.inference_mode():
            with self.assertRaisesRegex(ValueError, 'must divide the batch size'):
                FR.rollout_fast(None, z, actions, 'late', **rollout_options(D2G8))
        with self.assertRaisesRegex(ValueError, 'must divide the batch size'):
            P.make_stage_fns(None, 'late', False, True, CPU, hoist_conditioning=True, batch_size=12,
                             chunk_roots_by_depth=((2, 8),))

    def test_bad_values(self):
        bad = (
            [(2, 8)],              # a list, not a tuple
            (),                    # empty
            ((2,),),               # not a pair
            ([2, 8],),             # a list pair
            ((2, 0),),             # g = 0
            ((-1, 4),),            # negative depth
            ((2, -4),),            # negative g
            ((True, 4),),          # bool depth
            ((2, 4.0),),           # float g
            ((2, 8), (2, 4)),      # depth twice
            'd2g8',
        )
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    FR.check_chunk_roots_by_depth(value)
                with self.assertRaises(ValueError):
                    WholeSearchCUDAGraph(None, layout='late', batch_size=8,
                                         **dict(B.RUNNER_OPTIONS[D2G8], chunk_roots_by_depth=value))

    def test_depth_out_of_range(self):
        with self.assertRaisesRegex(ValueError, 'not a depth of the tree'):
            FR.depth_chunk_roots(((5, 4),), 8, 5)
        with self.assertRaisesRegex(ValueError, 'not a depth of the tree'):
            WholeSearchCUDAGraph(None, layout='late', batch_size=8,
                                 **dict(B.RUNNER_OPTIONS[D2G8], chunk_roots_by_depth=((5, 4),)))
        z = torch.zeros(8, 1, 192)
        actions = torch.zeros(8, 300, 5, 10)
        with torch.inference_mode():
            with self.assertRaisesRegex(ValueError, 'not a depth of the tree'):
                FR.rollout_fast(None, z, actions, 'late', **rollout_options(D2G8, chunk_roots_by_depth=((7, 2),)))

    def test_unsupported_combinations(self):
        """Not with a nonzero wide_chunk_roots (it replaces the T02 options), chunk_conditioning (T21's one g), the
        unhoisted / fused / persistent paths or the I13 split."""
        options = B.RUNNER_OPTIONS[D2G8]
        cases = (
            (dict(wide_chunk_roots=4), 'does not combine with wide_chunk_roots'),
            (dict(wide_chunk_roots=4, wide_chunk_min_depth=4), 'does not combine with wide_chunk_roots'),
            (dict(chunk_conditioning=True), 'does not combine with chunk_conditioning'),
        )
        for changes, message in cases:
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, message):
                    WholeSearchCUDAGraph(None, layout='late', batch_size=16, **dict(options, **changes))
                z = torch.zeros(16, 1, 192)
                actions = torch.zeros(16, 300, 5, 10)
                with torch.inference_mode():
                    with self.assertRaisesRegex(ValueError, message):
                        FR.rollout_fast(None, z, actions, 'late', **rollout_options(D2G8, **changes))
        pairs = options['chunk_roots_by_depth']
        with self.assertRaisesRegex(ValueError, 'does not combine with wide_chunk_roots'):
            P.make_stage_fns(None, 'late', False, True, CPU, hoist_conditioning=True, batch_size=16,
                             wide_chunk_roots=4, chunk_roots_by_depth=pairs)
        with self.assertRaisesRegex(ValueError, 'needs hoisted conditioning'):
            FR.check_chunk_roots_by_depth(pairs, 0, False)
        with self.assertRaisesRegex(ValueError, "needs mlp_impl='native'"):
            FR.check_chunk_roots_by_depth(pairs, 0, True, 'fused')
        with self.assertRaisesRegex(ValueError, "needs prefix_impl='native'"):
            FR.check_chunk_roots_by_depth(pairs, 0, True, 'native', 'persistent')
        with self.assertRaisesRegex(ValueError, 'overlap_conditioning'):
            FR.check_chunk_roots_by_depth(pairs, 0, True, 'native', 'native', True)

    def test_missing_parts(self):
        with self.assertRaisesRegex(ValueError, 'no pieces for g=8'):
            FR.depth_chunk_options([0, 0, 8, 0, 4], 2, {4: {}})


# --------------------------------------------------------------------------------------------------
# CPU rollouts
# --------------------------------------------------------------------------------------------------

class RolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def rollout(self, z, actions, name, **changes):
        return FR.rollout_fast(self.model, z, actions, 'late', **rollout_options(name, **changes))

    @torch.inference_mode()
    def test_equal_t27(self):
        """Every config vs T27 at R = 8 (only depth 4 chunked: the same as T27), R = 16 (_d2g8 chunks depth 2 in two
        groups) and R = 32 (every config chunks its listed depths): within 1e-5 and bitwise."""
        for r in (8, 16, 32):
            z, actions = tree_inputs(r, 2800 + r)
            ref = self.rollout(z, actions, T27)
            for name in EXPECTED_T28:
                with self.subTest(r=r, name=name):
                    out = self.rollout(z, actions, name)
                    self.assertEqual(tuple(out.shape), (r, 300, 192))
                    self.assertTrue(torch.isfinite(out).all())
                    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
                    self.assertTrue(torch.equal(out, ref))

    @torch.inference_mode()
    def test_mixed_group_sizes(self):
        """R = 8, other group sizes per depth: depth 2 chunked and depth 3 not (and the reverse), consecutive depths
        with different g, depths 0-1 chunked (the I38 dict made per group), g = R (unchunked). All equal T27.
        (g = 2 at depth 0 or 1 is not here: its M = 60 GEMMs round differently on CPU, by ~1e-5, with the old T02 path
        too; test_same_as_t02 covers it.)"""
        r = 8
        z, actions = tree_inputs(r, 2810)
        ref = self.rollout(z, actions, T27)
        cases = (
            ((2, 4), (4, 4)),
            ((3, 4), (4, 4)),
            ((2, 2), (3, 4), (4, 2)),
            ((1, 4), (2, 2)),
            ((0, 4), (1, 4), (3, 2), (4, 8)),
            ((4, 4),),
        )
        for pairs in cases:
            with self.subTest(pairs=pairs):
                out = self.rollout(z, actions, D2G8, chunk_roots_by_depth=pairs)
                torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
                self.assertTrue(torch.equal(out, ref))

    @torch.inference_mode()
    def test_same_as_t02(self):
        """Every depth >= d0 listed with one g gives exactly the old T02 rollout (wide_chunk_roots=g,
        wide_chunk_min_depth=d0): bitwise (the same GEMM shapes) and the same group steps; R = 8."""
        r = 8
        z, actions = tree_inputs(r, 2815)
        for g, d0 in ((2, 0), (2, 1), (4, 2), (4, 3), (2, 4)):
            pairs = []
            for depth in range(d0, 5):
                pairs.append((depth, g))
            old, _, old_groups = spy_chunk_calls(
                lambda: self.rollout(z, actions, T27, wide_chunk_roots=g, wide_chunk_min_depth=d0))
            new, _, new_groups = spy_chunk_calls(
                lambda: self.rollout(z, actions, D2G8, chunk_roots_by_depth=tuple(pairs)))
            with self.subTest(g=g, d0=d0):
                self.assertTrue(torch.equal(new, old))
                self.assertEqual(new_groups, old_groups)
                self.assertEqual(len(new_groups), (5 - d0) * (r // g))

    @torch.inference_mode()
    def test_old_configs_same_chunk_calls(self):
        """R = 16: T24, T27 and T27 _cd4g8 make exactly their pre-T28 chunk calls: every depth gets the config's g and
        min depth and the one g-root plan, the depths >= the min depth run R / g group steps, no T28 piece is built."""
        r = 16
        z, actions = tree_inputs(r, 2811)
        for name, (roots, min_depth) in OLD_CHUNKS.items():
            plans = []
            real_plan = FR.get_chunk_plan

            def plan_spy(plan, g):
                plans.append(g)
                return real_plan(plan, g)

            with (mock.patch.object(FR, 'get_chunk_plan', side_effect=plan_spy),
                  mock.patch.object(FR, 'get_depth_chunk_parts') as parts_spy,
                  mock.patch.object(FR, 'depth_chunk_options') as options_spy):
                _, outer, groups = spy_chunk_calls(lambda: self.rollout(z, actions, name))
            with self.subTest(name=name):
                parts_spy.assert_not_called()
                options_spy.assert_not_called()
                self.assertEqual(plans, [roots])
                self.assertEqual(len(outer), 5)
                for depth, (call_depth, call_roots, call_min, size, _) in enumerate(outer):
                    self.assertEqual((call_depth, call_roots, call_min, size), (depth, roots, min_depth, roots))
                group_depths = []
                for depth in range(min_depth, 5):
                    group_depths += [depth] * (r // roots)
                self.assertEqual([depth for depth, _ in groups], group_depths)
                self.assertEqual(groups, expected_groups(outer, r))

    @torch.inference_mode()
    def test_t28_chunk_calls(self):
        """R = 32: each depth gets its own g (0 = all roots) with min depth = that depth and the g-root plan; only the
        listed depths run group steps."""
        r = 32
        z, actions = tree_inputs(r, 2812)
        for name in EXPECTED_T28:
            roots = DEPTH_ROOTS[name][r]
            _, outer, groups = spy_chunk_calls(lambda: self.rollout(z, actions, name))
            with self.subTest(name=name):
                self.assertEqual(len(outer), 5)
                group_depths = []
                for depth, (call_depth, call_roots, call_min, size, _) in enumerate(outer):
                    g = roots[depth]
                    expected_size = g if g > 0 else None
                    self.assertEqual((call_depth, call_roots, call_min, size), (depth, g, depth, expected_size))
                    if g > 0:
                        group_depths += [depth] * (r // g)
                self.assertEqual([depth for depth, _ in groups], group_depths)
                self.assertEqual(groups, expected_groups(outer, r))

    @torch.inference_mode()
    def test_window_ahead_state(self):
        """R = 32: the I38 steps of a chunked depth use the g-root plan's maps (depth 2: cache_rows = its parents[2];
        depth 3: slot0_rows = its parents[2]), an unchunked depth 3 uses the full plan's, and the dict cache that
        reaches depth 3's slot-2 step (concatenated over the groups) is bitwise T27's."""
        r = 32
        z, actions = tree_inputs(r, 2813)
        full_plan = O.tree_plan('late', 'cpu', batch_size=r)

        def run(name):
            prefix_calls = []
            slot2_calls = []
            real_prefix = FR.window_ahead_prefix_step
            real_slot2 = FR.window_ahead_slot2_step

            def prefix_spy(model, x, layer_mods, position, cache, gemm_impl, **kwargs):
                if position == 2:
                    prefix_calls.append((x.shape[0], kwargs['cache_rows']))
                return real_prefix(model, x, layer_mods, position, cache, gemm_impl, **kwargs)

            def slot2_spy(model, x, layer_mods, cache, gemm_impl, **kwargs):
                slot2_calls.append((x.shape[0], kwargs['slot0_rows'], cache))
                return real_slot2(model, x, layer_mods, cache, gemm_impl, **kwargs)

            with (mock.patch.object(FR, 'window_ahead_prefix_step', side_effect=prefix_spy),
                  mock.patch.object(FR, 'window_ahead_slot2_step', side_effect=slot2_spy)):
                out = self.rollout(z, actions, name)
            return out, prefix_calls, slot2_calls

        ref, ref_prefix, ref_slot2 = run(T27)
        self.assertEqual(len(ref_prefix), 1)
        self.assertEqual(len(ref_slot2), 1)
        ref_cache = cache_tensors(ref_slot2[0][2])
        self.assertGreater(len(ref_cache), 0)
        for name in EXPECTED_T28:
            roots = DEPTH_ROOTS[name][r]
            out, prefix_calls, slot2_calls = run(name)
            with self.subTest(name=name):
                self.assertTrue(torch.equal(out, ref))
                for depth, calls in ((2, prefix_calls), (3, slot2_calls)):
                    g = roots[depth]
                    if g == 0:
                        self.assertEqual(len(calls), 1)
                        rows, index = calls[0][0], calls[0][1]
                        self.assertEqual(rows, int(full_plan.counts[depth]))
                        self.assertTrue(torch.equal(index, full_plan.parents[2]))
                        continue
                    group_plan = O.tree_plan('late', 'cpu', batch_size=g)
                    self.assertEqual(len(calls), r // g)
                    for call in calls:
                        self.assertEqual(call[0], int(group_plan.counts[depth]))
                        self.assertTrue(torch.equal(call[1], group_plan.parents[2]))
                group_caches = []
                for call in slot2_calls:
                    group_caches.append(call[2])
                cache = FR.concat_caches(group_caches)
                tensors = cache_tensors(cache)
                self.assertEqual(len(tensors), len(ref_cache))
                for got, want in zip(tensors, ref_cache):
                    self.assertTrue(torch.equal(got, want))

    @torch.inference_mode()
    def test_l2_discard_per_group(self):
        """l2_discard='all' with a chunked depth 2 (R = 16, _d2g8: two groups): bitwise, also poisoned, and the depth-2
        sites run once per group (twice T27's count)."""
        r = 16
        z, actions = tree_inputs(r, 2814)
        ref = self.rollout(z, actions, D2G8)
        with L2D.site_log() as ref_labels:
            self.rollout(z, actions, T27, l2_discard='all')
        with L2D.site_log() as labels, L2D.poison_mode():
            out = self.rollout(z, actions, D2G8, l2_discard='all')
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.equal(out, ref))
        ref_count = 0
        for label, _ in ref_labels:
            if label.startswith('wa2.'):
                ref_count += 1
        count = 0
        for label, _ in labels:
            if label.startswith('wa2.'):
                count += 1
        self.assertGreater(ref_count, 0)
        self.assertEqual(count, 2 * ref_count)


# --------------------------------------------------------------------------------------------------
# The runner build
# --------------------------------------------------------------------------------------------------

class RunnerBuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def build_until_compile(self, name, r):
        """_build with the tuners and torch.compile mocked, rollout_fast and rollout_fast_depth spied.
        Returns (the cem_round given to torch.compile, [(kwargs, group steps) of every eager rollout])."""
        runner = WholeSearchCUDAGraph(self.model, layout='late', batch_size=r, **B.RUNNER_OPTIONS[name])
        runner.effective_gemm_backends = CUT  # no CUTLASS build on CPU
        compiled = []
        rollouts = []
        real_rollout = FR.rollout_fast
        real_depth = FR.rollout_fast_depth

        def rollout_spy(*args, **kwargs):
            rollouts.append((kwargs, []))
            return real_rollout(*args, **kwargs)

        def depth_spy(*args, **kwargs):
            if 'wide_chunk_roots' not in kwargs:
                rollouts[-1][1].append((args[4], args[1].shape[0]))
            return real_depth(*args, **kwargs)

        def fake_compile(fn, **kwargs):
            compiled.append(fn)
            raise Stop()

        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', return_value=fake_tune_report()),
              mock.patch.object(LT, 'tune_partials', return_value=fake_tune_report()),
              mock.patch.object(LT, 'summarize_partials', return_value=fake_summary()),
              mock.patch.object(NG, 'tune_narrow', return_value=dict(fake_tune_report())),
              mock.patch.object(NG, 'summarize_narrow', return_value=fake_summary()),
              mock.patch.object(FR, 'rollout_fast', side_effect=rollout_spy),
              mock.patch.object(FR, 'rollout_fast_depth', side_effect=depth_spy),
              mock.patch.object(CP.torch, 'compile', side_effect=fake_compile),
              contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaises(Stop):
                runner._build(torch.device('cpu'))
        return compiled[0], rollouts

    def round_rollout_call(self, cem_round, r):
        """(args, kwargs) of the rollout_fast call of the compiled round (stopped there)."""
        z = torch.zeros(r, 1, 192)
        target = torch.zeros(r, 192)
        mean = torch.zeros(r, 5, 10)
        std = torch.ones(r, 5, 10)
        eps = torch.zeros(r, 300, 5, 10)

        def rollout_stop(*args, **kwargs):
            raise Stop()

        with torch.inference_mode(), mock.patch.object(FR, 'rollout_fast', side_effect=rollout_stop) as spy:
            with self.assertRaises(Stop):
                cem_round(z, target, mean, std, eps)
        return spy.call_args.args, spy.call_args.kwargs

    def test_recordings_match_the_round(self):
        """R = 32, _d2g16: the recording rollouts (_tune_gemms, _tune_narrow) get chunk_roots_by_depth and run the same
        group steps (depth, rows) as the compiled round's rollout; the round gets the eager pieces of g = 16 and 4."""
        r = 32
        name = D2G16
        pairs = B.RUNNER_OPTIONS[name]['chunk_roots_by_depth']
        cem_round, rollouts = self.build_until_compile(name, r)
        self.assertEqual(len(rollouts), 2)   # _tune_gemms, _tune_narrow
        for kwargs, _ in rollouts:
            self.assertEqual(kwargs['chunk_roots_by_depth'], pairs)
            self.assertEqual(kwargs.get('wide_chunk_roots', 0), 0)
        args, kwargs = self.round_rollout_call(cem_round, r)
        self.assertEqual(kwargs['chunk_roots_by_depth'], pairs)
        self.assertEqual(kwargs['wide_chunk_roots'], 0)
        self.assertIsNone(kwargs['chunk_plan'])
        parts = kwargs['depth_chunk_parts']
        self.assertEqual(sorted(parts), [4, 16])
        for g, piece in parts.items():
            self.assertEqual(piece['chunk_plan'].batch_size, g)
            self.assertIsNotNone(piece['chunk_tables'])
            self.assertEqual(len(piece['chunk_flat_gathers']), r // g)
            self.assertIsNone(piece['chunk_slot_maps'])
        # The compiled round's rollout, run eagerly with the same arguments.
        _, round_actions = tree_inputs(r, 2820)
        z = torch.zeros(r, 1, 192)
        with torch.inference_mode():
            _, _, round_groups = spy_chunk_calls(
                lambda: FR.rollout_fast(args[0], z, round_actions, **kwargs))
        self.assertEqual([depth for depth, _ in round_groups], [2] * 2 + [4] * 8)
        for _, groups in rollouts:
            self.assertEqual(groups, round_groups)

    def test_old_config_build(self):
        """R = 16, T27: no T28 pieces; the round and the recordings keep the T02 options."""
        cem_round, rollouts = self.build_until_compile(T27, 16)
        for kwargs, groups in rollouts:
            self.assertIsNone(kwargs['chunk_roots_by_depth'])
            self.assertEqual((kwargs['wide_chunk_roots'], kwargs['wide_chunk_min_depth']), (4, 4))
            self.assertEqual([depth for depth, _ in groups], [4] * 4)
        _, kwargs = self.round_rollout_call(cem_round, 16)
        self.assertIsNone(kwargs['chunk_roots_by_depth'])
        self.assertIsNone(kwargs['depth_chunk_parts'])
        self.assertEqual((kwargs['wide_chunk_roots'], kwargs['wide_chunk_min_depth']), (4, 4))
        self.assertEqual(kwargs['chunk_plan'].batch_size, 4)


# --------------------------------------------------------------------------------------------------
# profile_request stages
# --------------------------------------------------------------------------------------------------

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

    def test_profile_request_passes_the_option(self):
        for name in EXPECTED_T28:
            with self.subTest(name=name):
                kwargs = self.timed_kwargs(name, 32)
                self.assertEqual(kwargs['chunk_roots_by_depth'], B.RUNNER_OPTIONS[name]['chunk_roots_by_depth'])
                self.assertEqual(kwargs['wide_chunk_roots'], 0)
                self.assertTrue(kwargs['window_ahead'])
        for name, (roots, min_depth) in OLD_CHUNKS.items():
            with self.subTest(name=name):
                kwargs = self.timed_kwargs(name, 8)
                self.assertIsNone(kwargs['chunk_roots_by_depth'])
                self.assertEqual((kwargs['wide_chunk_roots'], kwargs['wide_chunk_min_depth']), (roots, min_depth))

    @torch.inference_mode()
    def test_stage_chain_equals_t27(self):
        """The eager stage chain of every config at R = 32 equals T27's (within 1e-5 and bitwise), and the depth stages
        run the config's group steps."""
        r = 32
        gen = torch.Generator().manual_seed(2830)
        z = torch.randn(r, 1, 192, generator=gen)
        target = torch.randn(r, 192, generator=gen)
        mean = torch.zeros(r, 5, 10)
        std = torch.ones(r, 5, 10)
        eps = torch.randn(r, 300, 5, 10, generator=gen)
        fns, _ = P.make_stage_fns(self.model, 'late', False, True, CPU, **self.timed_kwargs(T27, r))
        ref = P.run_stage_chain(fns, z, target, mean, std, eps)
        for name in EXPECTED_T28:
            roots = DEPTH_ROOTS[name][r]
            with self.subTest(name=name):
                fns, _ = P.make_stage_fns(self.model, 'late', False, True, CPU, **self.timed_kwargs(name, r))
                out, _, groups = spy_chunk_calls(lambda: P.run_stage_chain(fns, z, target, mean, std, eps))
                group_depths = []
                for depth, g in enumerate(roots):
                    if g > 0:
                        group_depths += [depth] * (r // g)
                self.assertEqual([depth for depth, _ in groups], group_depths)
                self.assertEqual(len(out), len(ref))
                for got, want in zip(out, ref):
                    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
                    self.assertTrue(torch.equal(got, want))


if __name__ == '__main__':
    unittest.main()
