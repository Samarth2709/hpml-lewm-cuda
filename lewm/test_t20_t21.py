"""T20 / T21 tests: other chunk sizes for T19 at large R (T20) and per-group conditioning (T21). CPU only.

  - T20: '_wc2' / '_wc8' (g = 2 / 8 from depth 3) and '_wc4d2' / '_wc8d2' (g = 4 / 8 from depth 2) change only
    the two T02 chunk options.
  - T21: '_cc' = T19 + chunk_conditioning=True. The conditioning rows of timesteps 3 and 4 are made per root group,
    right before that group's step. '_wc2_cc' / '_wc8_cc' add it to the T20 options.
The tests check the registry and option checks, that every new config equals T19 within 1e-5 at R = 8 and 16, that
the per-group rows are made once per (group, timestep), and the conditioning GEMM shapes in the runner build.

Run: cd lewm && python -m unittest test_t20_t21 -v
"""
import contextlib
import io
import unittest
from unittest import mock

import torch

import benchmark as B
import cuda_planner as CP
import fast_rollout as FR
import lt_gemm as LT
import model as M
import narrow_gemm as NG
import optimized as O
import profile_request as P
import throughput as T
from cuda_planner import WholeSearchCUDAGraph
from test_t19_merge import Stop, active_setting, fake_cuda_model, fake_summary, fake_tune_report, rollout_options
from test_t19_merge import tree_inputs

T19 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa'
T17_BEST = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17'
T16_BEST = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn'
WC2 = T19 + '_wc2'
WC8 = T19 + '_wc8'
WC4D2 = T19 + '_wc4d2'
WC8D2 = T19 + '_wc8d2'
CC = T19 + '_cc'
WC2_CC = T19 + '_wc2_cc'
WC8_CC = T19 + '_wc8_cc'
# config name -> (base config, extra options, dropped options)
EXPECTED_T20 = {
    WC2: (T19, dict(wide_chunk_roots=2, wide_chunk_min_depth=3), ()),
    WC8: (T19, dict(wide_chunk_roots=8, wide_chunk_min_depth=3), ()),
    WC4D2: (T19, dict(wide_chunk_roots=4, wide_chunk_min_depth=2), ()),
    WC8D2: (T19, dict(wide_chunk_roots=8, wide_chunk_min_depth=2), ()),
}
EXPECTED_T21 = {
    CC: (T19, dict(chunk_conditioning=True), ()),
    WC2_CC: (WC2, dict(chunk_conditioning=True), ()),
    WC8_CC: (WC8, dict(chunk_conditioning=True), ()),
}
NEW = dict(EXPECTED_T20, **EXPECTED_T21)
CHUNK_KEYS = ('wide_chunk_roots', 'wide_chunk_min_depth')
CUT = ('cublaslt', 'cutlass')
# Rows per root of each timestep's hoisted rows in layout 'late' (tree nodes per depth).
LATE_ROWS = (30, 30, 60, 60, 300)
ADALN_WIDTH = 6 * 6 * 192  # the 6 layers' adaLN outputs (6 chunks of 192 each): the hoisted GEMM's N


def full_rollout_options(name):
    """rollout_options of test_t19_merge with the chunk options kept (the rollout_fast keyword arguments)."""
    options = rollout_options(name)
    for key in CHUNK_KEYS:
        options[key] = B.RUNNER_OPTIONS[name][key]
    if B.RUNNER_OPTIONS[name].get('chunk_conditioning'):
        options['chunk_conditioning'] = True
    return options


# --------------------------------------------------------------------------------------------------
# Registry and runner options
# --------------------------------------------------------------------------------------------------

class T20T21ConfigTest(unittest.TestCase):
    def test_tables(self):
        self.assertEqual(B.T20_BASE, T19)
        self.assertIn(T19, B.T19_CONFIGS)
        self.assertEqual(B.T20_CONFIGS, EXPECTED_T20)
        self.assertEqual(B.T21_CONFIGS, EXPECTED_T21)
        for name, (base, extra, dropped) in NEW.items():
            with self.subTest(name=name):
                self.assertEqual(dropped, ())
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                self.assertEqual(B.RUNNER_OPTIONS[name], dict(B.RUNNER_OPTIONS[base], **extra))

    def test_options_written_out(self):
        t19 = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True, wide_chunk_roots=4, wide_chunk_min_depth=3, gemm_backends=CUT, graph_encoder=True,
                   d0_shortcut=True, flat_mod_gather=True, kv_slots=True, splitk_fuse='lt', narrow_gemm='simt',
                   fuse_partials=True, side_norm=True, d2_three_part=True, narrow_rows=192, encoder_fast=True,
                   merged_stream=True, narrow_async=True, window_ahead=True)
        self.assertEqual(B.RUNNER_OPTIONS[T19], t19)  # the base is unchanged
        self.assertEqual(B.RUNNER_OPTIONS[WC2], dict(t19, wide_chunk_roots=2))
        self.assertEqual(B.RUNNER_OPTIONS[WC8], dict(t19, wide_chunk_roots=8))
        self.assertEqual(B.RUNNER_OPTIONS[WC4D2], dict(t19, wide_chunk_min_depth=2))
        self.assertEqual(B.RUNNER_OPTIONS[WC8D2], dict(t19, wide_chunk_roots=8, wide_chunk_min_depth=2))
        self.assertEqual(B.RUNNER_OPTIONS[CC], dict(t19, chunk_conditioning=True))
        self.assertEqual(B.RUNNER_OPTIONS[WC2_CC], dict(t19, wide_chunk_roots=2, chunk_conditioning=True))
        self.assertEqual(B.RUNNER_OPTIONS[WC8_CC], dict(t19, wide_chunk_roots=8, chunk_conditioning=True))

    def test_only_the_chunk_options_differ(self):
        base = B.RUNNER_OPTIONS[T19]
        for name in NEW:
            options = B.RUNNER_OPTIONS[name]
            changed = set()
            for key in set(base) | set(options):
                if base.get(key) != options.get(key):
                    changed.add(key)
            with self.subTest(name=name):
                if name in EXPECTED_T20:
                    self.assertTrue(changed)
                    self.assertTrue(changed <= set(CHUNK_KEYS), changed)
                else:
                    # T21: chunk_conditioning + the chunk options its base (T19 or a T20 config) changed.
                    t21_base = B.RUNNER_OPTIONS[EXPECTED_T21[name][0]]
                    expected = {'chunk_conditioning'}
                    for key in CHUNK_KEYS:
                        if t21_base[key] != base[key]:
                            expected.add(key)
                    self.assertEqual(changed, expected)
        self.assertEqual(B.RUNNER_OPTIONS[WC2_CC]['wide_chunk_roots'], 2)
        self.assertEqual(B.RUNNER_OPTIONS[WC8_CC]['wide_chunk_roots'], 8)

    def test_only_t21_sets_chunk_conditioning(self):
        for name, options in B.RUNNER_OPTIONS.items():
            if name in EXPECTED_T21:
                continue
            self.assertNotIn('chunk_conditioning', options, name)


    def test_names_are_accepted_everywhere(self):
        names = list(NEW)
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
                self.assertEqual(P.config_kind(name), 'cuda_whole_graph')
                self.assertEqual(P.stage_names_for(name), P.GRAPH_ENCODER_STAGES)
        args = T.parse_args(['--output', 'out/tp.json', '--configs'] + names + ['--reference', T19])
        self.assertEqual(args.configs, names)
        args = P.build_parser().parse_args(['--output-dir', 'unused', '--configs'] + names)
        self.assertEqual(args.configs, names)

    def test_runner_constructor(self):
        for name in NEW:
            options = B.RUNNER_OPTIONS[name]
            for r in (1, 4, 8, 16, 32):
                with self.subTest(name=name, r=r):
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
                    self.assertEqual(runner.rollout_impl, 'fast')
                    self.assertTrue(runner.window_ahead)
                    self.assertFalse(runner.slot_share_window)
                    self.assertTrue(runner.merged_stream)
                    self.assertTrue(runner.narrow_async)
                    self.assertEqual(runner.wide_chunk_roots, options['wide_chunk_roots'])
                    self.assertEqual(runner.wide_chunk_min_depth, options['wide_chunk_min_depth'])
                    self.assertEqual(runner.chunk_conditioning, name in EXPECTED_T21)
                    self.assertEqual(runner.gemm_backends, CUT)
        # g must still divide R once R > g.
        for name in (WC8, WC8D2, WC8_CC):
            with self.assertRaisesRegex(ValueError, 'must divide'):
                WholeSearchCUDAGraph(None, layout='late', batch_size=12, **B.RUNNER_OPTIONS[name])
        # T19 itself keeps chunk_conditioning off.
        self.assertFalse(WholeSearchCUDAGraph(None, layout='late', batch_size=8, **B.RUNNER_OPTIONS[T19])
                         .chunk_conditioning)

    def test_chunk_conditioning_checks(self):
        cc = B.RUNNER_OPTIONS[CC]
        with self.assertRaisesRegex(ValueError, 'wide_chunk_roots > 0'):
            WholeSearchCUDAGraph(None, layout='late', batch_size=8, **dict(cc, wide_chunk_roots=0))
        # Every chunk setting is accepted (a no-op at R <= g).
        for roots, min_depth in ((2, 3), (8, 3), (4, 0), (4, 1), (4, 2), (4, 4), (8, 2)):
            WholeSearchCUDAGraph(None, layout='late', batch_size=8,
                                 **dict(cc, wide_chunk_roots=roots, wide_chunk_min_depth=min_depth))
        FR.check_chunk_conditioning_options(False, 0, False)  # off: nothing to check
        FR.check_chunk_conditioning_options(True, 4, True)
        with self.assertRaisesRegex(ValueError, 'hoist'):
            FR.check_chunk_conditioning_options(True, 4, False)
        with self.assertRaisesRegex(ValueError, 'wide_chunk_roots > 0'):
            FR.check_chunk_conditioning_options(True, 0, True)
        with self.assertRaisesRegex(ValueError, 'wide_chunk_roots > 0'):
            FR.check_chunk_conditioning_options(True, True, True)
        with self.assertRaisesRegex(ValueError, 'overlap_conditioning'):
            FR.check_chunk_conditioning_options(True, 4, True, True)
        z = torch.zeros(8, 1, 192)
        actions = torch.zeros(8, 300, 5, 10)
        with torch.inference_mode(), self.assertRaisesRegex(ValueError, 'wide_chunk_roots > 0'):
            FR.rollout_fast(None, z, actions, 'late', chunk_conditioning=True)

    def test_timestep_split(self):
        """Up front: timesteps 0 .. d0-1 (each read by its own unchunked depth); per group: d0 .. 4."""
        self.assertEqual(FR.upfront_timesteps(5, 3), [0, 1, 2])
        self.assertEqual(FR.group_timesteps(5, 3), [3, 4])
        self.assertEqual(FR.upfront_timesteps(5, 2), [0, 1])
        self.assertEqual(FR.group_timesteps(5, 2), [2, 3, 4])
        self.assertEqual(FR.upfront_timesteps(5, 0), [])
        self.assertEqual(FR.group_timesteps(5, 0), [0, 1, 2, 3, 4])
        self.assertEqual(FR.upfront_timesteps(5, 7), [0, 1, 2, 3, 4])
        self.assertEqual(FR.group_timesteps(5, 7), [])

    def test_missing_group_timesteps(self):
        """A depth reads timesteps d-2 .. d; only the per-group ones (>= d0) not yet made are made."""
        row = [None] * 5
        self.assertEqual(FR.missing_group_timesteps(row, 3, 3), [3])
        row[3] = 'made'
        self.assertEqual(FR.missing_group_timesteps(row, 4, 3), [4])
        self.assertEqual(FR.missing_group_timesteps([None] * 5, 4, 3), [3, 4])   # a new store
        self.assertEqual(FR.missing_group_timesteps([None] * 5, 4, 2), [2, 3, 4])
        self.assertEqual(FR.missing_group_timesteps([None] * 5, 0, 0), [0])
        self.assertEqual(FR.missing_group_timesteps(['made'] * 5, 4, 0), [])

    def test_profile_request_records_it(self):
        """The stage functions keep the whole table in their conditioning stage: chunk_conditioning is recorded as
        not reproduced (full_round_fused, the runner's own round, has it)."""
        self.assertIn('chunk_conditioning', P.STAGES_UNMIRRORED_OPTIONS)

    def test_get_runner_and_get_batch_runner(self):
        model = fake_cuda_model()
        for name in NEW:
            with self.subTest(name=name):
                with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
                    runner = B.get_runner(model, name)
                    batch = B.get_batch_runner(model, name, 16)
                self.assertEqual(runner.batch_size, 1)
                self.assertEqual(batch.batch_size, 16)
                self.assertEqual(batch.chunk_conditioning, name in EXPECTED_T21)


# --------------------------------------------------------------------------------------------------
# Rollouts (CPU)
# --------------------------------------------------------------------------------------------------

class RolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def test_new_configs_equal_t19(self):
        """Every new config's options vs the T19 rollout within 1e-5 at R = 8 (g = 8 is a no-op there) and R = 16 (g = 8
        runs two groups). Only GEMM M changes (the same FP32 products, maybe summed in another order on CPU)."""
        for r in (8, 16):
            z, actions = tree_inputs(r, 2000 + r)
            ref = FR.rollout_fast(self.model, z, actions, 'late', **full_rollout_options(T19))
            for name in NEW:
                with self.subTest(r=r, name=name):
                    out = FR.rollout_fast(self.model, z, actions, 'late', **full_rollout_options(name))
                    self.assertEqual(tuple(out.shape), (r, 300, 192))
                    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    @torch.inference_mode()
    def test_no_op_at_small_r(self):
        """R <= g: nothing is chunked, so the g = 8 configs (R = 4 and R = 8) and '_cc' (R = 4, g = 4) run exactly the
        T19 code path: bitwise the T19 rollout. '_wc8_cc' (g = 8) is a no-op at R = 4 and R = 8 too."""
        cases = ((4, (WC8, WC8D2, CC, WC8_CC)), (8, (WC8, WC8D2, WC8_CC)))
        for r, names in cases:
            z, actions = tree_inputs(r, 2100 + r)
            ref = FR.rollout_fast(self.model, z, actions, 'late', **full_rollout_options(T19))
            for name in names:
                with self.subTest(r=r, name=name):
                    self.assertEqual(FR.chunk_group_count(r, B.RUNNER_OPTIONS[name]['wide_chunk_roots']), 1)
                    out = FR.rollout_fast(self.model, z, actions, 'late', **full_rollout_options(name))
                    self.assertTrue(torch.equal(out, ref))

    @torch.inference_mode()
    def test_chunk_conditioning_every_chunk_setting(self):
        """T19 + chunk_conditioning with g = 2 / 4 and every min depth 0-4 vs the same chunking without
        chunk_conditioning (within 1e-5: only the conditioning GEMM M differs) and vs the unchunked T19 rollout (within
        1e-5 for min depth >= 2; chunking depths 0-1 itself changes the GEMM M of every step from depth 0 on, which on
        CPU moved one element by 1.3e-5 at g = 2, with or without chunk_conditioning, so 5e-5 there)."""
        r = 8
        z, actions = tree_inputs(r, 2201)
        options = rollout_options(T19)
        ref = FR.rollout_fast(self.model, z, actions, 'late', **options)
        for roots in (2, 4):
            for min_depth in range(5):
                with self.subTest(roots=roots, min_depth=min_depth):
                    chunked = dict(options, wide_chunk_roots=roots, wide_chunk_min_depth=min_depth)
                    plain = FR.rollout_fast(self.model, z, actions, 'late', **chunked)
                    out = FR.rollout_fast(self.model, z, actions, 'late', chunk_conditioning=True, **chunked)
                    torch.testing.assert_close(out, plain, rtol=1e-5, atol=1e-5)
                    tolerance = 1e-5
                    if min_depth < 2:
                        tolerance = 5e-5
                    torch.testing.assert_close(out, ref, rtol=tolerance, atol=tolerance)

    @torch.inference_mode()
    def test_chunk_conditioning_other_options(self):
        """chunk_conditioning on other option sets (each vs its unchunked twin, within 1e-5): T17 (slot sharing, I32
        merged stream, I21 flat gather, no I38), T16 (I04 merged shared window, no I32), plain hoisting (no flat
        gather), the unmerged shared window, and layout 'independent' (plain window steps at depths 3-4)."""
        r = 8
        cases = [('T17', 'late', rollout_options(T17_BEST)),
                 ('T16', 'late', rollout_options(T16_BEST)),
                 ('hoist_merge', 'late', dict(hoist_conditioning=True, merge_shared_window=True)),
                 ('hoist_shared', 'late', dict(hoist_conditioning=True)),
                 ('hoist_flat', 'late', dict(hoist_conditioning=True, flat_mod_gather=True)),
                 ('independent', 'independent', dict(hoist_conditioning=True, flat_mod_gather=True))]
        for label, layout, options in cases:
            z, actions = tree_inputs(r, 2301, layout)
            ref = FR.rollout_fast(self.model, z, actions, layout, **options)
            for roots, min_depth in ((4, 3), (2, 2), (4, 4)):
                with self.subTest(case=label, roots=roots, min_depth=min_depth):
                    out = FR.rollout_fast(self.model, z, actions, layout, wide_chunk_roots=roots,
                                          wide_chunk_min_depth=min_depth, chunk_conditioning=True, **options)
                    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    @torch.inference_mode()
    def test_mods_merged_stream_rows(self):
        """mods_merged_stream_modulations gathers the same rows, in the same order, as I32's one index_select."""
        r = 4
        _, actions = tree_inputs(r, 2401)
        plan = O.tree_plan('late', 'cpu', batch_size=r)
        tables = FR.get_conditioning_tables(self.model, plan)
        acts = actions.reshape(r * 300, 5, 10)
        table = FR.hoisted_table(self.model, acts, plan, tables)
        mods = FR.split_table(table, tables)
        gather = FR.get_flat_gather(plan)
        flat = FR.merged_stream_modulations(table, gather, 4)
        from_mods = FR.mods_merged_stream_modulations(mods, tables, 4)
        self.assertEqual(len(from_mods), len(flat))
        for layer in range(len(flat)):
            for k in range(FR.CHUNKS):
                self.assertTrue(torch.equal(from_mods[layer][k], flat[layer][k]))

    @torch.inference_mode()
    def test_hoisted_table_timesteps(self):
        """hoisted_table(timesteps=...) gives the rows of those timesteps; upfront_conditioning keeps FlatGather's
        offsets of timesteps 0 .. k-1 (its table is the head of the full table) and None for the others."""
        r = 8
        _, actions = tree_inputs(r, 2501)
        plan = O.tree_plan('late', 'cpu', batch_size=r)
        tables = FR.get_conditioning_tables(self.model, plan)
        acts = actions.reshape(r * 300, 5, 10)
        full = FR.hoisted_table(self.model, acts, plan, tables)
        self.assertEqual(full.shape[0], sum(LATE_ROWS) * r)
        head, mods = FR.upfront_conditioning(self.model, acts, plan, tables, [0, 1, 2])
        rows = sum(LATE_ROWS[:3]) * r
        self.assertEqual(head.shape[0], rows)
        torch.testing.assert_close(head, full[:rows], rtol=1e-5, atol=1e-5)
        self.assertIsNone(mods[3])
        self.assertIsNone(mods[4])
        for t in range(3):
            self.assertEqual(mods[t].shape[0], LATE_ROWS[t] * r)
        self.assertEqual(FR.upfront_conditioning(self.model, acts, plan, tables, []), (None, [None] * 5))
        last = FR.hoisted_table(self.model, acts, plan, tables, timesteps=[4])
        torch.testing.assert_close(last, full[-LATE_ROWS[4] * r:], rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------------------------------
# Spies: the per-group rows are made inside the group loop
# --------------------------------------------------------------------------------------------------

class GroupConditioningSpyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def run_spied(self, r, options):
        """FR.rollout_fast with hoisted_table, group_conditioning and rollout_fast_depth spied.
        Returns (events, made, outer kwargs, group steps, acts, output)."""
        z, actions = tree_inputs(r, 2601)
        acts = actions.reshape(r * 300, 5, 10)
        events = []
        made = {}    # (group, timestep) -> the rows group_conditioning made
        outer = []   # kwargs of the outer (rollout_fast) depth calls
        steps = []   # (depth, group, kwargs) of the group steps
        real_table = FR.hoisted_table
        real_cond = FR.group_conditioning
        real_depth = FR.rollout_fast_depth

        def group_of(group_acts):
            size = group_acts.shape[0]
            for group in range(acts.shape[0] // size):
                if torch.equal(group_acts, acts[group * size:(group + 1) * size]):
                    return group
            raise AssertionError('not a root group of the actions')

        def table_spy(model, acts_in, plan, tables, *args, **kwargs):
            out = real_table(model, acts_in, plan, tables, *args, **kwargs)
            timesteps = kwargs.get('timesteps')
            if timesteps is None:
                timesteps = range(len(plan.counts))  # the full table (as T19)
            events.append(('table', plan.batch_size, list(timesteps), out.shape[0]))
            return out

        def cond_spy(model, group_acts, chunk_plan, chunk_tables, timesteps, **kwargs):
            group = group_of(group_acts)
            events.append(('cond', group, list(timesteps)))
            rows = real_cond(model, group_acts, chunk_plan, chunk_tables, timesteps, **kwargs)
            for t, part in zip(timesteps, rows):
                self.assertNotIn((group, t), made)  # each (group, timestep) once
                made[(group, t)] = part
            return rows

        def depth_spy(model, x, cache, acts_in, depth, plan, **kwargs):
            if 'wide_chunk_roots' in kwargs:
                events.append(('depth', depth))
                outer.append(kwargs)
            else:
                group = group_of(acts_in)
                events.append(('step', depth, group))
                steps.append((depth, group, kwargs))
            return real_depth(model, x, cache, acts_in, depth, plan, **kwargs)

        with (mock.patch.object(FR, 'hoisted_table', side_effect=table_spy),
              mock.patch.object(FR, 'group_conditioning', side_effect=cond_spy),
              mock.patch.object(FR, 'rollout_fast_depth', side_effect=depth_spy)):
            out = FR.rollout_fast(self.model, z, actions, 'late', **options)
        return events, made, outer, steps, acts, out

    def test_rows_are_made_right_before_each_group_step(self):
        """'_cc' at R = 8 (g = 4, two groups, min depth 3): up front one table of timesteps 0-2 (120 rows per root);
        then at depth 3 for each group: its timestep-3 rows, then its step; at depth 4: its timestep-4 rows, then its
        step. Each (group, timestep) is made once; the depth-4 step reuses the group's depth-3 rows."""
        r = 8
        g = 4
        groups = r // g
        options = full_rollout_options(CC)
        self.assertEqual(options['wide_chunk_roots'], g)
        events, made, outer, steps, acts, out = self.run_spied(r, options)
        expected = [('table', r, [0, 1, 2], sum(LATE_ROWS[:3]) * r), ('depth', 0), ('depth', 1), ('depth', 2),
                    ('depth', 3)]
        for group in range(groups):
            expected += [('cond', group, [3]), ('table', g, [3], LATE_ROWS[3] * g), ('step', 3, group)]
        expected.append(('depth', 4))
        for group in range(groups):
            expected += [('cond', group, [4]), ('table', g, [4], LATE_ROWS[4] * g), ('step', 4, group)]
        self.assertEqual(events, expected)
        self.assertEqual(sorted(made), [(0, 3), (0, 4), (1, 3), (1, 4)])

        # The up-front table no longer holds timesteps 3-4: every depth gets the same 120-rows-per-root table.
        table = outer[0]['mod_table']
        self.assertEqual(table.shape[0], sum(LATE_ROWS[:3]) * r)
        for kwargs in outer:
            self.assertIs(kwargs['mod_table'], table)
            self.assertIsNone(kwargs['mods'][3])
            self.assertIsNone(kwargs['mods'][4])
            self.assertTrue(kwargs['chunk_conditioning'])
            self.assertEqual(len(kwargs['group_cond']), groups)
        up_front_mods = outer[0]['mods']

        # The group steps read their own rows from the mods list (no table, no flat indices).
        for depth, group, kwargs in steps:
            with self.subTest(depth=depth, group=group):
                self.assertIsNone(kwargs['mod_table'])
                self.assertIsNone(kwargs['flat_gather'])
                self.assertNotIn('chunk_conditioning', kwargs)
                mods = kwargs['mods']
                self.assertIs(mods[3], made[(group, 3)])
                if depth == 3:
                    self.assertIsNone(mods[4])
                else:
                    self.assertIs(mods[4], made[(group, 4)])
                # timestep 2 (read by depth 4's parents): the group's slice of the up-front rows.
                size = LATE_ROWS[2] * g
                self.assertTrue(torch.equal(mods[2], up_front_mods[2][group * size:(group + 1) * size]))

        # Exact rows: each group's rows equal its rows of the full hoisted table (only the GEMM M differs).
        plan = O.tree_plan('late', 'cpu', batch_size=r)
        tables = FR.get_conditioning_tables(self.model, plan)
        with torch.inference_mode():
            full = FR.split_table(FR.hoisted_table(self.model, acts, plan, tables), tables)
        for (group, t), rows in made.items():
            size = LATE_ROWS[t] * g
            torch.testing.assert_close(rows, full[t][group * size:(group + 1) * size], rtol=1e-5, atol=1e-5)
        for t in range(3):
            torch.testing.assert_close(up_front_mods[t], full[t], rtol=1e-5, atol=1e-5)

    def test_wc2_cc_and_wc8_cc_groups(self):
        """'_wc2_cc' at R = 8 (g = 2, four groups) and '_wc8_cc' at R = 16 (g = 8, two groups): up front one table of
        timesteps 0-2; then each group makes its timestep-3 rows before its depth-3 step and its timestep-4 rows
        before its depth-4 step, once per (group, timestep)."""
        for name, r in ((WC2_CC, 8), (WC8_CC, 16)):
            options = full_rollout_options(name)
            g = options['wide_chunk_roots']
            groups = r // g
            with self.subTest(name=name, r=r):
                events, made, _, _, _, _ = self.run_spied(r, options)
                expected = [('table', r, [0, 1, 2], sum(LATE_ROWS[:3]) * r), ('depth', 0), ('depth', 1), ('depth', 2),
                            ('depth', 3)]
                for group in range(groups):
                    expected += [('cond', group, [3]), ('table', g, [3], LATE_ROWS[3] * g), ('step', 3, group)]
                expected.append(('depth', 4))
                for group in range(groups):
                    expected += [('cond', group, [4]), ('table', g, [4], LATE_ROWS[4] * g), ('step', 4, group)]
                self.assertEqual(events, expected)
                self.assertEqual(len(made), 2 * groups)

    def test_min_depth_2_moves_timestep_2_too(self):
        """g = 4 from depth 2: up front timesteps 0-1; per group timestep 2 (before its depth-2 step, kept for depth
        4), 3 and 4. Without chunk_conditioning nothing is made per group."""
        r = 8
        g = 4
        options = dict(full_rollout_options(WC4D2), chunk_conditioning=True)
        events, made, outer, steps, _, _ = self.run_spied(r, options)
        self.assertEqual(events[0], ('table', r, [0, 1], sum(LATE_ROWS[:2]) * r))
        conds = [event for event in events if event[0] == 'cond']
        self.assertEqual(conds, [('cond', 0, [2]), ('cond', 1, [2]), ('cond', 0, [3]), ('cond', 1, [3]),
                                 ('cond', 0, [4]), ('cond', 1, [4])])
        for depth, group, kwargs in steps:
            if depth == 4:
                self.assertIs(kwargs['mods'][2], made[(group, 2)])
                self.assertIs(kwargs['mods'][3], made[(group, 3)])
        self.assertEqual(len(made), 6)
        events, made, _, _, _, _ = self.run_spied(r, full_rollout_options(WC4D2))
        self.assertEqual(made, {})
        self.assertEqual(events[0], ('table', r, [0, 1, 2, 3, 4], sum(LATE_ROWS) * r))

    def test_no_op_at_r_le_g(self):
        """'_cc' at R = 4 (g = 4): one full table, as T19."""
        events, made, _, steps, _, _ = self.run_spied(4, full_rollout_options(CC))
        self.assertEqual(made, {})
        self.assertEqual(steps, [])
        self.assertEqual(events[0], ('table', 4, [0, 1, 2, 3, 4], sum(LATE_ROWS) * 4))


# --------------------------------------------------------------------------------------------------
# Runner build: the recordings and the compiled round
# --------------------------------------------------------------------------------------------------

class T21RunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def build_until_compile(self, name, r):
        """_build with the tuners and torch.compile mocked; FR.rollout_fast spied (like test_t19_merge).
        Returns (the cem_round given to torch.compile, the recorded GEMM shapes, the kwargs of every eager rollout)."""
        runner = WholeSearchCUDAGraph(self.model, layout='late', batch_size=r, **B.RUNNER_OPTIONS[name])
        runner.effective_gemm_backends = CUT  # no CUTLASS build on CPU
        seen = {}
        compiled = []
        rollouts = []
        real_rollout = FR.rollout_fast

        def rollout_spy(*args, **kwargs):
            rollouts.append(kwargs)
            return real_rollout(*args, **kwargs)

        def tune_spy(shapes, **kwargs):
            seen['shapes'] = list(shapes)
            return fake_tune_report()

        def fake_compile(fn, **kwargs):
            compiled.append(fn)
            raise Stop()

        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', side_effect=tune_spy),
              mock.patch.object(LT, 'tune_partials', return_value=fake_tune_report()),
              mock.patch.object(LT, 'summarize_partials', return_value=fake_summary()),
              mock.patch.object(NG, 'tune_narrow', return_value=dict(fake_tune_report())),
              mock.patch.object(NG, 'summarize_narrow', return_value=fake_summary()),
              mock.patch.object(FR, 'rollout_fast', side_effect=rollout_spy),
              mock.patch.object(CP.torch, 'compile', side_effect=fake_compile),
              contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaises(Stop):
                runner._build(torch.device('cpu'))
        self.assertEqual(active_setting(), ('heuristic', 'burst', LT.DEFAULT_GEMM_BACKENDS, False))  # restored
        return compiled[0], seen['shapes'], rollouts

    def test_recording_has_the_group_conditioning_shapes(self):
        """R = 8, g = 4: the lt_gemm recording of '_cc' has the per-group adaLN GEMMs (M = 60 * 4 for timestep 3 and
        300 * 4 for timestep 4, two of each) and the up-front one (M = 120 * 8), not T19's full-table GEMM
        (M = 480 * 8); every other recorded GEMM is the same as T19's (the steps do not change)."""
        r = 8
        g = 4
        _, cc_shapes, cc_rollouts = self.build_until_compile(CC, r)
        _, t19_shapes, _ = self.build_until_compile(T19, r)
        up_front = LT.GemmShape(sum(LATE_ROWS[:3]) * r, ADALN_WIDTH, 192, True)
        full = LT.GemmShape(sum(LATE_ROWS) * r, ADALN_WIDTH, 192, True)
        group3 = LT.GemmShape(LATE_ROWS[3] * g, ADALN_WIDTH, 192, True)
        group4 = LT.GemmShape(LATE_ROWS[4] * g, ADALN_WIDTH, 192, True)
        self.assertEqual(cc_shapes.count(up_front), 1)
        self.assertEqual(cc_shapes.count(group3), r // g)
        self.assertEqual(cc_shapes.count(group4), r // g)
        self.assertNotIn(full, cc_shapes)
        self.assertEqual(t19_shapes.count(full), 1)
        for shape in (up_front, group3, group4):
            self.assertNotIn(shape, t19_shapes)
        cc_steps = [shape for shape in cc_shapes if shape.n != ADALN_WIDTH]
        t19_steps = [shape for shape in t19_shapes if shape.n != ADALN_WIDTH]
        self.assertEqual(cc_steps, t19_steps)
        self.assertEqual(len(cc_rollouts), 2)  # _tune_gemms, _tune_narrow
        for kwargs in cc_rollouts:
            self.assertTrue(kwargs['chunk_conditioning'])
            self.assertTrue(kwargs['window_ahead'])
            self.assertEqual(kwargs['wide_chunk_roots'], g)
            self.assertEqual(kwargs['wide_chunk_min_depth'], 3)

    @torch.inference_mode()
    def test_cond_lt_group_shapes_are_recorded(self):
        """With cond_lt (I33b) the per-group action-encoder Linears are recorded too (same lt_gemm path)."""
        r = 8
        g = 4
        options = dict(rollout_options(T19), gemm_impl='cublaslt', cond_lt=True, wide_chunk_roots=g,
                       chunk_conditioning=True)
        first = self.model.action_encoder.embed[0]
        second = self.model.action_encoder.embed[2]
        z = torch.zeros(r, 1, 192)
        actions = torch.zeros(r, 300, 5, 10)
        with LT.recording() as shapes:
            FR.rollout_fast(self.model, z, actions, 'late', **options)
        for rows in (sum(LATE_ROWS[:3]) * r, LATE_ROWS[3] * g, LATE_ROWS[4] * g):
            with self.subTest(rows=rows):
                self.assertIn(LT.GemmShape(rows, first.weight.shape[0], first.weight.shape[1], True), shapes)
                self.assertIn(LT.GemmShape(rows, second.weight.shape[0], second.weight.shape[1], True), shapes)
                self.assertIn(LT.GemmShape(rows, ADALN_WIDTH, 192, True), shapes)

    def test_compiled_round_gets_chunk_conditioning(self):
        cem_round, _, _ = self.build_until_compile(CC, 8)

        def rollout_stop(*args, **kwargs):
            raise Stop()

        z = torch.zeros(8, 1, 192)
        target = torch.zeros(8, 192)
        mean = torch.zeros(8, 5, 10)
        std = torch.ones(8, 5, 10)
        eps = torch.zeros(8, 300, 5, 10)
        with torch.inference_mode(), mock.patch.object(FR, 'rollout_fast', side_effect=rollout_stop) as spy:
            with self.assertRaises(Stop):
                cem_round(z, target, mean, std, eps)
        kwargs = spy.call_args.kwargs
        self.assertTrue(kwargs['chunk_conditioning'])
        self.assertTrue(kwargs['window_ahead'])
        self.assertEqual(kwargs['wide_chunk_roots'], 4)
        self.assertIsNotNone(kwargs['chunk_plan'])


if __name__ == '__main__':
    unittest.main()
