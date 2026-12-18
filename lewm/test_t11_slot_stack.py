"""T11 tests: I10 slot sharing combined with T05 (I16 split attention, I17 row-strided GEMMs) and T02 chunking.

CPU: the I16 / I17 options run their CPU fallbacks (reference attention, F.linear). Rollouts at R = 8 with chunking
and slot sharing, with slot sharing only, and with neither agree within 1e-6; each group's slot step gets the
g-root slot maps; rollout_fast builds the chunk slot maps once; the two T11 configs, the runner's _tune_gemms and
compiled round, and profile_request's stage functions.
GPU (CUDA and LEWM_CANDIDATE_TESTS=1): the _wc4_slot runner vs _wc4 at R = 8 (all roots within 1e-5, or the flipped
roots are reported).

Run: cd lewm && python -m unittest test_t11_slot_stack -v
GPU: cd lewm && LEWM_CANDIDATE_TESTS=1 python -m unittest test_t11_slot_stack.SlotStackCudaTest -v
"""
import collections
import contextlib
import io
import os
import types
import unittest
from unittest import mock

import torch

import benchmark as B
import cuda_attention2 as CA2
import cuda_planner as CP
import fast_rollout as FR
import lt_gemm as LT
import model as M
import optimized as O
import profile_request as P
import throughput as T
from cuda_planner import WholeSearchCUDAGraph

GPU_TESTS = torch.cuda.is_available() and os.environ.get('LEWM_CANDIDATE_TESTS') == '1'

SLOT_WC4 = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_slot'
SLOT_PLAIN = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_slot'
BASE_WC4 = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4'
BASE_PLAIN = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy'
# config name -> base config
EXPECTED_T11 = {
    SLOT_WC4: BASE_WC4,
    SLOT_PLAIN: BASE_PLAIN,
}
# The T05 rollout options (I16 + I17 on the merged tree rollout).
T05_OPTIONS = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True)
R = 8
G = 4
# 'late' nodes per root: 30, 30, 60, 60, 300. Slot sharing runs at depth 3 (slot 0 per depth-1 ancestor).
SLOT_DEPTH = 3
# CPU: the chunked / slot rollouts must match the plain one within 1e-6.
CLOSE = dict(rtol=1e-6, atol=1e-6)


def tree_inputs(r, seed, layout='late'):
    """Random z [R, 1, 192] and random actions [R, 300, 5, 10] materialized for `layout`."""
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(r, 1, 192, generator=gen)
    plan = O.TreePlan(layout, 'cpu', batch_size=r)
    actions = plan.materialize(torch.randn(r, 300, 5, 10, generator=gen))
    return z, actions


def rollout_options(name):
    """rollout_fast keyword arguments of a cuda_whole_graph config (graph_encoder only changes the encode)."""
    _, _, use_cuda_attn, use_shared = B.CONFIGS[name]
    options = dict(B.RUNNER_OPTIONS[name])
    options.pop('graph_encoder', None)
    options['use_cuda_attn'] = use_cuda_attn
    options['use_shared_window'] = use_shared
    return options


def recorded_shapes(fn):
    """{GemmShape: calls} of every lt_gemm GEMM that fn() runs (as a Counter)."""
    with LT.recording() as shapes:
        fn()
    return collections.Counter(LT.count_shapes(shapes))


def fake_cuda_model():
    """Stands in for a model in benchmark.get_runner: only parameters() -> one 'cuda' device is used."""
    param = types.SimpleNamespace(device='cuda:0')
    return types.SimpleNamespace(parameters=lambda: iter([param]))


def fake_tune_report():
    """What the mocked lt_gemm.tune_shapes returns (enough for summarize_report)."""
    weighted = dict(default_us=1.0, chosen_us=1.0, speedup=1.0)
    return dict(shapes=[], weighted=weighted, path='/tmp/fake.json', tune_seconds=0.0,
                compute_type='CUBLAS_COMPUTE_32F')


def plans_and_maps():
    """(R-root plan, g-root chunk plan, R-root slot maps, chunk slot maps) of layout 'late' on CPU."""
    plan = O.tree_plan('late', 'cpu', batch_size=R)
    chunk_plan = FR.get_chunk_plan(plan, G)
    return plan, chunk_plan, FR.get_slot_share_maps(plan), FR.get_slot_share_maps(chunk_plan)


class Stop(Exception):
    pass


# --------------------------------------------------------------------------------------------------
# Rollouts (CPU)
# --------------------------------------------------------------------------------------------------

class SlotStackRolloutTest(unittest.TestCase):
    """Chunked + slot, unchunked + slot and plain rollouts with the T05 options at R = 8 (g = 4)."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def test_chunked_slot_matches_unchunked_slot_and_plain(self):
        model = self.model
        z, actions = tree_inputs(R, 1101)
        # The config options: T05 (+ T02 g = 4) + slot sharing.
        chunked_options = rollout_options(SLOT_WC4)
        self.assertEqual(chunked_options['wide_chunk_roots'], G)
        self.assertTrue(chunked_options['slot_share_window'])
        slot_options = rollout_options(SLOT_PLAIN)
        self.assertNotIn('wide_chunk_roots', slot_options)
        plain_options = rollout_options(BASE_PLAIN)
        self.assertNotIn('slot_share_window', plain_options)
        for options in (chunked_options, slot_options, plain_options):
            self.assertEqual(options['attn_impl'], 'triton_split')
            self.assertTrue(options['lt_nocopy'])
            self.assertEqual(options['gemm_impl'], 'cublaslt')

        plain = FR.rollout_fast(model, z, actions, 'late', **plain_options)
        slot = FR.rollout_fast(model, z, actions, 'late', **slot_options)
        chunked = FR.rollout_fast(model, z, actions, 'late', **chunked_options)
        self.assertEqual(tuple(chunked.shape), (R, 300, 192))
        torch.testing.assert_close(slot, plain, **CLOSE)
        torch.testing.assert_close(chunked, slot, **CLOSE)
        torch.testing.assert_close(chunked, plain, **CLOSE)
        for root in range(R):
            diff = float((chunked[root] - plain[root]).abs().max())
            self.assertLessEqual(diff, 1e-6, f'root {root}')
        # And the plain T05 rollout is still the optimized.rollout result.
        reference = O.rollout(model, z, actions, 'late', raw_ops=True)
        torch.testing.assert_close(plain, reference, rtol=1e-5, atol=1e-5)

    @torch.inference_mode()
    def test_other_chunk_min_depths(self):
        """Min depth 0: every depth chunked (the prefix cache too). Min depth 4: depth 3 runs unchunked with the
        R-root slot maps, depth 4 in groups."""
        model = self.model
        z, actions = tree_inputs(R, 1102)
        ref = FR.rollout_fast(model, z, actions, 'late', slot_share_window=True, **T05_OPTIONS)
        for min_depth in (0, 4):
            with self.subTest(min_depth=min_depth):
                out = FR.rollout_fast(model, z, actions, 'late', slot_share_window=True, wide_chunk_roots=G,
                                      wide_chunk_min_depth=min_depth, **T05_OPTIONS)
                torch.testing.assert_close(out, ref, **CLOSE)

    @torch.inference_mode()
    def test_unmerged_shared_window_and_torch_gemms(self):
        """Slot sharing + chunking also with the unmerged shared window and with plain torch GEMMs (R = 4, g = 2)."""
        model = self.model
        z, actions = tree_inputs(4, 1103)
        cases = (
            dict(hoist_conditioning=True, merge_shared_window=False, attn_impl='triton_split'),
            dict(hoist_conditioning=True, merge_shared_window=True),
        )
        for options in cases:
            with self.subTest(**options):
                ref = FR.rollout_fast(model, z, actions, 'late', **options)
                out = FR.rollout_fast(model, z, actions, 'late', slot_share_window=True, wide_chunk_roots=2,
                                      **options)
                torch.testing.assert_close(out, ref, **CLOSE)

    @torch.inference_mode()
    def test_chunked_slot_step_uses_the_chunk_plan_maps(self):
        """Spies: each group's slot step gets get_slot_share_maps(chunk_plan)[3] and the I16 / I17 options; every
        attention is the split op and the merged slot GEMM has the rows of one 4-root group."""
        model = self.model
        z = torch.zeros(R, 1, 192)
        actions = torch.zeros(R, 300, 5, 10)
        _, _, full_maps, chunk_maps = plans_and_maps()
        chunk_ancestor, chunk_representative = chunk_maps[SLOT_DEPTH]

        steps = []
        real_step = FR.fast_slot_window_step

        def step_spy(model_in, x, slot0_mods, later_mods, ancestor, representative, **kwargs):
            steps.append(dict(x_rows=x.shape[0], slot0_rows=slot0_mods[0][0].shape[0],
                              later_rows=later_mods[0][0].shape[0], ancestor=ancestor,
                              representative=representative, kwargs=kwargs))
            return real_step(model_in, x, slot0_mods, later_mods, ancestor, representative, **kwargs)

        gemms = []
        real_linear = LT.linear

        def linear_spy(x, weight, bias=None, row_strided=False):
            gemms.append((x.numel() // x.shape[-1], weight.shape[0], row_strided))
            return real_linear(x, weight, bias, row_strided=row_strided)

        native = AssertionError('native attention in a triton_split rollout')
        with (mock.patch.object(FR, 'fast_slot_window_step', side_effect=step_spy),
              mock.patch.object(LT, 'linear', side_effect=linear_spy),
              mock.patch.object(CA2, 'attend_split', side_effect=CA2.attend_split) as split_spy,
              mock.patch.object(CA2, 'attend_merged', side_effect=CA2.attend_merged) as merged_spy,
              mock.patch.object(O, 'short_attention', side_effect=native),
              mock.patch.object(O, 'single_query_attention', side_effect=native)):
            FR.rollout_fast(model, z, actions, 'late', slot_share_window=True, wide_chunk_roots=G, **T05_OPTIONS)

        # One slot step per 4-root group, each with the chunk plan's maps (the same cached tensors).
        self.assertEqual(len(steps), R // G)
        for step in steps:
            self.assertIs(step['ancestor'], chunk_ancestor)
            self.assertIs(step['representative'], chunk_representative)
            self.assertEqual(step['x_rows'], 60 * G)
            self.assertEqual(step['slot0_rows'], 30 * G)
            self.assertEqual(step['later_rows'], 60 * G)
            self.assertEqual(step['kwargs']['attn_impl'], 'triton_split')
            self.assertEqual(step['kwargs']['gemm_impl'], FR.LT_ROWS)
            self.assertFalse(step['kwargs']['use_cuda_attn'])
        # Root-major: group k's maps are the R-root maps of its rows, shifted to the group's own rows.
        full_ancestor, full_representative = full_maps[SLOT_DEPTH]
        self.assertEqual(tuple(chunk_ancestor.shape), (60 * G,))
        self.assertEqual(tuple(chunk_representative.shape), (30 * G,))
        self.assertEqual(tuple(full_ancestor.shape), (60 * R,))
        for group in range(R // G):
            node_rows = slice(group * 60 * G, (group + 1) * 60 * G)
            slot_rows = slice(group * 30 * G, (group + 1) * 30 * G)
            self.assertTrue(torch.equal(full_ancestor[node_rows] - group * 30 * G, chunk_ancestor))
            self.assertTrue(torch.equal(full_representative[slot_rows] - group * 60 * G, chunk_representative))

        # Depth 3 per group: 5 causal 3-slot blocks + the last block's single query, 4-root sized.
        window_rows = set()
        for call in split_spy.call_args_list:
            q = call.args[0]
            if q.shape[2] == 3:
                window_rows.add(q.shape[0])
        self.assertEqual(window_rows, {60 * G})
        # Depth 4 is unchanged: one attend_merged per non-last block and group.
        self.assertEqual(merged_spy.call_count, 5 * (R // G))

        # The merged slot to_qkv GEMM: 120 slot-0 rows + 240 x 2 = 600 rows per group.
        qkv_rows = collections.Counter()
        for rows, width, _ in gemms:
            if width == 3072:
                qkv_rows[rows] += 1
        self.assertEqual(qkv_rows[150 * G], 6 * (R // G))
        self.assertNotIn(150 * R, qkv_rows)   # not all 8 roots at once
        self.assertNotIn(180 * G, qkv_rows)   # not the plain window step of a group
        # Only the hoisted adaLN GEMM (all roots at once) keeps the plain op; the rest are row-strided (I17).
        flags = []
        for _, _, row_strided in gemms:
            flags.append(row_strided)
        self.assertEqual(flags.count(False), 1)

    @torch.inference_mode()
    def test_rollout_passes_the_chunk_slot_maps(self):
        """rollout_fast builds the chunk slot maps once and passes them to every depth; the group steps get them
        as slot_maps. Without slot sharing the group steps get none."""
        model = self.model
        z = torch.zeros(R, 1, 192)
        actions = torch.zeros(R, 300, 5, 10)
        _, chunk_plan, full_maps, chunk_maps = plans_and_maps()
        for slot in (True, False):
            calls = []
            real_depth = FR.rollout_fast_depth

            def depth_spy(*args, **kwargs):
                calls.append(kwargs)
                return real_depth(*args, **kwargs)

            with mock.patch.object(FR, 'rollout_fast_depth', side_effect=depth_spy):
                FR.rollout_fast(model, z, actions, 'late', slot_share_window=slot, wide_chunk_roots=G, **T05_OPTIONS)
            outer = []
            groups = []
            for kwargs in calls:
                if 'wide_chunk_roots' in kwargs:
                    outer.append(kwargs)
                else:
                    groups.append(kwargs)
            with self.subTest(slot=slot):
                self.assertEqual(len(outer), 5)
                self.assertEqual(len(groups), 2 * (R // G))  # depths 3 and 4
                for kwargs in outer:
                    self.assertIs(kwargs['chunk_plan'], chunk_plan)
                    if slot:
                        self.assertIs(kwargs['chunk_slot_maps'], chunk_maps)
                        self.assertIs(kwargs['slot_maps'], full_maps)
                    else:
                        self.assertIsNone(kwargs['chunk_slot_maps'])
                        self.assertIsNone(kwargs['slot_maps'])
                for kwargs in groups:
                    self.assertEqual(kwargs['slot_share_window'], slot)
                    if slot:
                        self.assertIs(kwargs['slot_maps'], chunk_maps)
                    else:
                        self.assertIsNone(kwargs['slot_maps'])

    @torch.inference_mode()
    def test_rollout_depth_builds_the_chunk_slot_maps(self):
        """A chunked depth without chunk_slot_maps builds get_slot_share_maps(chunk_plan) itself."""
        model = self.model
        plan, chunk_plan, _, chunk_maps = plans_and_maps()
        tables = FR.get_conditioning_tables(model, plan)
        acts = torch.zeros(R * 300, 5, 10)
        mods = FR.hoisted_conditioning(model, acts, plan, tables, gemm_impl='cublaslt')
        x = torch.zeros(60 * R, 3, 192)  # the depth-3 latent windows of every root
        built = []
        real_get = FR.get_slot_share_maps

        def get_spy(plan_in):
            built.append(plan_in.batch_size)
            return real_get(plan_in)

        seen = []
        real_step = FR.fast_slot_window_step

        def step_spy(model_in, x_in, slot0_mods, later_mods, ancestor, representative, **kwargs):
            seen.append(ancestor)
            return real_step(model_in, x_in, slot0_mods, later_mods, ancestor, representative, **kwargs)

        with (mock.patch.object(FR, 'get_slot_share_maps', side_effect=get_spy),
              mock.patch.object(FR, 'fast_slot_window_step', side_effect=step_spy)):
            _, _, pred = FR.rollout_fast_depth(model, x, None, acts, SLOT_DEPTH, plan, mods=mods, tables=tables,
                                               slot_share_window=True, wide_chunk_roots=G, chunk_plan=chunk_plan,
                                               merge_shared_window=True, gemm_impl='cublaslt',
                                               attn_impl='triton_split', lt_nocopy=True)
        self.assertEqual(tuple(pred.shape), (60 * R, 1, 192))
        self.assertIn(G, built)
        self.assertEqual(len(seen), R // G)
        for ancestor in seen:
            self.assertIs(ancestor, chunk_maps[SLOT_DEPTH][0])


# --------------------------------------------------------------------------------------------------
# Registry, runner and profile_request (CPU)
# --------------------------------------------------------------------------------------------------

class T11ConfigTest(unittest.TestCase):
    """The two T11 configs, the runner constructor, get_batch_runner, the tuning rollout, the compiled round's
    slot maps and profile_request's stages."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def test_t11_table_and_options(self):
        self.assertEqual(B.T11_CONFIGS, EXPECTED_T11)
        for name, base in EXPECTED_T11.items():
            with self.subTest(name=name):
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                expected = dict(B.RUNNER_OPTIONS[base])
                expected['slot_share_window'] = True
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)
                self.assertNotIn('slot_share_window', B.RUNNER_OPTIONS[base])  # the base config is unchanged
                options = B.RUNNER_OPTIONS[name]
                self.assertEqual(options['gemm_impl'], 'cublaslt')
                self.assertEqual(options['attn_impl'], 'triton_split')
                self.assertTrue(options['lt_nocopy'])
                self.assertTrue(options['merge_shared_window'])
                self.assertTrue(options['hoist_conditioning'])
                self.assertNotIn('gemm_backends', options)
                self.assertNotIn('lt_gelu_epilogue', options)
                self.assertNotIn(name, B.DEFAULT_CUDA_CONFIGS)
                self.assertFalse(B.uses_graph_encoder(name))
                self.assertEqual(B.concurrent_parts(name), 0)
                self.assertEqual(B.config_layout(name), 'late')
                self.assertEqual(B.single_request_twin(name), name)
                self.assertEqual(T.check_layout(name), 'late')
                self.assertIn(name, T.sweep_choices())
                self.assertEqual(P.config_kind(name), 'cuda_whole_graph')
        wc4 = B.RUNNER_OPTIONS[SLOT_WC4]
        self.assertEqual((wc4['wide_chunk_roots'], wc4['wide_chunk_min_depth']), (G, 3))
        self.assertNotIn('wide_chunk_roots', B.RUNNER_OPTIONS[SLOT_PLAIN])


    def test_runner_options(self):
        for name in EXPECTED_T11:
            options = B.RUNNER_OPTIONS[name]
            for r in (1, 4, 8, 16):
                with self.subTest(name=name, r=r):
                    # The constructor only validates and stores its arguments, so no model is needed.
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
                    self.assertTrue(runner.slot_share_window)
                    self.assertEqual(runner.wide_chunk_roots, options.get('wide_chunk_roots', 0))
                    self.assertEqual(runner.attn_impl, 'triton_split')
                    self.assertTrue(runner.lt_nocopy)
                    self.assertEqual(runner.rollout_impl, 'fast')
        # R must still be a multiple of g once R > g.
        with self.assertRaisesRegex(ValueError, 'wide_chunk_roots'):
            WholeSearchCUDAGraph(None, layout='late', batch_size=6, **B.RUNNER_OPTIONS[SLOT_WC4])
        # Slot sharing still needs hoisted conditioning, chunking or not.
        options = dict(B.RUNNER_OPTIONS[SLOT_WC4])
        options['hoist_conditioning'] = False
        with self.assertRaises(ValueError):
            WholeSearchCUDAGraph(None, layout='late', batch_size=8, **options)

    def test_get_batch_runner(self):
        model = fake_cuda_model()
        for name, base in EXPECTED_T11.items():
            with self.subTest(name=name):
                with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
                    runner = B.get_batch_runner(model, name, R)
                    base_runner = B.get_batch_runner(model, base, R)
                self.assertIsInstance(runner, WholeSearchCUDAGraph)
                self.assertTrue(runner.slot_share_window)
                self.assertFalse(base_runner.slot_share_window)
                self.assertEqual(runner.wide_chunk_roots, base_runner.wide_chunk_roots)
                self.assertEqual(runner.batch_size, R)

    @torch.inference_mode()
    def test_tuning_rollout_records_the_chunked_slot_shapes(self):
        """_tune_gemms (tune_shapes mocked) of the _wc4_slot runner at R = 8: its eager rollout gets slot sharing,
        the I16 / I17 options and the chunk options; the tuned slot shape is that of a 4-root group."""
        model = self.model
        plan = O.tree_plan('late', 'cpu', batch_size=R)
        tables = FR.get_conditioning_tables(model, plan)
        z = torch.zeros(R, 1, 192)
        actions = torch.zeros(R, 300, 5, 10)

        def chunked():
            FR.rollout_fast(model, z, actions, 'late', slot_share_window=True, wide_chunk_roots=G, **T05_OPTIONS)

        expected = recorded_shapes(chunked)
        runner = WholeSearchCUDAGraph(model, layout='late', batch_size=R, **B.RUNNER_OPTIONS[SLOT_WC4])
        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', return_value=fake_tune_report()) as tune,
              mock.patch.object(FR, 'rollout_fast', wraps=FR.rollout_fast) as rollout_spy,
              contextlib.redirect_stdout(io.StringIO())):
            runner._tune_gemms(torch.device('cpu'), plan, tables)
        kwargs = rollout_spy.call_args.kwargs
        self.assertTrue(kwargs['slot_share_window'])
        self.assertEqual(kwargs['wide_chunk_roots'], G)
        self.assertEqual(kwargs['attn_impl'], 'triton_split')
        self.assertTrue(kwargs['lt_nocopy'])
        shapes = collections.Counter(LT.count_shapes(tune.call_args.args[0]))
        self.assertEqual(shapes, expected)
        # The merged slot to_qkv of a 4-root group: 120 + 240 x 2 = 600 rows, called by 2 groups x 6 blocks.
        self.assertEqual(shapes[LT.GemmShape(150 * G, 3072, 192, False)], 6 * (R // G))
        self.assertNotIn(LT.GemmShape(180 * G, 3072, 192, False), shapes)   # no plain depth-3 window step
        self.assertNotIn(LT.GemmShape(150 * R, 3072, 192, False), shapes)   # not all 8 roots at once

    def test_compiled_round_gets_the_chunk_slot_maps(self):
        """_build (torch.compile mocked): the round passes get_slot_share_maps(chunk_plan) as chunk_slot_maps, the
        R-root maps as slot_maps, both built eagerly before the compile."""
        model = self.model
        _, chunk_plan, full_maps, chunk_maps = plans_and_maps()
        compiled = []

        def fake_compile(fn, **kwargs):
            compiled.append(fn)
            raise Stop()

        runner = WholeSearchCUDAGraph(model, layout='late', batch_size=R, **B.RUNNER_OPTIONS[SLOT_WC4])
        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', return_value=fake_tune_report()),
              mock.patch.object(CP.torch, 'compile', side_effect=fake_compile),
              contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaises(Stop):
                runner._build(torch.device('cpu'))
        self.assertEqual(len(compiled), 1)
        cem_round = compiled[0]

        def rollout_stop(*args, **kwargs):
            raise Stop()

        z = torch.zeros(R, 1, 192)
        target = torch.zeros(R, 192)
        mean = torch.zeros(R, 5, 10)
        std = torch.ones(R, 5, 10)
        eps = torch.zeros(R, 300, 5, 10)
        with torch.inference_mode(), mock.patch.object(FR, 'rollout_fast', side_effect=rollout_stop) as spy:
            with self.assertRaises(Stop):
                cem_round(z, target, mean, std, eps)
        kwargs = spy.call_args.kwargs
        self.assertTrue(kwargs['slot_share_window'])
        self.assertIs(kwargs['chunk_plan'], chunk_plan)
        self.assertIs(kwargs['chunk_slot_maps'], chunk_maps)
        self.assertIs(kwargs['slot_maps'], full_maps)
        self.assertEqual(kwargs['wide_chunk_roots'], G)

    @torch.inference_mode()
    def test_stage_fns_with_slot_and_chunking_match_unchunked(self):
        """profile_request.make_stage_fns with slot sharing, I16 / I17 and g = 4 at R = 8: same chain output as the
        unchunked slot stages; the chunked depth stages pass the chunk plan's slot maps."""
        model = self.model
        cpu = torch.device('cpu')
        _, _, _, chunk_maps = plans_and_maps()
        gen = torch.Generator().manual_seed(1104)
        z = torch.randn(R, 1, 192, generator=gen)
        target = torch.randn(R, 192, generator=gen)
        mean = torch.zeros(R, 5, 10)
        std = torch.ones(R, 5, 10)
        eps = torch.randn(R, 300, 5, 10, generator=gen)
        options = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', batch_size=R,
                       attn_impl='triton_split', lt_nocopy=True, slot_share_window=True)
        plain_fns, _ = P.make_stage_fns(model, 'late', False, True, cpu, **options)
        ref = P.run_stage_chain(plain_fns, z, target, mean, std, eps)
        chunked_fns, _ = P.make_stage_fns(model, 'late', False, True, cpu, wide_chunk_roots=G, **options)
        with mock.patch.object(FR, 'rollout_fast_depth', wraps=FR.rollout_fast_depth) as depth_spy:
            out = P.run_stage_chain(chunked_fns, z, target, mean, std, eps)
        for got, want in zip(out, ref):
            torch.testing.assert_close(got, want, **CLOSE)
        stage_calls = []
        for call in depth_spy.call_args_list:
            if 'wide_chunk_roots' in call.kwargs:
                stage_calls.append(call.kwargs)
        self.assertEqual(len(stage_calls), 5)
        for kwargs in stage_calls:
            self.assertIs(kwargs['chunk_slot_maps'], chunk_maps)


# --------------------------------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------------------------------

@unittest.skipUnless(GPU_TESTS, 'needs CUDA and LEWM_CANDIDATE_TESTS=1')
class SlotStackCudaTest(unittest.TestCase):
    """T11 on CUDA: the _wc4_slot runner (capture + replay) vs its base config _wc4 at R = 8."""

    @classmethod
    def setUpClass(cls):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cls.model = M.load_model('cuda')

    def test_slot_wc4_runner_at_r8(self):
        r = R
        _, pixels, goals, seeds = B.batch_inputs(12, 47, r)
        with (torch._dynamo.config.patch(recompile_limit=B.BATCH_SWEEP_RECOMPILE_LIMIT),
              mock.patch.dict(B._RUNNER_CACHE, {})):
            base_runner = B.get_batch_runner(self.model, BASE_WC4, r)
            base_out = base_runner.request(pixels, goals, seeds)
            runner = B.get_batch_runner(self.model, SLOT_WC4, r)
            out = runner.request(pixels, goals, seeds)
            base_again = base_runner.request(pixels, goals, seeds)
        self.assertTrue(runner.slot_share_window)
        self.assertEqual(runner.wide_chunk_roots, G)
        self.assertEqual(runner.attn_impl, 'triton_split')
        self.assertTrue(runner.lt_nocopy)
        # The tuned slot to_qkv shape is that of a 4-root group (600 rows), not the plain window step (720).
        chosen = runner.lt_report['chosen']
        self.assertIn('M600_N3072_K192_nobias', chosen)
        self.assertNotIn('M720_N3072_K192_nobias', chosen)
        print(f"\n[t11] per round: base {base_runner.lt_report['weighted']['chosen_us']:.1f} us, slot "
              f"{runner.lt_report['weighted']['chosen_us']:.1f} us (tuned GEMM time)", flush=True)
        for key in CP.OUTPUT_KEYS:
            self.assertTrue(torch.equal(base_out[key], base_again[key]), key)
        self.assertEqual(tuple(out['actions'].shape), (r, M.HORIZON, M.ACTION_DIM))
        self.assertTrue(bool(torch.isfinite(out['actions']).all()))
        flips = []
        for root in range(r):
            diff = float((out['actions'][root] - base_out['actions'][root]).abs().max())
            cost_diff = float((out['cost'][root] - base_out['cost'][root]).abs().max())
            print(f'[t11] R={r} root {root}: actions max abs diff {diff:.3e}, cost {cost_diff:.3e}', flush=True)
            if diff > 1e-5:
                flips.append(root)
        if flips:
            print(f'[t11] FLIPS: roots {flips} differ by more than 1e-5 ({SLOT_WC4} vs {BASE_WC4}; GEMM rounding of '
                  f'the merged slot rows can flip a near-tied elite)', flush=True)
        else:
            print(f'[t11] all {r} roots within 1e-5', flush=True)
        # A flip is reported, not failed; most roots flipping would mean wrong slot maps, not a rounding flip.
        self.assertLessEqual(len(flips), r // 2, f'flipped roots {flips}')


if __name__ == '__main__':
    unittest.main()
