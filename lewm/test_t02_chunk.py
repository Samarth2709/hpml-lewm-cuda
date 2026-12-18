"""T02 / T04 / T05 tests: the wide (window) depths run in groups of roots (fast_rollout wide_chunk_roots).

CPU: the chunked rollout equals the unchunked one at R = 4 (several layouts, GEMM backends and min depths); each
chunked depth runs the g-root GEMM shapes; the group index maps match the g-root plan; R % g != 0 is rejected and
R <= g is a no-op. The T04 and T05 configs (graph_encoder, attn_impl='triton_split', lt_nocopy) are registered,
equal the unchunked rollout within 1e-6, and pass their options to every group step.
CUDA (LEWM_CANDIDATE_TESTS=1): the _wc2 runner at R = 4 and the T04 _enc_merge_lt_wc4_tattn runner at R = 8 vs
optimized_tree_cuda_cond_merge_lt.

Run: cd lewm && python -m unittest test_t02_chunk -v
CUDA: cd lewm && LEWM_CANDIDATE_TESTS=1 python -m unittest test_t02_chunk.ChunkedRunnerCudaTest -v
"""
import collections
import contextlib
import io
import os
import types
import unittest
from unittest import mock

import torch

import fast_rollout as FR
import lt_gemm as LT
import model as M
import optimized as O

BASE_CONFIG = 'optimized_tree_cuda_cond_merge_lt'
WC2_CONFIG = 'optimized_tree_cuda_cond_merge_lt_wc2'
# config name -> (wide_chunk_roots, wide_chunk_min_depth)
T02_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_wc1': (1, 3),
    'optimized_tree_cuda_cond_merge_lt_wc2': (2, 3),
    'optimized_tree_cuda_cond_merge_lt_wc4': (4, 3),
    'optimized_tree_cuda_cond_merge_lt_wc2d4': (2, 4),
}
# T04: config name -> (graph_encoder, use_cuda_attn, wide_chunk_roots, wide_chunk_min_depth)
T04_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_wc8': (False, False, 8, 3),
    'optimized_tree_cuda_cond_merge_lt_wc4d4': (False, False, 4, 4),
    'optimized_tree_cuda_cond_merge_lt_wc8d4': (False, False, 8, 4),
    'optimized_tree_cuda_cond_enc_merge_lt_wc2': (True, False, 2, 3),
    'optimized_tree_cuda_cond_enc_merge_lt_wc4': (True, False, 4, 3),
    'optimized_tree_cuda_cond_enc_merge_lt_wc8': (True, False, 8, 3),
    'optimized_tree_cuda_cond_enc_merge_lt_wc4d4': (True, False, 4, 4),
    'optimized_tree_cuda_cond_enc_merge_lt_wc4_tattn': (True, True, 4, 3),
    'optimized_tree_cuda_cond_enc_merge_lt_wc8_tattn': (True, True, 8, 3),
}
ENC_BEST = 'optimized_tree_cuda_cond_enc_merge_lt'
ENC_TATTN = 'optimized_tree_cuda_cond_enc_merge_lt_tattn'
WC4_TATTN_CONFIG = 'optimized_tree_cuda_cond_enc_merge_lt_wc4_tattn'
# T05: L11's best (I16 attn_impl='triton_split' + I17 lt_nocopy) in the batched setting, with T02 chunking.
L11_BEST = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy'
# config name -> (graph_encoder, wide_chunk_roots, wide_chunk_min_depth); wide_chunk_roots 0 = no chunking.
T05_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy': (False, 0, 3),
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4': (False, 4, 3),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4': (True, 4, 3),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc8': (True, 8, 3),
}
T05_NOENC = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy'
T05_NOENC_WC4 = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4'
# The I16 / I17 rollout options (gemm_impl='cublaslt' runs F.linear on CPU, attend_split its CPU reference).
SPLIT_NOCOPY = dict(hoist_conditioning=True, gemm_impl='cublaslt', attn_impl='triton_split', lt_nocopy=True)
# CPU: the chunked rollout must match the unchunked one within 1e-6.
CLOSE = dict(rtol=1e-6, atol=1e-6)


def tree_inputs(r, gen, layout='late'):
    """Random z [R, 1, 192] and random actions [R, 300, 5, 10] materialized for `layout`."""
    z = torch.randn(r, 1, 192, generator=gen)
    plan = O.TreePlan(layout, 'cpu', batch_size=r)
    actions = plan.materialize(torch.randn(r, 300, 5, 10, generator=gen))
    return z, actions


def recorded_shapes(fn):
    """{GemmShape: calls} of every lt_gemm GEMM that fn() runs (as a Counter)."""
    with LT.recording() as shapes:
        fn()
    return collections.Counter(LT.count_shapes(shapes))


def shapes_by_depth(model, r, merge):
    """GEMM shapes of one unchunked 'cublaslt' rollout at R roots: (conditioning shapes, [shapes of depth d])."""
    plan = O.tree_plan('late', 'cpu', batch_size=r)
    tables = FR.get_conditioning_tables(model, plan)
    z = torch.zeros(r, 1, 192)
    acts = torch.zeros(r * 300, 5, 10)
    mods = []

    def conditioning():
        mods.extend(FR.hoisted_conditioning(model, acts, plan, tables, gemm_impl='cublaslt'))

    cond_shapes = recorded_shapes(conditioning)
    state = dict(x=O.rollout_start(z, plan), cache=None)
    depth_shapes = []
    for depth in range(len(plan.counts)):
        def one_depth():
            x, cache, _ = FR.rollout_fast_depth(model, state['x'], state['cache'], acts, depth, plan, mods=mods,
                                                tables=tables, merge_shared_window=merge, gemm_impl='cublaslt')
            state['x'] = x
            state['cache'] = cache

        depth_shapes.append(recorded_shapes(one_depth))
    return cond_shapes, depth_shapes


def rollout_options(name):
    """rollout_fast keyword arguments of a cuda_whole_graph config (graph_encoder only changes the encode)."""
    import benchmark as B
    _, _, use_cuda_attn, use_shared = B.CONFIGS[name]
    options = dict(B.RUNNER_OPTIONS[name])
    options.pop('graph_encoder', None)
    options['use_cuda_attn'] = use_cuda_attn
    options['use_shared_window'] = use_shared
    return options


def recorded_attention(fn):
    """[(use_cuda_attn, query rows)] of every optimized.short_attention / single_query_attention call of fn()."""
    calls = []
    real_short = O.short_attention
    real_single = O.single_query_attention

    def short(q, k, v, *args, **kwargs):
        calls.append((kwargs.get('use_cuda_attn', False), q.shape[0]))
        return real_short(q, k, v, *args, **kwargs)

    def single(q, k, v, *args, **kwargs):
        calls.append((kwargs.get('use_cuda_attn', False), q.shape[0]))
        return real_single(q, k, v, *args, **kwargs)

    with (mock.patch.object(O, 'short_attention', short),
          mock.patch.object(O, 'single_query_attention', single)):
        fn()
    return calls


def fake_cuda_model():
    """Stands in for a model in benchmark.get_runner: only parameters() -> one 'cuda' device is used."""
    param = types.SimpleNamespace(device='cuda:0')
    return types.SimpleNamespace(parameters=lambda: iter([param]))


def row_counts(shapes):
    """The set of GEMM row counts M in a {GemmShape: calls} dict."""
    rows = set()
    for shape in shapes:
        rows.add(shape.m)
    return rows


class ChunkedRolloutTest(unittest.TestCase):
    """fast_rollout.rollout_fast with wide_chunk_roots vs the unchunked rollout on CPU."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def test_chunked_matches_unchunked(self):
        gen = torch.Generator().manual_seed(201)
        z, actions = tree_inputs(4, gen)
        for merge in (True, False):
            ref = FR.rollout_fast(self.model, z, actions, 'late', merge_shared_window=merge, gemm_impl='torch')
            for roots in (1, 2, 4):
                for min_depth in (3, 4):
                    with self.subTest(merge=merge, roots=roots, min_depth=min_depth):
                        out = FR.rollout_fast(self.model, z, actions, 'late', merge_shared_window=merge,
                                              gemm_impl='torch', wide_chunk_roots=roots,
                                              wide_chunk_min_depth=min_depth)
                        self.assertEqual(tuple(out.shape), (4, 300, 192))
                        torch.testing.assert_close(out, ref, **CLOSE)

    @torch.inference_mode()
    def test_chunked_prefix_depths_slice_the_cache(self):
        """Min depth 0 / 1: the prefix steps run per group too, so the K/V cache is sliced and concatenated."""
        gen = torch.Generator().manual_seed(202)
        z, actions = tree_inputs(4, gen)
        ref = FR.rollout_fast(self.model, z, actions, 'late', merge_shared_window=True)
        for min_depth in (0, 1):
            with self.subTest(min_depth=min_depth):
                out = FR.rollout_fast(self.model, z, actions, 'late', merge_shared_window=True,
                                      wide_chunk_roots=2, wide_chunk_min_depth=min_depth)
                torch.testing.assert_close(out, ref, **CLOSE)

    @torch.inference_mode()
    def test_chunked_cublaslt_path_matches_unchunked(self):
        """gemm_impl 'cublaslt' (F.linear on CPU), with and without the I14 GELU epilogue."""
        gen = torch.Generator().manual_seed(203)
        z, actions = tree_inputs(4, gen)
        for gelu in (False, True):
            with self.subTest(gelu=gelu):
                ref = FR.rollout_fast(self.model, z, actions, 'late', merge_shared_window=True,
                                      gemm_impl='cublaslt', lt_gelu_epilogue=gelu)
                out = FR.rollout_fast(self.model, z, actions, 'late', merge_shared_window=True,
                                      gemm_impl='cublaslt', lt_gelu_epilogue=gelu, wide_chunk_roots=2)
                torch.testing.assert_close(out, ref, **CLOSE)

    @torch.inference_mode()
    def test_chunked_depths_run_the_group_shapes(self):
        """R = 4, g = 2: the conditioning and depths < min depth keep the R = 4 GEMMs, and every chunked depth
        runs the R = 2 GEMMs twice (once per group)."""
        model = self.model
        z = torch.zeros(4, 1, 192)
        actions = torch.zeros(4, 300, 5, 10)
        cond4, depths4 = shapes_by_depth(model, 4, merge=True)
        _, depths2 = shapes_by_depth(model, 2, merge=True)
        for min_depth in (3, 4):
            expected = collections.Counter(cond4)
            for depth in range(5):
                if depth < min_depth:
                    expected.update(depths4[depth])
                else:
                    expected.update(depths2[depth])
                    expected.update(depths2[depth])

            def chunked():
                FR.rollout_fast(model, z, actions, 'late', merge_shared_window=True, gemm_impl='cublaslt',
                                wide_chunk_roots=2, wide_chunk_min_depth=min_depth)

            with self.subTest(min_depth=min_depth):
                shapes = recorded_shapes(chunked)
                self.assertEqual(shapes, expected)
                # The depth-4 merged shared-window step: 2 x (60*2 + 300) = 840 rows instead of 1680.
                self.assertIn(LT.GemmShape(840, 3072, 192, False), shapes)
                self.assertNotIn(LT.GemmShape(1680, 3072, 192, False), shapes)
                # The hoisted conditioning still runs all 4 roots at once (4 x 480 rows).
                self.assertIn(LT.GemmShape(1920, 6912, 192, True), shapes)
                if min_depth == 3:
                    self.assertNotIn(720, row_counts(shapes))  # depth 3 window: 2 x 180 rows, not 4 x 180
                else:
                    self.assertIn(720, row_counts(shapes))

    def test_group_index_maps_are_the_small_plan(self):
        """The rows of root group j of the R-root plan, shifted to start at 0, are the g-root plan's maps."""
        roots = 2
        plan = O.tree_plan('late', 'cpu', batch_size=4)
        small = FR.get_chunk_plan(plan, roots)
        self.assertEqual(small.batch_size, roots)
        self.assertEqual(small.layout, 'late')
        self.assertIs(small, O.tree_plan('late', 'cpu', batch_size=roots))
        groups = 2
        for depth in range(1, 5):
            parent = plan.parents[depth]
            if parent is None:
                self.assertIsNone(small.parents[depth])
                continue
            parent_rows = roots * plan.single_counts[depth - 1]
            for group in range(groups):
                rows = FR.group_rows(parent, group, groups)
                shifted = rows - group * parent_rows
                self.assertTrue(torch.equal(shifted, small.parents[depth]), (depth, group))
        for depth in range(5):
            child_rows = roots * plan.single_counts[depth]
            for group in range(groups):
                rows = FR.group_rows(plan.representatives[depth], group, groups)
                shifted = rows - group * roots * 300
                self.assertTrue(torch.equal(shifted, small.representatives[depth]), (depth, group))
                leaves = FR.group_rows(plan.leaf_nodes[depth], group, groups)
                shifted = leaves - group * child_rows
                self.assertTrue(torch.equal(shifted, small.leaf_nodes[depth]), (depth, group))

    @torch.inference_mode()
    def test_batch_size_must_be_a_multiple_of_the_group(self):
        gen = torch.Generator().manual_seed(204)
        z, actions = tree_inputs(3, gen)
        with self.assertRaises(ValueError):
            FR.rollout_fast(self.model, z, actions, 'late', merge_shared_window=True, wide_chunk_roots=2)
        with self.assertRaises(ValueError):
            FR.chunk_group_count(6, 4)
        self.assertEqual(FR.chunk_group_count(8, 2), 4)
        self.assertEqual(FR.chunk_group_count(4, 4), 1)
        self.assertEqual(FR.chunk_group_count(2, 4), 1)
        self.assertEqual(FR.chunk_group_count(8, 0), 1)

    @torch.inference_mode()
    def test_single_root_is_a_no_op(self):
        gen = torch.Generator().manual_seed(205)
        z, actions = tree_inputs(1, gen)
        model = self.model
        self.assertEqual(FR.chunk_group_count(1, 2), 1)
        ref = FR.rollout_fast(model, z, actions, 'late', merge_shared_window=True)
        out = FR.rollout_fast(model, z, actions, 'late', merge_shared_window=True, wide_chunk_roots=2)
        self.assertTrue(torch.equal(out, ref))

        def plain():
            FR.rollout_fast(model, z, actions, 'late', merge_shared_window=True, gemm_impl='cublaslt')

        def chunked():
            FR.rollout_fast(model, z, actions, 'late', merge_shared_window=True, gemm_impl='cublaslt',
                            wide_chunk_roots=2)

        self.assertEqual(recorded_shapes(chunked), recorded_shapes(plain))

    @torch.inference_mode()
    def test_rollout_depth_rejects_a_wrong_chunk_plan(self):
        gen = torch.Generator().manual_seed(206)
        z, actions = tree_inputs(4, gen)
        plan = O.tree_plan('late', 'cpu', batch_size=4)
        tables = FR.get_conditioning_tables(self.model, plan)
        acts = actions.reshape(4 * 300, 5, 10)
        mods = FR.hoisted_conditioning(self.model, acts, plan, tables)
        x = O.rollout_start(z, plan)
        wrong = O.tree_plan('late', 'cpu', batch_size=1)
        with self.assertRaises(ValueError):
            FR.rollout_fast_depth(self.model, x, None, acts, 0, plan, mods=mods, tables=tables,
                                  wide_chunk_roots=2, wide_chunk_min_depth=0, chunk_plan=wrong)

    def test_option_checks(self):
        FR.check_chunk_options(0, 3, False, 'fused_triton', 'persistent', True, True)  # off: anything goes
        FR.check_chunk_options(2, 3, True)
        FR.check_chunk_options(2, 4, True, 'native', 'native', False, False)
        FR.check_chunk_options(2, 3, True, slot_share_window=True)  # T11: slot sharing composes with chunking
        bad_values = (-1, 1.5, '2', True, None)
        for value in bad_values:
            with self.subTest(wide_chunk_roots=value):
                with self.assertRaises(ValueError):
                    FR.check_chunk_options(value, 3, True)
            with self.subTest(wide_chunk_min_depth=value):
                with self.assertRaises(ValueError):
                    FR.check_chunk_options(2, value, True)
        bad_combinations = (
            dict(hoisted=False),
            dict(hoisted=True, mlp_impl='fused_triton'),
            dict(hoisted=True, prefix_impl='reference'),
            dict(hoisted=True, overlap_conditioning=True),
        )
        for options in bad_combinations:
            with self.subTest(**options):
                with self.assertRaisesRegex(ValueError, 'wide_chunk_roots'):
                    FR.check_chunk_options(2, 3, **options)

    @torch.inference_mode()
    def test_rollout_rejects_unsupported_combinations(self):
        gen = torch.Generator().manual_seed(207)
        z, actions = tree_inputs(2, gen)
        bad = (
            dict(hoist_conditioning=False),
            dict(mlp_impl='blocked_torch'),
            dict(prefix_impl='reference'),
            dict(overlap_conditioning=True),
        )
        for options in bad:
            with self.subTest(**options):
                with self.assertRaisesRegex(ValueError, 'wide_chunk'):
                    FR.rollout_fast(self.model, z, actions, 'late', wide_chunk_roots=1, **options)
        # slot_share_window is supported since T11 (test_t11_slot_stack.py checks its output).


class ChunkedConfigTest(unittest.TestCase):
    """The four T02 benchmark configs and WholeSearchCUDAGraph's wide_chunk options (no GPU needed)."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def test_configs_are_registered(self):
        import benchmark as B
        base = B.RUNNER_OPTIONS[BASE_CONFIG]
        self.assertEqual(base, dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt'))
        for name, (roots, min_depth) in T02_CONFIGS.items():
            with self.subTest(name=name):
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                expected = dict(base)
                expected['wide_chunk_roots'] = roots
                expected['wide_chunk_min_depth'] = min_depth
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)
                self.assertNotIn(name, B.DEFAULT_CUDA_CONFIGS)
                self.assertFalse(B.uses_graph_encoder(name))
                self.assertEqual(B.config_layout(name), 'late')
                self.assertEqual(B.batch_sweep_configs([name]), [name])
                self.assertEqual(B.single_request_twin(name), name)
        self.assertEqual(B.T02_CHUNK_CONFIGS, T02_CONFIGS)


    def test_runner_options(self):
        import benchmark as B
        from cuda_planner import WholeSearchCUDAGraph
        for name, (roots, min_depth) in T02_CONFIGS.items():
            options = B.RUNNER_OPTIONS[name]
            for r in (1, 2, 4, 8):
                with self.subTest(name=name, r=r):
                    # The constructor only validates and stores its arguments, so no model is needed.
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
                    self.assertEqual(runner.wide_chunk_roots, roots)
                    self.assertEqual(runner.wide_chunk_min_depth, min_depth)
                    self.assertEqual(runner.rollout_impl, 'fast')
        # R must be a multiple of g once R > g.
        with self.assertRaises(ValueError):
            WholeSearchCUDAGraph(None, layout='late', batch_size=3, **B.RUNNER_OPTIONS[WC2_CONFIG])
        with self.assertRaises(ValueError):
            WholeSearchCUDAGraph(None, layout='late', batch_size=6,
                                 **B.RUNNER_OPTIONS['optimized_tree_cuda_cond_merge_lt_wc4'])
        # Defaults keep the old behaviour.
        runner = WholeSearchCUDAGraph(None, layout='late', **B.RUNNER_OPTIONS[BASE_CONFIG])
        self.assertEqual(runner.wide_chunk_roots, 0)
        self.assertEqual(runner.wide_chunk_min_depth, 3)

    def test_runner_rejects_unsupported_combinations(self):
        from cuda_planner import WholeSearchCUDAGraph
        base = dict(hoist_conditioning=True, merge_shared_window=True, wide_chunk_roots=2)
        bad = (
            dict(hoist_conditioning=False),
            dict(mlp_impl='fused_triton'),
            dict(prefix_impl='persistent'),
            dict(overlap_conditioning=True),
            dict(wide_chunk_roots=-2),
            dict(wide_chunk_min_depth=-1),
        )
        for change in bad:
            options = dict(base)
            options.update(change)
            with self.subTest(**change):
                with self.assertRaisesRegex(ValueError, 'wide_chunk'):
                    WholeSearchCUDAGraph(None, layout='late', batch_size=4, **options)

    @torch.inference_mode()
    def test_tuning_rollouts_see_the_chunked_shapes(self):
        """_tune_gemms (tune_shapes mocked) at R = 4: the _wc2 runner tunes the chunked GEMM shapes, and with the
        GELU epilogue its _gelu_samples rollout samples the chunked up-projection shape."""
        import benchmark as B
        from cuda_planner import WholeSearchCUDAGraph
        model = self.model
        plan = O.tree_plan('late', 'cpu', batch_size=4)
        tables = FR.get_conditioning_tables(model, plan)
        z = torch.zeros(4, 1, 192)
        actions = torch.zeros(4, 300, 5, 10)

        def chunked():
            FR.rollout_fast(model, z, actions, 'late', merge_shared_window=True, gemm_impl='cublaslt',
                            wide_chunk_roots=2)

        expected = recorded_shapes(chunked)
        fake_report = dict(shapes=[], weighted=dict(default_us=1.0, chosen_us=1.0, speedup=1.0), path='/tmp/fake.json',
                           tune_seconds=0.0, compute_type='CUBLAS_COMPUTE_32F')
        runner = WholeSearchCUDAGraph(model, layout='late', batch_size=4, **B.RUNNER_OPTIONS[WC2_CONFIG])
        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', return_value=fake_report) as tune,
              contextlib.redirect_stdout(io.StringIO())):
            runner._tune_gemms(torch.device('cpu'), plan, tables)
        shapes = collections.Counter(LT.count_shapes(tune.call_args.args[0]))
        self.assertEqual(shapes, expected)
        self.assertIn(LT.GemmShape(840, 3072, 192, False), shapes)
        self.assertNotIn(LT.GemmShape(1680, 3072, 192, False), shapes)
        self.assertIsNone(tune.call_args.kwargs['gelu_samples'])

        options = dict(B.RUNNER_OPTIONS[WC2_CONFIG])
        options['lt_gelu_epilogue'] = True
        runner = WholeSearchCUDAGraph(model, layout='late', batch_size=4, **options)
        fake_report = dict(fake_report)
        fake_report['gelu_gate'] = None
        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', return_value=fake_report) as tune,
              contextlib.redirect_stdout(io.StringIO())):
            runner._tune_gemms(torch.device('cpu'), plan, tables)
        samples = tune.call_args.kwargs['gelu_samples']
        self.assertIn(LT.GemmShape(840, 2048, 192, True, True), samples)
        self.assertNotIn(LT.GemmShape(1680, 2048, 192, True, True), samples)


class T04ConfigTest(unittest.TestCase):
    """The nine T04 benchmark configs, their runner options and the helpers that sort configs by family."""

    def test_configs_are_registered(self):
        import benchmark as B
        base = B.RUNNER_OPTIONS[BASE_CONFIG]
        enc_base = B.RUNNER_OPTIONS[ENC_BEST]
        self.assertEqual(B.T04_CONFIGS, T04_CONFIGS)
        for name, (encoder, cuda_attn, roots, min_depth) in T04_CONFIGS.items():
            with self.subTest(name=name):
                self.assertNotIn(name, T02_CONFIGS)
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', cuda_attn, True))
                expected = dict(base)
                if encoder:
                    expected = dict(enc_base)  # the latency best = base + graph_encoder
                expected['wide_chunk_roots'] = roots
                expected['wide_chunk_min_depth'] = min_depth
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)
                self.assertNotIn(name, B.DEFAULT_CUDA_CONFIGS)
                self.assertEqual(B.uses_graph_encoder(name), encoder)
                self.assertFalse(B.uses_triton_templates(name))
                self.assertEqual(B.config_layout(name), 'late')
                self.assertEqual(B.batch_sweep_configs([name]), [name])
                self.assertEqual(B.single_request_twin(name), name)
        # The tattn configs carry use_cuda_attn like the unchunked _tattn config.
        self.assertTrue(B.CONFIGS[ENC_TATTN][2])
        self.assertEqual(B.CONFIGS[WC4_TATTN_CONFIG], B.CONFIGS[ENC_TATTN])


    def test_family_helpers(self):
        """Layouts, the late-layout reference checks, profile_request's stage names and the throughput CLI."""
        import benchmark as B
        import profile_request as P
        import throughput as T
        names = list(T04_CONFIGS)
        self.assertEqual(B.tree_layouts(names), ['late'])
        outputs = {'optimized_tree_cuda': {'actions': torch.zeros(1, 5, 2)}}
        for name in names:
            outputs[name] = {'actions': torch.zeros(1, 5, 2)}
        checks = B.reference_checks(outputs, names)
        for name in names:
            self.assertEqual(checks[f'{name}_vs_optimized_tree_cuda_max_abs'], {'actions': 0.0})
        choices = T.sweep_choices()
        for name, (encoder, _, _, _) in T04_CONFIGS.items():
            with self.subTest(name=name):
                self.assertIn(name, choices)
                self.assertEqual(P.config_kind(name), 'cuda_whole_graph')
                if encoder:
                    self.assertEqual(P.stage_names_for(name), P.GRAPH_ENCODER_STAGES)
                else:
                    self.assertEqual(P.stage_names_for(name), P.WHOLE_GRAPH_STAGES)

    def test_runner_options(self):
        import benchmark as B
        from cuda_planner import WholeSearchCUDAGraph
        for name, (encoder, cuda_attn, roots, min_depth) in T04_CONFIGS.items():
            _, layout, use_cuda_attn, use_shared = B.CONFIGS[name]
            options = B.RUNNER_OPTIONS[name]
            for r in (1, 2, 4, 8, 16):
                with self.subTest(name=name, r=r):
                    # The constructor only validates and stores its arguments, so no model is needed.
                    runner = WholeSearchCUDAGraph(None, layout=layout, use_cuda_attn=use_cuda_attn, batch_size=r,
                                                  use_shared_window=use_shared, **options)
                    self.assertEqual(runner.wide_chunk_roots, roots)
                    self.assertEqual(runner.wide_chunk_min_depth, min_depth)
                    self.assertEqual(runner.graph_encoder, encoder)
                    self.assertEqual(runner.use_cuda_attn, cuda_attn)
                    self.assertEqual(runner.gemm_impl, 'cublaslt')
                    self.assertTrue(runner.merge_shared_window)
                    self.assertEqual(runner.rollout_impl, 'fast')
            # R must be a multiple of g once R > g (R = 3 for g = 2, R = 1.5 g otherwise).
            bad_r = 3
            if roots > 2:
                bad_r = roots + roots // 2
            with self.subTest(name=name, r=bad_r):
                with self.assertRaisesRegex(ValueError, 'wide_chunk_roots'):
                    WholeSearchCUDAGraph(None, layout=layout, use_cuda_attn=use_cuda_attn, batch_size=bad_r,
                                         use_shared_window=use_shared, **options)

    def test_get_batch_runner_builds_the_chunked_runner(self):
        """benchmark.get_batch_runner at R = 2g: CONFIGS' use_cuda_attn and the options reach the runner."""
        import benchmark as B
        from cuda_planner import WholeSearchCUDAGraph
        model = fake_cuda_model()
        for name, (encoder, cuda_attn, roots, min_depth) in T04_CONFIGS.items():
            r = 2 * roots
            with self.subTest(name=name, r=r):
                with mock.patch.dict(B._RUNNER_CACHE, {}):
                    runner = B.get_batch_runner(model, name, r)
                    self.assertIs(B.get_runner(model, name, r), runner)
                self.assertIsInstance(runner, WholeSearchCUDAGraph)
                self.assertEqual(runner.batch_size, r)
                self.assertEqual(runner.layout, 'late')
                self.assertTrue(runner.use_shared_window)
                self.assertEqual(runner.use_cuda_attn, cuda_attn)
                self.assertEqual(runner.graph_encoder, encoder)
                self.assertEqual(runner.wide_chunk_roots, roots)
                self.assertEqual(runner.wide_chunk_min_depth, min_depth)
                self.assertGreater(FR.chunk_group_count(r, roots), 1)

    def test_graph_encoder_staging_with_chunking(self):
        """The enc configs at R = 2g stage the R observations + R goals as one batch of 2R (the T03 layout)."""
        import benchmark as B
        from cuda_planner import WholeSearchCUDAGraph, encoder_input_shape
        for name, (encoder, cuda_attn, roots, _) in T04_CONFIGS.items():
            if not encoder:
                continue
            r = 2 * roots
            with self.subTest(name=name, r=r):
                runner = WholeSearchCUDAGraph(None, layout='late', use_cuda_attn=cuda_attn, batch_size=r,
                                              **B.RUNNER_OPTIONS[name])
                runner._enc_in = torch.zeros(encoder_input_shape(r))
                values = torch.arange(r, dtype=torch.float32).reshape(r, 1, 1, 1, 1)
                pixels = values.expand(r, 1, 3, 224, 224)
                goals = pixels + 100.0
                runner._stage_images(pixels, goals)
                self.assertTrue(torch.equal(runner._enc_in[0:r], pixels))
                self.assertTrue(torch.equal(runner._enc_in[r:2 * r], goals))


class T04RolloutTest(unittest.TestCase):
    """CPU: each T04 config's rollout options at R = 2g vs the unchunked rollout, and use_cuda_attn forwarding."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def test_config_rollouts_match_unchunked(self):
        """Output within 1e-6 of the unchunked rollout, and every chunked depth runs the g-root GEMMs twice."""
        model = self.model
        depth_shapes = {}

        def shapes_of(r):
            if r not in depth_shapes:
                depth_shapes[r] = shapes_by_depth(model, r, merge=True)
            return depth_shapes[r]

        for name, (_, _, roots, min_depth) in T04_CONFIGS.items():
            r = 2 * roots
            options = rollout_options(name)
            unchunked = dict(options)
            unchunked['wide_chunk_roots'] = 0
            gen = torch.Generator().manual_seed(400 + r)
            z, actions = tree_inputs(r, gen)
            with self.subTest(name=name, r=r):
                ref = FR.rollout_fast(model, z, actions, 'late', **unchunked)
                out = FR.rollout_fast(model, z, actions, 'late', **options)
                self.assertEqual(tuple(out.shape), (r, 300, 192))
                torch.testing.assert_close(out, ref, **CLOSE)

                cond_r, depths_r = shapes_of(r)
                _, depths_g = shapes_of(roots)
                expected = collections.Counter(cond_r)
                for depth in range(5):
                    if depth < min_depth:
                        expected.update(depths_r[depth])
                    else:
                        expected.update(depths_g[depth])
                        expected.update(depths_g[depth])

                def chunked():
                    FR.rollout_fast(model, z, actions, 'late', **options)

                self.assertEqual(recorded_shapes(chunked), expected)

    @torch.inference_mode()
    def test_use_cuda_attn_reaches_the_chunked_depths(self):
        """Every attention call, also in the R / g group steps, gets the config's use_cuda_attn."""
        model = self.model
        for name in (WC4_TATTN_CONFIG, 'optimized_tree_cuda_cond_enc_merge_lt_wc4'):
            options = rollout_options(name)
            r = 2 * options['wide_chunk_roots']
            z = torch.zeros(r, 1, 192)
            actions = torch.zeros(r, 300, 5, 10)
            unchunked = dict(options)
            unchunked['wide_chunk_roots'] = 0

            def plain():
                FR.rollout_fast(model, z, actions, 'late', **unchunked)

            def chunked():
                FR.rollout_fast(model, z, actions, 'late', **options)

            with self.subTest(name=name):
                plain_calls = recorded_attention(plain)
                chunked_calls = recorded_attention(chunked)
                self.assertTrue(chunked_calls)
                for flag, _ in plain_calls + chunked_calls:
                    self.assertEqual(flag, options['use_cuda_attn'])
                plain_rows = set()
                for _, rows in plain_calls:
                    plain_rows.add(rows)
                chunked_rows = set()
                for _, rows in chunked_calls:
                    chunked_rows.add(rows)
                # Depth 4: the 300 children of all R roots at once, or of R / 2 roots per group.
                self.assertIn(r * 300, plain_rows)
                self.assertNotIn(r * 300, chunked_rows)
                self.assertIn(r // 2 * 300, chunked_rows)
                self.assertGreater(len(chunked_calls), len(plain_calls))
        self.assertTrue(rollout_options(WC4_TATTN_CONFIG)['use_cuda_attn'])


class ChunkedStageFnsTest(unittest.TestCase):
    """profile_request's stage split with root-group chunking (the per-depth profile of T02 / T04 configs)."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def test_chunked_stage_chain_matches_unchunked(self):
        import profile_request as P
        model = self.model
        cpu = torch.device('cpu')
        r = 4
        gen = torch.Generator().manual_seed(208)
        z = torch.randn(r, 1, 192, generator=gen)
        target = torch.randn(r, 192, generator=gen)
        mean = torch.zeros(r, 5, 10)
        std = torch.ones(r, 5, 10)
        eps = torch.randn(r, 300, 5, 10, generator=gen)
        options = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', batch_size=r)
        plain_fns, plan = P.make_stage_fns(model, 'late', False, True, cpu, **options)
        ref = P.run_stage_chain(plain_fns, z, target, mean, std, eps)
        chunked_fns, chunked_plan = P.make_stage_fns(model, 'late', False, True, cpu, wide_chunk_roots=2,
                                                     wide_chunk_min_depth=3, **options)
        self.assertIs(chunked_plan, plan)
        self.assertEqual(list(chunked_fns), list(plain_fns))
        out = P.run_stage_chain(chunked_fns, z, target, mean, std, eps)
        for got, want in zip(out, ref):
            torch.testing.assert_close(got, want, **CLOSE)

        # The depth-4 stage runs the 2-root merged rows (840) once per group, not the 4-root rows (1680).
        candidates = chunked_fns['sample'](mean, std, eps)
        mods = chunked_fns['conditioning'](candidates)
        x, cache, _ = chunked_fns['depth0'](z, candidates, mods)
        for depth in range(1, 4):
            x, cache, _ = chunked_fns[f'depth{depth}'](x, cache, candidates, mods)

        def depth4():
            chunked_fns['depth4'](x, cache, candidates, mods)

        shapes = recorded_shapes(depth4)
        self.assertIn(LT.GemmShape(840, 3072, 192, False), shapes)
        self.assertNotIn(LT.GemmShape(1680, 3072, 192, False), shapes)

    def test_stage_fns_reject_unsupported_chunking(self):
        import profile_request as P
        cpu = torch.device('cpu')
        with self.assertRaisesRegex(ValueError, 'wide_chunk'):
            P.make_stage_fns(self.model, 'late', False, True, cpu, batch_size=4, wide_chunk_roots=2)
        with self.assertRaisesRegex(ValueError, 'wide_chunk_roots'):
            P.make_stage_fns(self.model, 'late', False, True, cpu, hoist_conditioning=True, batch_size=6,
                             wide_chunk_roots=4)

    def test_profile_round_stages_passes_the_chunk_options(self):
        """Both stage splits (eager FLOP pass and timed stages) get the config's wide_chunk options."""
        import benchmark as B
        import profile_request as P
        calls = []

        class Stop(Exception):
            pass

        def fake_make_stage_fns(*args, **kwargs):
            calls.append((args, kwargs))
            if len(calls) == 2:
                raise Stop()
            return {}, None

        runner = types.SimpleNamespace(_graph=object(), lt_report=None, request=lambda *a: None)
        args = types.SimpleNamespace(scene=12, seed=47, repeats=1, bootstrap_resamples=10, batch_size=8)
        seeds = list(range(47, 55))
        for name in (WC4_TATTN_CONFIG, 'optimized_tree_cuda_cond_merge_lt_wc4d4', BASE_CONFIG):
            calls.clear()
            options = B.RUNNER_OPTIONS[name]
            with (mock.patch.object(P, 'model_device', return_value=torch.device('cpu')),
                  mock.patch.object(B, 'batch_inputs', return_value=(None, None, None, seeds)),
                  mock.patch.object(B, 'get_runner', return_value=runner),
                  mock.patch.object(B, 'apply_l2_policy'),
                  mock.patch.object(P, 'batch_round_inputs', return_value={}),
                  mock.patch.object(P, 'make_stage_fns', side_effect=fake_make_stage_fns)):
                with self.subTest(name=name):
                    with self.assertRaises(Stop):
                        P.profile_round_stages(args, None, name)
                    self.assertEqual(len(calls), 2)
                    for call_args, kwargs in calls:
                        self.assertEqual(call_args[1:3], ('late', B.CONFIGS[name][2]))
                        self.assertEqual(kwargs['batch_size'], 8)
                        self.assertEqual(kwargs['wide_chunk_roots'], options.get('wide_chunk_roots', 0))
                        self.assertEqual(kwargs['wide_chunk_min_depth'], options.get('wide_chunk_min_depth', 3))


class T05ConfigTest(unittest.TestCase):
    """The four T05 configs: L11's best options (I16 + I17), with or without graph_encoder, + T02 chunking."""

    def test_configs_are_registered(self):
        import benchmark as B
        best = B.RUNNER_OPTIONS[L11_BEST]
        self.assertEqual(best, dict(hoist_conditioning=True, graph_encoder=True, merge_shared_window=True,
                                    gemm_impl='cublaslt', attn_impl='triton_split', lt_nocopy=True))
        self.assertEqual(B.L11_BEST_CONFIG, L11_BEST)
        self.assertEqual(B.T05_CONFIGS, T05_CONFIGS)
        for name, (encoder, roots, min_depth) in T05_CONFIGS.items():
            with self.subTest(name=name):
                self.assertNotIn(name, T02_CONFIGS)
                self.assertNotIn(name, T04_CONFIGS)
                # use_cuda_attn stays False: attn_impl='triton_split' replaces the I09 kernel.
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                expected = dict(best)
                if not encoder:
                    del expected['graph_encoder']
                if roots > 0:
                    expected['wide_chunk_roots'] = roots
                    expected['wide_chunk_min_depth'] = min_depth
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)
                self.assertNotIn(name, B.DEFAULT_CUDA_CONFIGS)
                self.assertEqual(B.uses_graph_encoder(name), encoder)
                self.assertFalse(B.uses_triton_templates(name))
                self.assertEqual(B.config_layout(name), 'late')
                self.assertEqual(B.batch_sweep_configs([name]), [name])
                self.assertEqual(B.single_request_twin(name), name)
        # The no-encoder config differs from cond_merge_lt only by I16 + I17.
        expected = dict(B.RUNNER_OPTIONS[BASE_CONFIG])
        expected['attn_impl'] = 'triton_split'
        expected['lt_nocopy'] = True
        self.assertEqual(B.RUNNER_OPTIONS[T05_NOENC], expected)


    def test_family_helpers(self):
        """The throughput CLI accepts the T05 configs, and profile_request picks their stage names."""
        import profile_request as P
        import throughput as T
        choices = T.sweep_choices()
        for name, (encoder, _, _) in T05_CONFIGS.items():
            with self.subTest(name=name):
                self.assertIn(name, choices)
                self.assertEqual(P.config_kind(name), 'cuda_whole_graph')
                if encoder:
                    self.assertEqual(P.stage_names_for(name), P.GRAPH_ENCODER_STAGES)
                else:
                    self.assertEqual(P.stage_names_for(name), P.WHOLE_GRAPH_STAGES)

    def test_runner_options(self):
        import benchmark as B
        from cuda_planner import WholeSearchCUDAGraph
        for name, (encoder, roots, min_depth) in T05_CONFIGS.items():
            _, layout, use_cuda_attn, use_shared = B.CONFIGS[name]
            options = B.RUNNER_OPTIONS[name]
            for r in (1, 2, 4, 8, 16):
                with self.subTest(name=name, r=r):
                    # The constructor only validates and stores its arguments, so no model is needed.
                    runner = WholeSearchCUDAGraph(None, layout=layout, use_cuda_attn=use_cuda_attn, batch_size=r,
                                                  use_shared_window=use_shared, **options)
                    self.assertEqual(runner.attn_impl, 'triton_split')
                    self.assertTrue(runner.lt_nocopy)
                    self.assertEqual(runner.wide_chunk_roots, roots)
                    self.assertEqual(runner.wide_chunk_min_depth, min_depth)
                    self.assertEqual(runner.graph_encoder, encoder)
                    self.assertFalse(runner.use_cuda_attn)
                    self.assertEqual(runner.gemm_impl, 'cublaslt')
                    self.assertTrue(runner.merge_shared_window)
                    self.assertEqual(runner.rollout_impl, 'fast')
            if roots == 0:
                continue
            # R must be a multiple of g once R > g.
            bad_r = roots + roots // 2
            with self.subTest(name=name, r=bad_r):
                with self.assertRaisesRegex(ValueError, 'wide_chunk_roots'):
                    WholeSearchCUDAGraph(None, layout=layout, use_cuda_attn=use_cuda_attn, batch_size=bad_r,
                                         use_shared_window=use_shared, **options)

    def test_chunking_keeps_the_i16_i17_checks(self):
        """Chunking accepts I16 + I17, and the real conflicts are still refused: the split attention with
        use_cuda_attn (I16 replaces that kernel) and lt_nocopy without gemm_impl='cublaslt'."""
        import benchmark as B
        from cuda_planner import WholeSearchCUDAGraph
        options = dict(B.RUNNER_OPTIONS[T05_NOENC_WC4])
        WholeSearchCUDAGraph(None, layout='late', batch_size=8, **options)
        with self.assertRaisesRegex(ValueError, 'use_cuda_attn'):
            WholeSearchCUDAGraph(None, layout='late', use_cuda_attn=True, batch_size=8, **options)
        torch_gemm = dict(options)
        torch_gemm['gemm_impl'] = 'torch'
        with self.assertRaisesRegex(ValueError, 'lt_nocopy'):
            WholeSearchCUDAGraph(None, layout='late', batch_size=8, **torch_gemm)


class T05RolloutTest(unittest.TestCase):
    """CPU: chunked rollouts with the I16 / I17 options vs the unchunked rollout with the same options, and the
    chunked path forwarding attn_impl / lt_nocopy into every group step (and the tuning rollout)."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def test_config_rollouts_match_unchunked(self):
        """Each chunked T05 config at R = 2g: within 1e-6 of the unchunked rollout with the same I16 / I17 options."""
        model = self.model
        for name, (_, roots, _) in T05_CONFIGS.items():
            if roots == 0:
                continue
            r = 2 * roots
            options = rollout_options(name)
            self.assertEqual(options['attn_impl'], 'triton_split')
            self.assertTrue(options['lt_nocopy'])
            unchunked = dict(options)
            unchunked['wide_chunk_roots'] = 0
            gen = torch.Generator().manual_seed(500 + r)
            z, actions = tree_inputs(r, gen)
            with self.subTest(name=name, r=r):
                ref = FR.rollout_fast(model, z, actions, 'late', **unchunked)
                out = FR.rollout_fast(model, z, actions, 'late', **options)
                self.assertEqual(tuple(out.shape), (r, 300, 192))
                torch.testing.assert_close(out, ref, **CLOSE)

    @torch.inference_mode()
    def test_split_attention_in_chunked_prefix_and_unmerged_steps(self):
        """R = 4, g = 2 with I16 + I17: min depth 0-2 chunk the prefix steps too (the split attention reads each
        group's cache rows in place at the branching depth 2), and the unmerged shared-window step."""
        model = self.model
        gen = torch.Generator().manual_seed(209)
        z, actions = tree_inputs(4, gen)
        cases = []
        for min_depth in (0, 1, 2, 3, 4):
            cases.append((True, min_depth))
        cases.append((False, 3))
        refs = {}
        for merge, min_depth in cases:
            if merge not in refs:
                refs[merge] = FR.rollout_fast(model, z, actions, 'late', merge_shared_window=merge, **SPLIT_NOCOPY)
            with self.subTest(merge=merge, min_depth=min_depth):
                out = FR.rollout_fast(model, z, actions, 'late', merge_shared_window=merge, wide_chunk_roots=2,
                                      wide_chunk_min_depth=min_depth, **SPLIT_NOCOPY)
                torch.testing.assert_close(out, refs[merge], **CLOSE)
        # And the I16 + I17 rollout itself is still the optimized.rollout result.
        reference = O.rollout(model, z, actions, 'late', raw_ops=True)
        torch.testing.assert_close(refs[True], reference, rtol=1e-5, atol=1e-5)

    @torch.inference_mode()
    def test_chunked_path_forwards_the_i16_i17_options(self):
        """Spies at R = 4, g = 2: every group step gets attn_impl / lt_nocopy, every attention is the split op (the
        merged one at depth 4, once per group and block), and every predictor GEMM is row-strided."""
        import cuda_attention2 as CA2
        model = self.model
        z = torch.zeros(4, 1, 192)
        actions = torch.zeros(4, 300, 5, 10)
        depth_calls = []
        real_depth = FR.rollout_fast_depth

        def depth_spy(*args, **kwargs):
            depth_calls.append(kwargs)
            return real_depth(*args, **kwargs)

        gemms = []
        real_linear = LT.linear

        def linear_spy(x, weight, bias=None, row_strided=False):
            gemms.append((x.numel() // x.shape[-1], row_strided))
            return real_linear(x, weight, bias, row_strided=row_strided)

        native = AssertionError('native attention in a triton_split rollout')
        with (mock.patch.object(FR, 'rollout_fast_depth', side_effect=depth_spy),
              mock.patch.object(LT, 'linear', side_effect=linear_spy),
              mock.patch.object(CA2, 'attend_split', side_effect=CA2.attend_split) as split_spy,
              mock.patch.object(CA2, 'attend_merged', side_effect=CA2.attend_merged) as merged_spy,
              mock.patch.object(O, 'short_attention', side_effect=native),
              mock.patch.object(O, 'single_query_attention', side_effect=native)):
            FR.rollout_fast(model, z, actions, 'late', merge_shared_window=True, wide_chunk_roots=2, **SPLIT_NOCOPY)

        # 5 depth calls from rollout_fast, then 2 group calls for each of the chunked depths 3 and 4.
        outer = []
        groups = []
        for kwargs in depth_calls:
            if 'wide_chunk_roots' in kwargs:
                outer.append(kwargs)
            else:
                groups.append(kwargs)
        self.assertEqual(len(outer), 5)
        self.assertEqual(len(groups), 4)
        for kwargs in outer + groups:
            self.assertEqual(kwargs['attn_impl'], 'triton_split')
            self.assertTrue(kwargs['lt_nocopy'])
            self.assertEqual(kwargs['gemm_impl'], 'cublaslt')
            self.assertFalse(kwargs['use_cuda_attn'])
            self.assertTrue(kwargs['merge_shared_window'])
        for kwargs in outer:
            self.assertEqual(kwargs['wide_chunk_roots'], 2)
        # Depth 4: one attend_merged call per non-last block and group (5 x 2), with the 300 children of 2 roots.
        self.assertEqual(merged_spy.call_count, 5 * 2)
        for call in merged_spy.call_args_list:
            self.assertEqual(call.args[3].shape[0], 2 * 300)
        # 'late' has 30, 30, 60, 60, 300 nodes per root at depths 0-4.
        window_rows = set()
        gathered_rows = set()
        for call in split_spy.call_args_list:
            q = call.args[0]
            if q.shape[2] == 3:                  # causal window blocks of depth 3
                window_rows.add(q.shape[0])
            if call.args[3] is not None:         # part a read through a parent map
                gathered_rows.add(q.shape[0])
        self.assertEqual(window_rows, {2 * 60})  # one 2-root group, not all 4 roots (240)
        # Depth 2 (not chunked) reads the cache with a_rows = parent for all 4 roots; the last depth-4 block's
        # children read their parent slots per group (2 x 300 rows, not 4 x 300).
        self.assertEqual(gathered_rows, {4 * 60, 2 * 300})
        # Only the hoisted adaLN GEMM (all 4 roots at once) keeps the plain op; the rest are row-strided.
        flags = []
        rows = set()
        for count, row_strided in gemms:
            flags.append(row_strided)
            rows.add(count)
        self.assertEqual(flags.count(False), 1)
        self.assertIn(840, rows)                # depth-4 merged rows of a 2-root group
        self.assertNotIn(1680, rows)            # not of all 4 roots

    @torch.inference_mode()
    def test_tuning_rollout_runs_the_chunked_split_path(self):
        """_tune_gemms (tune_shapes mocked) of the _wc4 T05 runner at R = 8: its eager rollout gets attn_impl,
        lt_nocopy and the chunk options, and the tuned shapes are the chunked ones."""
        import benchmark as B
        from cuda_planner import WholeSearchCUDAGraph
        model = self.model
        r = 8
        options = B.RUNNER_OPTIONS[T05_NOENC_WC4]
        plan = O.tree_plan('late', 'cpu', batch_size=r)
        tables = FR.get_conditioning_tables(model, plan)
        z = torch.zeros(r, 1, 192)
        actions = torch.zeros(r, 300, 5, 10)

        def chunked():
            FR.rollout_fast(model, z, actions, 'late', merge_shared_window=True, wide_chunk_roots=4, **SPLIT_NOCOPY)

        expected = recorded_shapes(chunked)
        fake_report = dict(shapes=[], weighted=dict(default_us=1.0, chosen_us=1.0, speedup=1.0),
                           path='/tmp/fake.json', tune_seconds=0.0, compute_type='CUBLAS_COMPUTE_32F')
        runner = WholeSearchCUDAGraph(model, layout='late', batch_size=r, **options)
        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', return_value=fake_report) as tune,
              mock.patch.object(FR, 'rollout_fast', wraps=FR.rollout_fast) as rollout_spy,
              contextlib.redirect_stdout(io.StringIO())):
            runner._tune_gemms(torch.device('cpu'), plan, tables)
        kwargs = rollout_spy.call_args.kwargs
        self.assertEqual(kwargs['attn_impl'], 'triton_split')
        self.assertTrue(kwargs['lt_nocopy'])
        self.assertEqual(kwargs['wide_chunk_roots'], 4)
        self.assertEqual(kwargs['wide_chunk_min_depth'], 3)
        shapes = collections.Counter(LT.count_shapes(tune.call_args.args[0]))
        self.assertEqual(shapes, expected)
        # The depth-4 merged shape of a 4-root group (1680 rows), not of all 8 roots (3360).
        self.assertIn(LT.GemmShape(1680, 3072, 192, False), shapes)
        self.assertNotIn(LT.GemmShape(3360, 3072, 192, False), shapes)

    def test_stage_fns_forward_the_i16_i17_options(self):
        """profile_request's timed stages get the config's attn_impl / lt_nocopy; the eager FLOP pass does not."""
        import benchmark as B
        import profile_request as P
        calls = []

        class Stop(Exception):
            pass

        def fake_make_stage_fns(*args, **kwargs):
            calls.append(kwargs)
            if len(calls) == 2:
                raise Stop()
            return {}, None

        runner = types.SimpleNamespace(_graph=object(), lt_report=None, request=lambda *a: None)
        args = types.SimpleNamespace(scene=12, seed=47, repeats=1, bootstrap_resamples=10, batch_size=8)
        seeds = list(range(47, 55))
        with (mock.patch.object(P, 'model_device', return_value=torch.device('cpu')),
              mock.patch.object(B, 'batch_inputs', return_value=(None, None, None, seeds)),
              mock.patch.object(B, 'get_runner', return_value=runner),
              mock.patch.object(B, 'apply_l2_policy'),
              mock.patch.object(P, 'batch_round_inputs', return_value={}),
              mock.patch.object(P, 'make_stage_fns', side_effect=fake_make_stage_fns)):
            with self.assertRaises(Stop):
                P.profile_round_stages(args, None, T05_NOENC_WC4)
        eager, timed = calls
        self.assertNotIn('attn_impl', eager)
        self.assertNotIn('lt_nocopy', eager)
        self.assertEqual(timed['attn_impl'], 'triton_split')
        self.assertTrue(timed['lt_nocopy'])
        self.assertEqual(timed['wide_chunk_roots'], 4)

    @torch.inference_mode()
    def test_stage_chain_with_i16_i17_matches_unchunked(self):
        """profile_request.make_stage_fns with attn_impl / lt_nocopy and chunking: same chain output as unchunked."""
        import profile_request as P
        model = self.model
        cpu = torch.device('cpu')
        r = 4
        gen = torch.Generator().manual_seed(210)
        z = torch.randn(r, 1, 192, generator=gen)
        target = torch.randn(r, 192, generator=gen)
        mean = torch.zeros(r, 5, 10)
        std = torch.ones(r, 5, 10)
        eps = torch.randn(r, 300, 5, 10, generator=gen)
        options = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', batch_size=r,
                       attn_impl='triton_split', lt_nocopy=True)
        plain_fns, _ = P.make_stage_fns(model, 'late', False, True, cpu, **options)
        ref = P.run_stage_chain(plain_fns, z, target, mean, std, eps)
        chunked_fns, _ = P.make_stage_fns(model, 'late', False, True, cpu, wide_chunk_roots=2, **options)
        out = P.run_stage_chain(chunked_fns, z, target, mean, std, eps)
        for got, want in zip(out, ref):
            torch.testing.assert_close(got, want, **CLOSE)
        with self.assertRaisesRegex(ValueError, 'use_cuda_attn'):
            P.make_stage_fns(model, 'late', True, True, cpu, **options)


@unittest.skipUnless(torch.cuda.is_available() and os.environ.get('LEWM_CANDIDATE_TESTS') == '1',
                     'needs CUDA and LEWM_CANDIDATE_TESTS=1')
class ChunkedRunnerCudaTest(unittest.TestCase):
    """T02 on CUDA: the _wc2 whole-search runner (capture + replay) vs optimized_tree_cuda_cond_merge_lt at R = 4."""

    def setUp(self):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def test_wc2_runner_matches_base_at_r4(self):
        import benchmark as B
        model = M.load_model('cuda')
        r = 4
        _, pixels, goals, seeds = B.batch_inputs(12, 47, r)
        with mock.patch.dict(B._RUNNER_CACHE, {}):
            base_runner = B.get_batch_runner(model, BASE_CONFIG, r)
            base = base_runner.request(pixels, goals, seeds)
            runner = B.get_batch_runner(model, WC2_CONFIG, r)
            out = runner.request(pixels, goals, seeds)
            again = runner.request(pixels, goals, seeds)
        for key in ('actions', 'std', 'cost'):
            diff = float((out[key] - base[key]).abs().max())
            print(f'\nwc2 vs base R={r} {key} max abs diff: {diff:.3e}', flush=True)
        self.assertEqual(tuple(out['actions'].shape), (r, M.HORIZON, M.ACTION_DIM))
        torch.testing.assert_close(out['actions'], base['actions'], rtol=1e-5, atol=1e-5)
        # The captured graph replays deterministically.
        self.assertIsNotNone(runner._graph)
        for key in ('actions', 'std', 'cost'):
            self.assertTrue(torch.equal(out[key], again[key]), key)
        # The tuned GEMM shapes are the chunked ones: the depth-4 merged rows of 2 roots, not 4.
        chosen = runner.lt_report['chosen']
        self.assertIn('M840_N3072_K192_nobias', chosen)
        self.assertNotIn('M1680_N3072_K192_nobias', chosen)
        self.assertIn('M1680_N3072_K192_nobias', base_runner.lt_report['chosen'])

    def test_enc_wc4_tattn_runner_matches_base_at_r8(self):
        """T04: graphed encoder + Triton short attention + groups of 4 roots vs the unchunked base at R = 8."""
        import benchmark as B
        model = M.load_model('cuda')
        r = 8
        _, pixels, goals, seeds = B.batch_inputs(12, 47, r)
        with (torch._dynamo.config.patch(recompile_limit=B.BATCH_SWEEP_RECOMPILE_LIMIT),
              mock.patch.dict(B._RUNNER_CACHE, {})):
            base = B.get_batch_runner(model, BASE_CONFIG, r).request(pixels, goals, seeds)
            runner = B.get_batch_runner(model, WC4_TATTN_CONFIG, r)
            out = runner.request(pixels, goals, seeds)
        for key in ('actions', 'std', 'cost'):
            diff = float((out[key] - base[key]).abs().max())
            print(f'\nenc_wc4_tattn vs base R={r} {key} max abs diff: {diff:.3e}', flush=True)
        self.assertTrue(runner.graph_encoder)
        self.assertTrue(runner.use_cuda_attn)
        self.assertEqual(tuple(out['actions'].shape), (r, M.HORIZON, M.ACTION_DIM))
        torch.testing.assert_close(out['actions'], base['actions'], rtol=1e-5, atol=1e-5)
        # The tuned depth-4 merged shape is that of a 4-root group (1680 rows), not of all 8 roots (3360).
        chosen = runner.lt_report['chosen']
        self.assertIn('M1680_N3072_K192_nobias', chosen)
        self.assertNotIn('M3360_N3072_K192_nobias', chosen)


if __name__ == '__main__':
    unittest.main()
