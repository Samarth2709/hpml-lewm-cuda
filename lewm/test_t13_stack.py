"""T13 / T14 / T15 tests: exact options stacked on the best batched config. CPU only.

The CUDA-only options run their CPU fallbacks, as in test_t11_slot_stack and test_t12_merge.
  - T13: five configs, each the union of its source option tables (T05, T09-T12, L14 '_all3'). The runner accepts
    them at R = 1-16, and each rollout at R = 8 equals the plain T05 rollout within 1e-6.
  - T14: the T13 I20-I22 + CUTLASS + slot stack with graph_encoder=True, one config for latency and throughput.
    The 2R encoder images are staged as one batch and split back per 4-root group.
  - T15: chunk-size variants of the T13 best (g = 2 / 8 / 4 from depth 4 / no chunking) and their divisibility checks.

Run: cd lewm && python -m unittest test_t13_stack -v
"""
import types
import unittest
from unittest import mock

import torch

import benchmark as B
import fast_rollout as FR
import lt_gemm as LT
import model as M
import optimized as O
import profile_request as P
import throughput as T
from cuda_planner import WholeSearchCUDAGraph, encoder_input_shape, split_encoder_output

CUT_SLOT = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cut_slot'
CUTGELU_SLOT = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cutgelu_slot'
X_SLOT = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_x_wc4_slot'
ALL3_CUT_SLOT = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_all3_wc4_cut_slot'
ENC_CUT_SLOT = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4_cut_slot'

# The source configs of the stacks.
T05_PLAIN = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy'
T05_WC4 = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4'
T05_ENC_WC4 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4'
T09_WC4_CUT = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cut'
T10_WC4_CUTGELU = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cutgelu'
T11_WC4_SLOT = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_slot'
T12_X_WC4 = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_x_wc4'
L14_ALL3 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3'

SLOT = dict(slot_share_window=True)
CUT = ('cublaslt', 'cutlass')
ALL3 = dict(d0_shortcut=True, flat_mod_gather=True, kv_slots=True)
# config name -> (base config, extra options)
EXPECTED_T13 = {
    CUT_SLOT: (T09_WC4_CUT, SLOT),
    CUTGELU_SLOT: (T10_WC4_CUTGELU, SLOT),
    X_SLOT: (T12_X_WC4, SLOT),
    ALL3_CUT_SLOT: (T09_WC4_CUT, dict(ALL3, **SLOT)),
    ENC_CUT_SLOT: (T05_ENC_WC4, dict(gemm_backends=CUT, **SLOT)),
}
# T14: the unified latency + throughput config. config name -> (base config, extra options), as in T13.
ENC_ALL3_CUT_SLOT = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot'
EXPECTED_T14 = {
    ENC_ALL3_CUT_SLOT: (ALL3_CUT_SLOT, dict(graph_encoder=True)),
}
# T14 batch sizes: R = 1 (latency, one group) and the batched R = 8 / 16 (groups of 4 roots).
T14_BATCH_SIZES = (1, 8, 16)
T14_GROUPS = {1: 1, 8: 2, 16: 4}
# T15: chunk-size variants of the T13 best (ALL3_CUT_SLOT). config name -> (base config, extra options), as in T13.
ALL3_WC2 = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_all3_wc2_cut_slot'
ALL3_WC8 = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_all3_wc8_cut_slot'
ALL3_WC4D4 = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_all3_wc4d4_cut_slot'
ALL3_NOCHUNK = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_all3_cut_slot'
EXPECTED_T15 = {
    ALL3_WC2: (ALL3_CUT_SLOT, dict(wide_chunk_roots=2, wide_chunk_min_depth=3)),
    ALL3_WC8: (ALL3_CUT_SLOT, dict(wide_chunk_roots=8, wide_chunk_min_depth=3)),
    ALL3_WC4D4: (ALL3_CUT_SLOT, dict(wide_chunk_roots=4, wide_chunk_min_depth=4)),
    ALL3_NOCHUNK: (ALL3_CUT_SLOT, dict(wide_chunk_roots=0, wide_chunk_min_depth=3)),
}
CHUNK_OPTIONS = ('wide_chunk_roots', 'wide_chunk_min_depth')
# T15 batch sizes and the number of root groups of a chunked depth at each one (1 = not chunked).
T15_BATCH_SIZES = (8, 16, 32)
T15_GROUPS = {
    ALL3_WC2: {8: 4, 16: 8, 32: 16},
    ALL3_WC8: {8: 1, 16: 2, 32: 4},
    ALL3_WC4D4: {8: 2, 16: 4, 32: 8},
    ALL3_NOCHUNK: {8: 1, 16: 1, 32: 1},
}
# Batch sizes R > g that g does not divide: the constructor refuses them. The unchunked config has none.
T15_BAD_BATCH_SIZES = {
    ALL3_WC2: (3, 5, 33),
    ALL3_WC8: (12, 20, 36),
    ALL3_WC4D4: (6, 10, 34),
    ALL3_NOCHUNK: (),
}
# The T05 options (I16 + I17 on the merged tree rollout) and T02 chunking (g = 4 from depth 3).
T05_OPTIONS = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True)
WC4 = dict(wide_chunk_roots=4, wide_chunk_min_depth=3)
# Runner options that are not rollout_fast arguments: they change the encoder or how lt_gemm picks its kernels.
RUNNER_ONLY_OPTIONS = ('graph_encoder', 'gemm_backends', 'lt_search', 'lt_tune_mode')
R = 8
G = 4
CLOSE = dict(rtol=1e-6, atol=1e-6)


def tree_inputs(r, seed, layout='late'):
    """Random z [R, 1, 192] and random actions [R, 300, 5, 10] materialized for `layout`."""
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(r, 1, 192, generator=gen)
    plan = O.TreePlan(layout, 'cpu', batch_size=r)
    actions = plan.materialize(torch.randn(r, 300, 5, 10, generator=gen))
    return z, actions


def rollout_options(name):
    """rollout_fast keyword arguments of a cuda_whole_graph config: its RUNNER_OPTIONS without the runner-only
    options, + use_cuda_attn and use_shared_window from CONFIGS."""
    _, _, use_cuda_attn, use_shared = B.CONFIGS[name]
    options = dict(B.RUNNER_OPTIONS[name])
    for key in RUNNER_ONLY_OPTIONS:
        options.pop(key, None)
    options['use_cuda_attn'] = use_cuda_attn
    options['use_shared_window'] = use_shared
    return options


def fake_cuda_model():
    """Stands in for a model in benchmark.get_runner: only parameters() -> one 'cuda' device is used."""
    param = types.SimpleNamespace(device='cuda:0')
    return types.SimpleNamespace(parameters=lambda: iter([param]))


# --------------------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------------------

class T13ConfigTest(unittest.TestCase):
    def test_t13_table(self):
        self.assertEqual(set(B.T13_CONFIGS), set(EXPECTED_T13))
        for name, (base, extra) in EXPECTED_T13.items():
            with self.subTest(name=name):
                table_base, table_extra = B.T13_CONFIGS[name]
                self.assertEqual(table_base, base)
                self.assertEqual(table_extra, extra)
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                expected = dict(B.RUNNER_OPTIONS[base])
                expected.update(extra)
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)
                # The base config is unchanged.
                self.assertNotIn('slot_share_window', B.RUNNER_OPTIONS[base])

    def test_options_written_out(self):
        base = dict(T05_OPTIONS, **WC4)
        self.assertEqual(B.RUNNER_OPTIONS[CUT_SLOT], dict(base, gemm_backends=CUT, slot_share_window=True))
        self.assertEqual(B.RUNNER_OPTIONS[CUTGELU_SLOT], dict(base, gemm_backends=CUT, lt_gelu_epilogue=True,
                                                              slot_share_window=True))
        self.assertEqual(B.RUNNER_OPTIONS[X_SLOT], dict(base, lt_search='exhaustive', slot_share_window=True))
        self.assertEqual(B.RUNNER_OPTIONS[ALL3_CUT_SLOT], dict(base, gemm_backends=CUT, slot_share_window=True,
                                                               **ALL3))
        self.assertEqual(B.RUNNER_OPTIONS[ENC_CUT_SLOT], dict(base, graph_encoder=True, gemm_backends=CUT,
                                                              slot_share_window=True))

    def test_stacks_equal_their_source_tables(self):
        """Each stack is its source configs' options together, with nothing new."""
        # T09 + T11 = T11's _wc4_slot + T09's backend set.
        cut_slot = dict(B.RUNNER_OPTIONS[T11_WC4_SLOT])
        cut_slot['gemm_backends'] = B.RUNNER_OPTIONS[T09_WC4_CUT]['gemm_backends']
        self.assertEqual(B.RUNNER_OPTIONS[CUT_SLOT], cut_slot)
        # T10 + T11 = the T09 + T11 stack + T10's GELU epilogue.
        cutgelu_slot = dict(cut_slot)
        cutgelu_slot['lt_gelu_epilogue'] = B.RUNNER_OPTIONS[T10_WC4_CUTGELU]['lt_gelu_epilogue']
        self.assertEqual(B.RUNNER_OPTIONS[CUTGELU_SLOT], cutgelu_slot)
        # I18 + T11 = T11's _wc4_slot + T12's exhaustive search.
        x_slot = dict(B.RUNNER_OPTIONS[T11_WC4_SLOT])
        x_slot['lt_search'] = B.RUNNER_OPTIONS[T12_X_WC4]['lt_search']
        self.assertEqual(B.RUNNER_OPTIONS[X_SLOT], x_slot)
        # I20-I22: the _all3 config without _x (lt_search) and without graph_encoder, + wc4 + CUTLASS + slot.
        all3 = dict(B.RUNNER_OPTIONS[L14_ALL3])
        del all3['lt_search']
        del all3['graph_encoder']
        all3.update(WC4)
        all3['gemm_backends'] = B.CUTLASS_BACKENDS
        all3['slot_share_window'] = True
        self.assertEqual(B.RUNNER_OPTIONS[ALL3_CUT_SLOT], all3)
        # The graphed-encoder version of the T09 + T11 stack.
        self.assertEqual(B.RUNNER_OPTIONS[ENC_CUT_SLOT], dict(cut_slot, graph_encoder=True))
        self.assertEqual(B.RUNNER_OPTIONS[T05_ENC_WC4], dict(B.RUNNER_OPTIONS[T05_WC4], graph_encoder=True))
        # The extra values are the shared constants of the other tables.
        self.assertEqual(B.CUTLASS_BACKENDS, CUT)
        self.assertEqual(B.L14_SUFFIX_OPTIONS['_all3'], ALL3)

    def test_names_are_accepted_everywhere(self):
        names = list(EXPECTED_T13)
        for name in names:
            with self.subTest(name=name):
                self.assertIn(name, B.CONFIGS)
                self.assertNotIn(name, B.DEFAULT_CUDA_CONFIGS)
                self.assertEqual(B.uses_graph_encoder(name), name == ENC_CUT_SLOT)
                self.assertEqual('_enc_' in name, B.uses_graph_encoder(name))
                self.assertEqual(B.concurrent_parts(name), 0)
                self.assertEqual(B.config_layout(name), 'late')
                self.assertEqual(B.single_request_twin(name), name)
                self.assertEqual(T.check_layout(name), 'late')
                self.assertIn(name, T.sweep_choices())
                self.assertEqual(P.config_kind(name), 'cuda_whole_graph')
                if B.uses_graph_encoder(name):
                    self.assertEqual(P.stage_names_for(name), P.GRAPH_ENCODER_STAGES)
                else:
                    self.assertEqual(P.stage_names_for(name), P.WHOLE_GRAPH_STAGES)
        # The command lines take them (throughput.py --configs / --reference, profile_request.py --configs).
        args = T.parse_args(['--output', 'out/tp.json', '--configs'] + names + ['--reference', CUT_SLOT])
        self.assertEqual(args.configs, names)
        self.assertEqual(args.reference, CUT_SLOT)
        args = P.build_parser().parse_args(['--output-dir', 'unused', '--configs'] + names)
        self.assertEqual(args.configs, names)


# --------------------------------------------------------------------------------------------------
# Runner options (CPU constructor validation only)
# --------------------------------------------------------------------------------------------------

class T13RunnerOptionsTest(unittest.TestCase):
    def test_runner_constructor(self):
        for name in EXPECTED_T13:
            options = B.RUNNER_OPTIONS[name]
            for r in (1, 4, 8, 16):
                with self.subTest(name=name, r=r):
                    # The constructor only validates and stores its arguments, so no model is needed.
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
                    self.assertTrue(runner.slot_share_window)
                    self.assertEqual(runner.wide_chunk_roots, G)
                    self.assertEqual(runner.attn_impl, 'triton_split')
                    self.assertTrue(runner.lt_nocopy)
                    self.assertEqual(runner.rollout_impl, 'fast')
                    self.assertEqual(runner.lt_tune_mode, 'burst')
                    self.assertEqual(runner.graph_encoder, name == ENC_CUT_SLOT)
                    self.assertEqual(runner.lt_gelu_epilogue, name == CUTGELU_SLOT)
                    if name == X_SLOT:
                        self.assertEqual(runner.lt_search, 'exhaustive')
                        self.assertEqual(runner.gemm_backends, LT.DEFAULT_GEMM_BACKENDS)
                    else:
                        self.assertEqual(runner.lt_search, 'heuristic')
                        self.assertEqual(runner.gemm_backends, CUT)
                    for option in ALL3:
                        self.assertEqual(getattr(runner, option), name == ALL3_CUT_SLOT)
        # R must still be a multiple of g once R > g.
        for name in EXPECTED_T13:
            with self.subTest(name=name, r=6):
                with self.assertRaisesRegex(ValueError, 'wide_chunk_roots'):
                    WholeSearchCUDAGraph(None, layout='late', batch_size=6, **B.RUNNER_OPTIONS[name])

    def test_get_runner_and_get_batch_runner(self):
        model = fake_cuda_model()
        for name in EXPECTED_T13:
            with self.subTest(name=name):
                with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
                    single = B.get_runner(model, name)
                    batched = B.get_batch_runner(model, name, R)
                for runner, r in ((single, 1), (batched, R)):
                    self.assertIsInstance(runner, WholeSearchCUDAGraph)
                    self.assertEqual(runner.batch_size, r)
                    self.assertTrue(runner.slot_share_window)
                    self.assertEqual(runner.graph_encoder, B.uses_graph_encoder(name))
        # One config for both: at R = 1 (and R <= 4) the wide depths run as one group, at R = 8 as 2 groups of 4.
        self.assertEqual(FR.chunk_group_count(1, G), 1)
        self.assertEqual(FR.chunk_group_count(4, G), 1)
        self.assertEqual(FR.chunk_group_count(R, G), R // G)

    def test_exhaustive_search_takes_cutlass(self):
        """The one rule the stacks hit was I18 + T09: an exhaustive search needed the default backend set, so the
        CUTLASS + I20-I22 stack runs the heuristic search and the I18 stack has no CUTLASS. I41 (L34) lifted
        it: lt_gemm compares the CUTLASS kernels against the exhaustive choice, so both combinations are accepted."""
        WholeSearchCUDAGraph(None, layout='late', batch_size=R, **dict(B.RUNNER_OPTIONS[X_SLOT], gemm_backends=CUT))
        WholeSearchCUDAGraph(None, layout='late', batch_size=R,
                             **dict(B.RUNNER_OPTIONS[ALL3_CUT_SLOT], lt_search='exhaustive'))
        # Without CUTLASS the exhaustive search takes the whole I20-I22 + slot + wc4 stack.
        x_all3 = dict(B.RUNNER_OPTIONS[ALL3_CUT_SLOT], lt_search='exhaustive')
        del x_all3['gemm_backends']
        WholeSearchCUDAGraph(None, layout='late', batch_size=R, **x_all3)
        # A 'sustained' tune mode still does not combine with an exhaustive search.
        with self.assertRaisesRegex(ValueError, 'burst'):
            WholeSearchCUDAGraph(None, layout='late', batch_size=R,
                                 **dict(B.RUNNER_OPTIONS[ALL3_CUT_SLOT], lt_search='exhaustive',
                                        lt_tune_mode='sustained'))


# --------------------------------------------------------------------------------------------------
# Rollouts (CPU)
# --------------------------------------------------------------------------------------------------

class T13RolloutTest(unittest.TestCase):
    """Each T13 config's rollout options at R = 8 (g = 4) vs the plain T05 rollout."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def test_rollout_options(self):
        """Only the runner-only options are left out of the rollout (they change the encoder or the kernel choice)."""
        for name in EXPECTED_T13:
            with self.subTest(name=name):
                options = rollout_options(name)
                dropped = set(B.RUNNER_OPTIONS[name]) - set(options)
                self.assertLessEqual(dropped, set(RUNNER_ONLY_OPTIONS))
                self.assertTrue(options['slot_share_window'])
                self.assertEqual(options['wide_chunk_roots'], G)
                self.assertEqual(options['wide_chunk_min_depth'], 3)
        self.assertNotIn('slot_share_window', rollout_options(T05_PLAIN))
        self.assertNotIn('wide_chunk_roots', rollout_options(T05_PLAIN))

    @torch.inference_mode()
    def test_rollouts_match_the_plain_rollout(self):
        model = self.model
        z, actions = tree_inputs(R, 1301)
        plain_options = rollout_options(T05_PLAIN)
        self.assertEqual(plain_options, dict(T05_OPTIONS, use_cuda_attn=False, use_shared_window=True))
        plain = FR.rollout_fast(model, z, actions, 'late', **plain_options)
        # The plain T05 rollout is still the optimized.rollout result.
        reference = O.rollout(model, z, actions, 'late', raw_ops=True)
        torch.testing.assert_close(plain, reference, rtol=1e-5, atol=1e-5)
        for name in EXPECTED_T13:
            with self.subTest(name=name):
                out = FR.rollout_fast(model, z, actions, 'late', **rollout_options(name))
                self.assertEqual(tuple(out.shape), (R, 300, 192))
                torch.testing.assert_close(out, plain, **CLOSE)
                for root in range(R):
                    diff = float((out[root] - plain[root]).abs().max())
                    self.assertLessEqual(diff, 1e-6, f'{name} root {root}')

    @torch.inference_mode()
    def test_rollouts_run_the_stacked_paths(self):
        """Spies: the equality above is not a no-op. Each config runs the slot step once per 4-root group at depth 3
        (no plain window step), its merged slot GEMM has the rows of one group (120 slot-0 + 240 x 2 = 600), the
        I20 shortcut runs in every layer only for the I20-I22 stack, and only the T10 stack calls the GELU GEMM."""
        model = self.model
        z, actions = tree_inputs(R, 1302)
        slot_shape = LT.GemmShape(150 * G, 3072, 192, False)
        for name in EXPECTED_T13:
            with self.subTest(name=name):
                with (mock.patch.object(FR, 'fast_slot_window_step', wraps=FR.fast_slot_window_step) as slot_spy,
                      mock.patch.object(FR, 'fast_window_step', wraps=FR.fast_window_step) as window_spy,
                      mock.patch.object(FR, 'depth0_shortcut_attention',
                                        wraps=FR.depth0_shortcut_attention) as d0_spy):
                    with LT.recording() as recorded:
                        FR.rollout_fast(model, z, actions, 'late', **rollout_options(name))
                shapes = LT.count_shapes(recorded)
                self.assertEqual(slot_spy.call_count, R // G)
                self.assertEqual(window_spy.call_count, 0)
                self.assertEqual(shapes.get(slot_shape, 0), 6 * (R // G))
                self.assertNotIn(LT.GemmShape(180 * G, 3072, 192, False), shapes)  # no plain depth-3 window step
                self.assertNotIn(LT.GemmShape(150 * R, 3072, 192, False), shapes)  # not all 8 roots at once
                if name == ALL3_CUT_SLOT:
                    self.assertEqual(d0_spy.call_count, 6)
                else:
                    self.assertEqual(d0_spy.call_count, 0)
                gelu_calls = 0
                for shape in shapes:
                    if shape.gelu:
                        gelu_calls += shapes[shape]
                if name == CUTGELU_SLOT:
                    self.assertGreater(gelu_calls, 0)
                else:
                    self.assertEqual(gelu_calls, 0)


# --------------------------------------------------------------------------------------------------
# T14: the unified latency + throughput config (CPU)
# --------------------------------------------------------------------------------------------------

def numbered_images(batch_size, start):
    """[R, 1, 3, 224, 224] images; image i is filled with the value start + i."""
    images = torch.zeros(batch_size, 1, 3, 224, 224)
    for i in range(batch_size):
        images[i].fill_(start + i)
    return images


class T14ConfigTest(unittest.TestCase):
    def test_t14_table(self):
        self.assertEqual(B.T14_CONFIGS, EXPECTED_T14)
        for name, (base, extra) in EXPECTED_T14.items():
            with self.subTest(name=name):
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                expected = dict(B.RUNNER_OPTIONS[base])
                expected.update(extra)
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)
                # The base is still the T13 stack, unchanged (no graphed encoder).
                self.assertIn(base, B.T13_CONFIGS)
                self.assertNotIn(name, B.T13_CONFIGS)
                self.assertNotIn('graph_encoder', B.RUNNER_OPTIONS[base])

    def test_options_written_out(self):
        expected = dict(T05_OPTIONS, **WC4)
        expected.update(ALL3)
        expected['gemm_backends'] = CUT
        expected['slot_share_window'] = True
        expected['graph_encoder'] = True
        self.assertEqual(B.RUNNER_OPTIONS[ENC_ALL3_CUT_SLOT], expected)
        # The same as the source + graph_encoder, and as T13's graphed-encoder stack + I20-I22.
        self.assertEqual(B.RUNNER_OPTIONS[ENC_ALL3_CUT_SLOT], dict(B.RUNNER_OPTIONS[ALL3_CUT_SLOT], graph_encoder=True))
        self.assertEqual(B.RUNNER_OPTIONS[ENC_ALL3_CUT_SLOT], dict(B.RUNNER_OPTIONS[ENC_CUT_SLOT], **ALL3))

    def test_rollout_is_the_source_rollout(self):
        """graph_encoder only changes the image encode, so the search rollout is the T13 source's exactly."""
        self.assertIn('graph_encoder', RUNNER_ONLY_OPTIONS)
        self.assertEqual(rollout_options(ENC_ALL3_CUT_SLOT), rollout_options(ALL3_CUT_SLOT))

    def test_names_are_accepted_everywhere(self):
        name = ENC_ALL3_CUT_SLOT
        self.assertIn(name, B.CONFIGS)
        self.assertNotIn(name, B.DEFAULT_CUDA_CONFIGS)
        self.assertTrue(B.uses_graph_encoder(name))
        self.assertFalse(B.uses_graph_encoder(ALL3_CUT_SLOT))
        self.assertIn('_enc_', name)
        self.assertFalse(B.uses_triton_templates(name))
        self.assertEqual(B.concurrent_parts(name), 0)
        self.assertEqual(B.config_layout(name), 'late')
        self.assertEqual(B.single_request_twin(name), name)
        # The batch sweep runs graph_encoder configs at R > 1 (T03).
        self.assertEqual(B.batch_sweep_configs([name]), [name])
        self.assertEqual(T.check_layout(name), 'late')
        self.assertIn(name, T.sweep_choices())
        self.assertEqual(P.config_kind(name), 'cuda_whole_graph')
        self.assertEqual(P.stage_names_for(name), P.GRAPH_ENCODER_STAGES)
        # The command lines take it (throughput.py --configs / --reference, profile_request.py --configs).
        names = [ALL3_CUT_SLOT, name]
        args = T.parse_args(['--output', 'out/tp.json', '--configs'] + names + ['--reference', ALL3_CUT_SLOT])
        self.assertEqual(args.configs, names)
        self.assertEqual(args.reference, ALL3_CUT_SLOT)
        args = P.build_parser().parse_args(['--output-dir', 'unused', '--configs', name])
        self.assertEqual(args.configs, [name])


class T14RunnerOptionsTest(unittest.TestCase):
    def check_runner(self, runner, r):
        self.assertIsInstance(runner, WholeSearchCUDAGraph)
        self.assertEqual(runner.batch_size, r)
        self.assertEqual(runner.layout, 'late')
        self.assertTrue(runner.use_shared_window)
        self.assertFalse(runner.use_cuda_attn)
        self.assertTrue(runner.graph_encoder)
        self.assertTrue(runner.hoist_conditioning)
        self.assertTrue(runner.merge_shared_window)
        self.assertEqual(runner.gemm_impl, 'cublaslt')
        self.assertEqual(runner.attn_impl, 'triton_split')
        self.assertTrue(runner.lt_nocopy)
        self.assertTrue(runner.slot_share_window)
        self.assertEqual(runner.wide_chunk_roots, G)
        self.assertEqual(runner.wide_chunk_min_depth, 3)
        self.assertEqual(runner.rollout_impl, 'fast')
        self.assertEqual(runner.lt_tune_mode, 'burst')
        self.assertEqual(runner.lt_search, 'heuristic')
        self.assertEqual(runner.gemm_backends, CUT)
        self.assertFalse(runner.lt_gelu_epilogue)
        for option in ALL3:
            self.assertTrue(getattr(runner, option), option)

    def test_runner_constructor(self):
        options = B.RUNNER_OPTIONS[ENC_ALL3_CUT_SLOT]
        for r in T14_BATCH_SIZES:
            with self.subTest(r=r):
                # The constructor only validates and stores its arguments, so no model is needed.
                runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
                self.check_runner(runner, r)
                self.assertEqual(FR.chunk_group_count(r, G), T14_GROUPS[r])
        # R must still be a multiple of g once R > g.
        with self.assertRaisesRegex(ValueError, 'wide_chunk_roots'):
            WholeSearchCUDAGraph(None, layout='late', batch_size=6, **options)
        # I41 (L34): the exhaustive search also takes the CUTLASS backend set with the graphed encoder.
        WholeSearchCUDAGraph(None, layout='late', batch_size=R, **dict(options, lt_search='exhaustive'))

    def test_get_runner_and_get_batch_runner(self):
        model = fake_cuda_model()
        runners = {}
        with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
            runners[1] = B.get_runner(model, ENC_ALL3_CUT_SLOT)
            for r in (8, 16):
                runners[r] = B.get_batch_runner(model, ENC_ALL3_CUT_SLOT, r)
                self.assertIs(B.get_runner(model, ENC_ALL3_CUT_SLOT, r), runners[r])
        for r in T14_BATCH_SIZES:
            with self.subTest(r=r):
                self.check_runner(runners[r], r)

    def test_graph_encoder_staging_with_chunking(self):
        """The R observations + R goals are staged as one batch of 2R (the T03 layout: rows 0..R-1 the observations,
        rows R..2R-1 the goals), so the root-major encoder output gives each 4-root group of the chunked depths the
        images of its own roots (group j = roots 4j .. 4j + 3)."""
        options = B.RUNNER_OPTIONS[ENC_ALL3_CUT_SLOT]
        for r in T14_BATCH_SIZES:
            with self.subTest(r=r):
                runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
                runner._enc_in = torch.zeros(encoder_input_shape(r))
                pixels = numbered_images(r, 0)
                goals = numbered_images(r, 100)
                runner._stage_images(pixels, goals)
                self.assertEqual(tuple(runner._enc_in.shape), (2 * r, 1, 3, 224, 224))
                self.assertTrue(torch.equal(runner._enc_in[0:r], pixels))
                self.assertTrue(torch.equal(runner._enc_in[r:2 * r], goals))
                # A stand-in encoder output: row i holds the value of staged image i in all 192 features.
                values = runner._enc_in[:, :, 0, 0, 0]
                emb = values.unsqueeze(-1).expand(2 * r, 1, 192)
                z, target = split_encoder_output(emb, r)
                self.assertEqual(tuple(z.shape), (r, 1, 192))
                self.assertEqual(tuple(target.shape), (r, 192))
                groups = FR.chunk_group_count(r, G)
                self.assertEqual(groups, T14_GROUPS[r])
                size = r // groups
                for group in range(groups):
                    roots = list(range(group * size, (group + 1) * size))
                    group_z = FR.group_rows(z, group, groups)
                    group_target = FR.group_rows(target, group, groups)
                    self.assertEqual(group_z[:, 0, 0].tolist(), [float(root) for root in roots])
                    self.assertEqual(group_target[:, 0].tolist(), [100.0 + root for root in roots])


# --------------------------------------------------------------------------------------------------
# T15: chunk-size variants of the T13 best (CPU)
# --------------------------------------------------------------------------------------------------

def without_chunk_options(options):
    """A copy of `options` without the two T02 chunk options."""
    result = dict(options)
    for key in CHUNK_OPTIONS:
        result.pop(key, None)
    return result


class T15ConfigTest(unittest.TestCase):
    def test_t15_table(self):
        self.assertEqual(B.T15_BASE, ALL3_CUT_SLOT)
        self.assertEqual(B.T15_CONFIGS, EXPECTED_T15)
        for name, (base, extra) in EXPECTED_T15.items():
            with self.subTest(name=name):
                self.assertEqual(set(extra), set(CHUNK_OPTIONS))
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                expected = dict(B.RUNNER_OPTIONS[base])
                expected.update(extra)
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)
                # The base is still the T13 stack with g = 4 from depth 3.
                self.assertIn(base, B.T13_CONFIGS)
                self.assertNotIn(name, B.T13_CONFIGS)
                self.assertNotIn(name, B.T14_CONFIGS)
                self.assertEqual(B.RUNNER_OPTIONS[base]['wide_chunk_roots'], G)
                self.assertEqual(B.RUNNER_OPTIONS[base]['wide_chunk_min_depth'], 3)

    def test_only_the_chunk_options_differ(self):
        source = B.RUNNER_OPTIONS[ALL3_CUT_SLOT]
        for name, (base, extra) in EXPECTED_T15.items():
            with self.subTest(name=name):
                options = B.RUNNER_OPTIONS[name]
                # The same keys as the source, and equal values apart from the chunk options.
                self.assertEqual(set(options), set(source))
                self.assertEqual(without_chunk_options(options), without_chunk_options(source))
                for key in CHUNK_OPTIONS:
                    self.assertEqual(options[key], extra[key])
                # The rollout options differ in the same way only.
                rollout = rollout_options(name)
                source_rollout = rollout_options(ALL3_CUT_SLOT)
                self.assertEqual(without_chunk_options(rollout), without_chunk_options(source_rollout))

    def test_options_written_out(self):
        stack = dict(T05_OPTIONS, gemm_backends=CUT, slot_share_window=True, **ALL3)
        expected = {
            ALL3_WC2: dict(stack, wide_chunk_roots=2, wide_chunk_min_depth=3),
            ALL3_WC8: dict(stack, wide_chunk_roots=8, wide_chunk_min_depth=3),
            ALL3_WC4D4: dict(stack, wide_chunk_roots=4, wide_chunk_min_depth=4),
            ALL3_NOCHUNK: dict(stack, wide_chunk_roots=0, wide_chunk_min_depth=3),
        }
        for name, options in expected.items():
            with self.subTest(name=name):
                self.assertEqual(B.RUNNER_OPTIONS[name], options)
        # The source itself is the same stack with g = 4 from depth 3.
        self.assertEqual(B.RUNNER_OPTIONS[ALL3_CUT_SLOT], dict(stack, **WC4))

    def test_names_are_accepted_everywhere(self):
        names = list(EXPECTED_T15)
        for name in names:
            with self.subTest(name=name):
                self.assertIn(name, B.CONFIGS)
                self.assertNotIn(name, B.DEFAULT_CUDA_CONFIGS)
                self.assertFalse(B.uses_graph_encoder(name))
                self.assertNotIn('_enc_', name)
                self.assertFalse(B.uses_triton_templates(name))
                self.assertEqual(B.concurrent_parts(name), 0)
                self.assertEqual(B.config_layout(name), 'late')
                self.assertEqual(B.single_request_twin(name), name)
                self.assertEqual(B.batch_sweep_configs([name]), [name])
                self.assertEqual(T.check_layout(name), 'late')
                self.assertIn(name, T.sweep_choices())
                self.assertEqual(P.config_kind(name), 'cuda_whole_graph')
                self.assertEqual(P.stage_names_for(name), P.WHOLE_GRAPH_STAGES)
        # The command lines take them (throughput.py --configs / --reference, profile_request.py --configs).
        configs = [ALL3_CUT_SLOT] + names
        args = T.parse_args(['--output', 'out/tp.json', '--configs'] + configs + ['--reference', ALL3_CUT_SLOT])
        self.assertEqual(args.configs, configs)
        self.assertEqual(args.reference, ALL3_CUT_SLOT)
        args = P.build_parser().parse_args(['--output-dir', 'unused', '--configs'] + names)
        self.assertEqual(args.configs, names)


class T15RunnerOptionsTest(unittest.TestCase):
    def check_runner(self, runner, name, r):
        extra = EXPECTED_T15[name][1]
        self.assertIsInstance(runner, WholeSearchCUDAGraph)
        self.assertEqual(runner.batch_size, r)
        self.assertEqual(runner.layout, 'late')
        self.assertTrue(runner.use_shared_window)
        self.assertFalse(runner.use_cuda_attn)
        self.assertFalse(runner.graph_encoder)
        self.assertTrue(runner.hoist_conditioning)
        self.assertTrue(runner.merge_shared_window)
        self.assertEqual(runner.gemm_impl, 'cublaslt')
        self.assertEqual(runner.attn_impl, 'triton_split')
        self.assertTrue(runner.lt_nocopy)
        self.assertTrue(runner.slot_share_window)
        self.assertEqual(runner.wide_chunk_roots, extra['wide_chunk_roots'])
        self.assertEqual(runner.wide_chunk_min_depth, extra['wide_chunk_min_depth'])
        self.assertEqual(runner.rollout_impl, 'fast')
        self.assertEqual(runner.lt_tune_mode, 'burst')
        self.assertEqual(runner.lt_search, 'heuristic')
        self.assertEqual(runner.gemm_backends, CUT)
        self.assertFalse(runner.lt_gelu_epilogue)
        for option in ALL3:
            self.assertTrue(getattr(runner, option), option)

    def test_runner_constructor(self):
        for name in EXPECTED_T15:
            options = B.RUNNER_OPTIONS[name]
            for r in T15_BATCH_SIZES:
                with self.subTest(name=name, r=r):
                    # The constructor only validates and stores its arguments, so no model is needed.
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
                    self.check_runner(runner, name, r)
                    groups = FR.chunk_group_count(r, runner.wide_chunk_roots)
                    self.assertEqual(groups, T15_GROUPS[name][r])

    def test_divisibility_errors(self):
        """g must divide R once R > g: every chunked variant refuses its bad batch sizes."""
        for name, bad_sizes in T15_BAD_BATCH_SIZES.items():
            options = B.RUNNER_OPTIONS[name]
            roots = options['wide_chunk_roots']
            for r in bad_sizes:
                with self.subTest(name=name, r=r):
                    self.assertGreater(r, roots)
                    self.assertNotEqual(r % roots, 0)
                    with self.assertRaisesRegex(ValueError, 'wide_chunk_roots'):
                        WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
        # The unchunked config takes every batch size the chunked ones refuse.
        options = B.RUNNER_OPTIONS[ALL3_NOCHUNK]
        for bad_sizes in T15_BAD_BATCH_SIZES.values():
            for r in bad_sizes:
                with self.subTest(name=ALL3_NOCHUNK, r=r):
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
                    self.check_runner(runner, ALL3_NOCHUNK, r)
                    self.assertEqual(FR.chunk_group_count(r, runner.wide_chunk_roots), 1)
        # The source (g = 4) refuses R = 6 like the T13 stacks; the d4 variant has the same g, so the same rule.
        for name in (ALL3_CUT_SLOT, ALL3_WC4D4):
            with self.subTest(name=name, r=6):
                with self.assertRaisesRegex(ValueError, 'wide_chunk_roots'):
                    WholeSearchCUDAGraph(None, layout='late', batch_size=6, **B.RUNNER_OPTIONS[name])

    def test_g_at_least_r_is_one_group(self):
        """At R <= g a chunked depth runs as one group (R = 1 / 2 here; g = 8 at R = 8 is in T15_GROUPS)."""
        for name in EXPECTED_T15:
            options = B.RUNNER_OPTIONS[name]
            for r in (1, 2):
                with self.subTest(name=name, r=r):
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
                    self.check_runner(runner, name, r)
                    self.assertEqual(FR.chunk_group_count(r, runner.wide_chunk_roots), 1)

    def test_get_runner_and_get_batch_runner(self):
        model = fake_cuda_model()
        for name in EXPECTED_T15:
            runners = {}
            with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
                runners[1] = B.get_runner(model, name)
                for r in T15_BATCH_SIZES:
                    runners[r] = B.get_batch_runner(model, name, r)
                    self.assertIs(B.get_runner(model, name, r), runners[r])
            for r, runner in runners.items():
                with self.subTest(name=name, r=r):
                    self.check_runner(runner, name, r)


if __name__ == '__main__':
    unittest.main()
