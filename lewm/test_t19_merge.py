"""T19 tests: the latency options I33-I38 combined with the batched configs (T19_CONFIGS). CPU only.

I35 (narrow_async, L27 '_as') adds cp.async pipelined SIMT variants that are bitwise equal to the old tiles. I38
(window_ahead, L30 '_wa') runs the depth-3 window's slots 0 / 1 at prefix positions 1 / 2. The CUDA-only paths run
their CPU fallbacks.
  - the T19 configs (T17 + I35, T16 + I35, T17 + I35 + I38 without slot sharing); no other config sets the options;
  - the runner build runs in the async mode and in the runner's tune mode, backend set and search mode;
  - chunked rollouts with the T19 options equal the unchunked rollout within 1e-5, and the I38 steps run per group;
  - the I35-I37 key elements keep each (setting, async) decision separate.

Run: cd lewm && python -m unittest test_t19_merge -v
"""
import contextlib
import io
import types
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
from test_t07_tune_mode import isolate_choice_table

T14_BEST = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot'
T16_BEST = T14_BEST + '_skl_sn'
T17_BEST = T16_BEST + '_t17'
T19_T17_AS = T17_BEST + '_as'
T19_T16_AS = T16_BEST + '_as'
T19_T17_AS_WA = T17_BEST + '_as_wa'
THEIR_BEST = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms_as'
AS = dict(narrow_async=True)
WA = dict(window_ahead=True)
# config name -> (base config, extra options, dropped options)
EXPECTED_T19 = {
    T19_T17_AS: (T17_BEST, AS, ()),
    T19_T16_AS: (T16_BEST, AS, ()),
    T19_T17_AS_WA: (T17_BEST, dict(AS, **WA), ('slot_share_window',)),
}
CHUNK_KEYS = ('wide_chunk_roots', 'wide_chunk_min_depth')
RUNNER_ONLY = ('graph_encoder', 'gemm_backends', 'lt_search', 'lt_tune_mode', 'encoder_fast', 'narrow_async',
               'narrow_stages6', 'narrow_cold0', 'narrow_async_prefer', 'l2_prefetch')
CUT = ('cublaslt', 'cutlass')
R = 4
G = 2
GROUPS = R // G
DEV = 'cuda:0'  # a device string with an index: the keys need no CUDA


class Stop(Exception):
    pass


def tree_inputs(r, seed, layout='late'):
    """Random z [R, 1, 192] and random actions [R, 300, 5, 10] materialized for `layout`."""
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(r, 1, 192, generator=gen)
    plan = O.TreePlan(layout, 'cpu', batch_size=r)
    actions = plan.materialize(torch.randn(r, 300, 5, 10, generator=gen))
    return z, actions


def fake_cuda_model():
    """Stands in for a model in benchmark.get_runner: only parameters() -> one 'cuda' device is used."""
    param = types.SimpleNamespace(device='cuda:0')
    return types.SimpleNamespace(parameters=lambda: iter([param]))


def fake_tune_report():
    """What the mocked lt_gemm.tune_shapes returns (enough for summarize_report)."""
    weighted = dict(default_us=1.0, chosen_us=1.0, speedup=1.0)
    return dict(shapes=[], weighted=weighted, path='/tmp/fake.json', tune_seconds=0.0,
                compute_type='CUBLAS_COMPUTE_32F')


def fake_summary():
    """What the mocked summarize_partials / summarize_narrow return (enough for the runner's print)."""
    weighted = dict(current_us=1.0, chosen_us=1.0, chosen_calls=0, speedup=1.0)
    return dict(path='/tmp/fake.json', shapes={}, weighted=weighted, tune_seconds=0.0)


def active_setting():
    """(search mode, tune mode, backend set, async mode) active now."""
    return LT.active_search(), LT.active_tune_mode(), LT.active_gemm_backends(), NG.active_async()


def rollout_options(name):
    """The rollout_fast keyword arguments of a config's runner options, without the chunk options."""
    kept = dict(B.RUNNER_OPTIONS[name])
    for key in RUNNER_ONLY + CHUNK_KEYS:
        kept.pop(key, None)
    return kept


# --------------------------------------------------------------------------------------------------
# Registry and runner options
# --------------------------------------------------------------------------------------------------

class T19ConfigTest(unittest.TestCase):
    def test_t19_table(self):
        self.assertEqual(B.T19_LATENCY_BEST, T17_BEST)
        self.assertEqual(B.T19_THROUGHPUT_BEST, T16_BEST)
        self.assertEqual(B.T19_CONFIGS, EXPECTED_T19)
        for name, (base, extra, dropped) in EXPECTED_T19.items():
            with self.subTest(name=name):
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                expected = dict(B.RUNNER_OPTIONS[base])
                for key in dropped:
                    del expected[key]
                expected.update(extra)
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)

    def test_option_values_are_theirs(self):
        """I35 / I38 are the L27 '_as' / L30 '_wa' values; the L28 best is L28_BEST = L27_BEST + '_as'."""
        self.assertEqual(B.L27_SUFFIX_OPTIONS['_as'], AS)
        self.assertEqual(B.L30_SUFFIX_OPTIONS['_wa'], WA)
        self.assertEqual(B.T19_AS_OPTIONS, AS)
        self.assertEqual(B.T19_WA_OPTIONS, WA)
        self.assertEqual(B.L28_BEST, THEIR_BEST)
        self.assertEqual(B.RUNNER_OPTIONS[THEIR_BEST], dict(B.RUNNER_OPTIONS[B.L25_BEST], **AS))
        self.assertEqual(B.RUNNER_OPTIONS[B.L30_BEST + '_wa'], dict(B.RUNNER_OPTIONS[THEIR_BEST], **WA))
        # The rejected I34 / I36 / I37 options are not in T19.
        for name in EXPECTED_T19:
            for key in ('l2_prefetch', 'narrow_stages6', 'narrow_cold0', 'narrow_async_prefer'):
                self.assertNotIn(key, B.RUNNER_OPTIONS[name])

    def test_options_written_out(self):
        t16 = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True, wide_chunk_roots=4, wide_chunk_min_depth=3, gemm_backends=CUT,
                   slot_share_window=True, graph_encoder=True, d0_shortcut=True, flat_mod_gather=True, kv_slots=True,
                   splitk_fuse='lt', narrow_gemm='simt')
        t17 = dict(t16, fuse_partials=True, side_norm=True, d2_three_part=True, narrow_rows=192, encoder_fast=True,
                   merged_stream=True)
        self.assertEqual(B.RUNNER_OPTIONS[T16_BEST], t16)  # the bases are unchanged
        self.assertEqual(B.RUNNER_OPTIONS[T17_BEST], t17)
        self.assertEqual(B.RUNNER_OPTIONS[T19_T17_AS], dict(t17, narrow_async=True))
        self.assertEqual(B.RUNNER_OPTIONS[T19_T16_AS], dict(t16, narrow_async=True))
        wa = dict(t17, narrow_async=True, window_ahead=True)
        del wa['slot_share_window']
        self.assertEqual(B.RUNNER_OPTIONS[T19_T17_AS_WA], wa)

    def test_slot_sharing_and_i38_do_not_compose(self):
        """I38 de-duplicates the depth-3 window's slot 0 itself, so slot_share_window=True is rejected (the reason the
        '_as_wa' config drops it)."""
        with_slot = dict(B.RUNNER_OPTIONS[T19_T17_AS], window_ahead=True)
        with self.assertRaisesRegex(ValueError, 'slot_share_window'):
            WholeSearchCUDAGraph(None, layout='late', batch_size=8, **with_slot)
        with self.assertRaisesRegex(ValueError, 'slot_share_window'):
            FR.check_window_ahead_options(True, True, True, True, True, 'triton_split', 'native', True)
        FR.check_window_ahead_options(True, True, True, True, True, 'triton_split', 'native', False)

    def test_existing_configs_keep_their_defaults(self):
        """Only the latency tables (L27-L41), T19 and the T20 / T21 / T23 variants of T19 set narrow_async /
        window_ahead. (L32 (I40) builds on the latency best ..._as; L34 (I41) is that best + CUTLASS candidates;
        L35-L41 (I42-I47) are later latency bests.)"""
        theirs = set()
        for best, table in ((B.L27_BEST, B.L27_SUFFIX_OPTIONS), (B.L28_BEST, B.L28_SUFFIX_OPTIONS),
                            (B.L29_BEST, B.L29_SUFFIX_OPTIONS), (B.L30_BEST, B.L30_SUFFIX_OPTIONS),
                            (B.L32_BEST, B.L32_SUFFIX_OPTIONS), (B.L34_BEST, B.L34_SUFFIX_OPTIONS),
                            (B.L35_BEST, B.L35_SUFFIX_OPTIONS),
                            (B.RT1_BEST, B.RT1_SUFFIX_OPTIONS),
                            (B.I43_BEST, B.I43_SUFFIX_OPTIONS),
                            (B.L39_BEST, B.L39_SUFFIX_OPTIONS),
                            (B.L40_BEST, B.L40_SUFFIX_OPTIONS),
                            (B.I47_BEST, B.I47_SUFFIX_OPTIONS),
                            (B.I48_BEST, B.I48_SUFFIX_OPTIONS),
                            (B.I49_BUDGET_BEST, B.I49_BUDGET_SUFFIX_OPTIONS),
                            (B.I49_BEST, B.I49_SUFFIX_OPTIONS),
                            (B.I50_BEST, B.I50_SUFFIX_OPTIONS),
                            (B.I50_BUDGET_BEST, B.I50_BUDGET_SUFFIX_OPTIONS),
                            (B.I53_BEST, B.I53_SUFFIX_OPTIONS),
                            (B.I55_BEST, B.I55_SUFFIX_OPTIONS),
                            (B.I59_BEST, B.I59_SUFFIX_OPTIONS),
                            (B.I60_BEST, B.I60_SUFFIX_OPTIONS)):
            for suffix in table:
                theirs.add(best + suffix)
        for name, options in B.RUNNER_OPTIONS.items():
            if name in theirs or name in B.T19_CONFIGS:
                continue
            if name in B.T20_CONFIGS or name in B.T21_CONFIGS:
                continue  # T20 / T21 copy T19's options (test_t20_t21)
            if name in B.T23_CONFIGS:
                continue  # T23 copies T19's options (test_t23_merge)
            if name in B.T24_CONFIGS:
                continue  # T24: T19 + the I45 budget up to a batch size R (test_t24_rbudget.py)
            if name in B.T26_CONFIGS:
                continue   # T26: T24 + l2_discard (test_t26_discard.py)
            if name in B.T27_CONFIGS:
                continue   # T27: T24 + chunking from depth 4 (test_t27_chunk_depth.py)
            if name in B.T28_CONFIGS:
                continue   # T28: T27 _cd4 + a group size per depth (test_t28_depth_groups.py)
            if name in B.T29_CONFIGS:
                continue   # T29: T27 _cd4 + other root-group sizes (test_t29_configs.py)
            if name in B.T31_CONFIGS:
                continue   # T31: T27 _cd4 + depth 4 one root at a time (test_t31_configs.py)
            if name in B.T30_CONFIGS:
                continue   # T30: T27 _cd4 + the I48 value order (test_t30_merge.py)
            for option in ('narrow_async', 'window_ahead', 'narrow_stages6', 'narrow_cold0', 'narrow_async_prefer'):
                self.assertNotIn(option, options, name)

    def test_names_are_accepted_everywhere(self):
        names = list(EXPECTED_T19)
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
        args = T.parse_args(['--output', 'out/tp.json', '--configs'] + names + ['--reference', T16_BEST])
        self.assertEqual(args.configs, names)
        args = P.build_parser().parse_args(['--output-dir', 'unused', '--configs'] + names)
        self.assertEqual(args.configs, names)


    def test_runner_constructor(self):
        for name in EXPECTED_T19:
            options = B.RUNNER_OPTIONS[name]
            for r in (1, 4, 8, 16):
                with self.subTest(name=name, r=r):
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
                    self.assertEqual(runner.rollout_impl, 'fast')
                    self.assertTrue(runner.narrow_async)
                    self.assertFalse(runner.narrow_stages6)
                    self.assertFalse(runner.narrow_cold0)
                    self.assertIsNone(runner.narrow_async_prefer)
                    self.assertEqual(runner.l2_prefetch, 'off')
                    self.assertEqual(runner.wide_chunk_roots, 4)
                    self.assertEqual(runner.gemm_backends, CUT)
                    self.assertEqual(runner.lt_search, 'heuristic')
                    self.assertEqual(runner.window_ahead, name == T19_T17_AS_WA)
                    self.assertEqual(runner.slot_share_window, name != T19_T17_AS_WA)
                    self.assertEqual(runner.merged_stream, name != T19_T16_AS)

    def test_every_chunk_setting(self):
        """The T19 options are accepted with a 'sustained' tune mode (T07) and every chunk setting (T02)."""
        for name in EXPECTED_T19:
            options = dict(B.RUNNER_OPTIONS[name], lt_tune_mode='sustained')
            WholeSearchCUDAGraph(None, layout='late', batch_size=8, **options)
            for roots, min_depth in ((2, 3), (8, 3), (4, 0), (4, 1), (4, 2), (4, 4), (0, 3)):
                with self.subTest(name=name, roots=roots, min_depth=min_depth):
                    chunked = dict(B.RUNNER_OPTIONS[name], wide_chunk_roots=roots, wide_chunk_min_depth=min_depth)
                    WholeSearchCUDAGraph(None, layout='late', batch_size=8, **chunked)
        # I35 still needs the SIMT kernels, chunked or not.
        bad = dict(B.RUNNER_OPTIONS[T19_T16_AS], narrow_gemm='off', splitk_fuse='off')
        with self.assertRaises(ValueError):
            WholeSearchCUDAGraph(None, layout='late', batch_size=8, **bad)

    def test_get_runner_and_get_batch_runner(self):
        model = fake_cuda_model()
        for name in EXPECTED_T19:
            with self.subTest(name=name):
                with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
                    runner = B.get_runner(model, name)
                    batch = B.get_batch_runner(model, name, 8)
                self.assertEqual(runner.batch_size, 1)
                self.assertEqual(batch.batch_size, 8)
                self.assertTrue(batch.narrow_async)


class T19RunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def build_until_compile(self, name, r):
        """_build with tune_shapes / tune_partials / tune_narrow and torch.compile mocked; FR.rollout_fast spied.
        Returns (the cem_round given to torch.compile, the spied tuner calls, the kwargs of every eager rollout)."""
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
            seen['tune'] = active_setting()
            return fake_tune_report()

        def narrow_spy(sites, **kwargs):
            seen['narrow'] = (list(sites), kwargs, active_setting())
            return dict(fake_tune_report())

        def fake_compile(fn, **kwargs):
            compiled.append(fn)
            raise Stop()

        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', side_effect=tune_spy),
              mock.patch.object(LT, 'tune_partials', return_value=fake_tune_report()),
              mock.patch.object(LT, 'summarize_partials', return_value=fake_summary()),
              mock.patch.object(NG, 'tune_narrow', side_effect=narrow_spy),
              mock.patch.object(NG, 'summarize_narrow', return_value=fake_summary()),
              mock.patch.object(FR, 'rollout_fast', side_effect=rollout_spy),
              mock.patch.object(CP.torch, 'compile', side_effect=fake_compile),
              contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaises(Stop):
                runner._build(torch.device('cpu'))
        self.assertEqual(active_setting(), ('heuristic', 'burst', LT.DEFAULT_GEMM_BACKENDS, False))  # restored
        return compiled[0], seen, rollouts

    def test_build_holds_async_mode_and_the_setting(self):
        """_build_runner runs inside async_mode(narrow_async) and the runner's tune mode / backend set / search."""
        for name, narrow_async in ((T17_BEST, False), (T19_T17_AS, True), (T19_T16_AS, True),
                                   (T19_T17_AS_WA, True)):
            seen = []
            options = dict(B.RUNNER_OPTIONS[name], lt_tune_mode='sustained')
            runner = WholeSearchCUDAGraph(self.model, layout='late', **options)
            runner.effective_gemm_backends = CUT
            with mock.patch.object(runner, '_build_runner', side_effect=lambda device: seen.append(active_setting())):
                runner._build('cpu')
            with self.subTest(name=name):
                self.assertEqual(seen, [('heuristic', 'sustained', CUT, narrow_async)])
                self.assertEqual(active_setting(), ('heuristic', 'burst', LT.DEFAULT_GEMM_BACKENDS, False))

    @torch.inference_mode()
    def test_recordings_run_the_chunked_i38_rollout(self):
        """R = 8, g = 4: the lt_gemm and narrow recordings get window_ahead and the chunk options; the narrow tuner
        runs in the runner's setting (async on) on the sites of the chunked I38 rollout."""
        _, seen, rollouts = self.build_until_compile(T19_T17_AS_WA, 8)
        self.assertEqual(seen['tune'], ('heuristic', 'burst', CUT, True))
        self.assertEqual(len(rollouts), 2)  # _tune_gemms, _tune_narrow
        for kwargs in rollouts:
            self.assertTrue(kwargs['window_ahead'])
            self.assertTrue(kwargs['d2_three_part'])
            self.assertEqual(kwargs['wide_chunk_roots'], 4)
            self.assertEqual(kwargs['wide_chunk_min_depth'], 3)
            self.assertFalse(kwargs['slot_share_window'])
        sites, kwargs, setting = seen['narrow']
        self.assertEqual(kwargs['baseline'], 'skl')
        self.assertEqual(kwargs['max_rows'], 192)
        self.assertEqual(setting, ('heuristic', 'burst', CUT, True))
        options = dict(rollout_options(T19_T17_AS_WA), wide_chunk_roots=4)
        z = torch.zeros(8, 1, 192)
        actions = torch.zeros(8, 300, 5, 10)
        with NG.recording() as chunked:
            FR.rollout_fast(self.model, z, actions, 'late', **options)
        with NG.recording() as unchunked:
            FR.rollout_fast(self.model, z, actions, 'late', **dict(options, wide_chunk_roots=0))
        self.assertEqual(list(sites), list(chunked))
        self.assertNotEqual(list(sites), list(unchunked))

    def test_compiled_round_gets_window_ahead_and_chunking(self):
        cem_round, _, _ = self.build_until_compile(T19_T17_AS_WA, 8)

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
        self.assertTrue(kwargs['window_ahead'])
        self.assertTrue(kwargs['merged_stream'])
        self.assertEqual(kwargs['wide_chunk_roots'], 4)
        self.assertFalse(kwargs['slot_share_window'])
        self.assertIsNone(kwargs['chunk_slot_maps'])
        self.assertEqual(len(kwargs['chunk_flat_gathers']), 2)
        self.assertNotIn('narrow_async', kwargs)  # a build-time mode, not a rollout option


# --------------------------------------------------------------------------------------------------
# Chunked rollouts with I38 (CPU)
# --------------------------------------------------------------------------------------------------

class ChunkedT19Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def test_chunked_equals_unchunked(self):
        """Every T19 config's rollout options, chunked (g = 2 / 1, every min depth) vs unchunked: within 1e-5 (only
        the GEMM M changes: the same FP32 products, maybe summed in another order on CPU)."""
        z, actions = tree_inputs(R, 1901)
        for name in EXPECTED_T19:
            options = rollout_options(name)
            ref = FR.rollout_fast(self.model, z, actions, 'late', **options)
            for roots, min_depth in ((G, 3), (G, 0), (G, 1), (G, 2), (G, 4), (1, 3)):
                with self.subTest(name=name, roots=roots, min_depth=min_depth):
                    out = FR.rollout_fast(self.model, z, actions, 'late', wide_chunk_roots=roots,
                                          wide_chunk_min_depth=min_depth, **options)
                    self.assertEqual(tuple(out.shape), (R, 300, 192))
                    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    @torch.inference_mode()
    def test_chunked_i38_equals_t17_without_slot_sharing(self):
        """The chunked I38 rollout equals the chunked T17 rollout without slot sharing (and without I38) within 1e-5,
        and the T17 rollout with slot sharing too (I10 and I38 are both exact)."""
        z, actions = tree_inputs(R, 1902)
        options = rollout_options(T19_T17_AS_WA)
        out = FR.rollout_fast(self.model, z, actions, 'late', wide_chunk_roots=G, **options)
        plain = FR.rollout_fast(self.model, z, actions, 'late', wide_chunk_roots=G,
                                **dict(options, window_ahead=False))
        slot = FR.rollout_fast(self.model, z, actions, 'late', wide_chunk_roots=G, **rollout_options(T17_BEST))
        torch.testing.assert_close(out, plain, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(out, slot, rtol=1e-5, atol=1e-5)

    @torch.inference_mode()
    def test_group_steps_get_window_ahead(self):
        """Spies (min depth 0 and 3): every group step gets window_ahead; the I38 steps run once per group on the
        group's rows; depth 3's slot0_rows is the g-root plan's parents[2] (group-local)."""
        z = torch.zeros(R, 1, 192)
        actions = torch.zeros(R, 300, 5, 10)
        options = rollout_options(T19_T17_AS_WA)
        group_plan = O.tree_plan('late', 'cpu', batch_size=G)
        full_plan = O.tree_plan('late', 'cpu', batch_size=R)
        for min_depth in (0, 3):
            calls = []
            prefix_calls = []
            slot2_calls = []
            real_depth = FR.rollout_fast_depth
            real_prefix = FR.window_ahead_prefix_step
            real_slot2 = FR.window_ahead_slot2_step

            def depth_spy(*args, **kwargs):
                calls.append(kwargs)
                return real_depth(*args, **kwargs)

            def prefix_spy(model, x, layer_mods, position, cache, gemm_impl, **kwargs):
                prefix_calls.append((position, x.shape[0]))
                return real_prefix(model, x, layer_mods, position, cache, gemm_impl, **kwargs)

            def slot2_spy(model, x, layer_mods, cache, gemm_impl, **kwargs):
                slot2_calls.append((x.shape[0], cache['slot0'][0].shape[0], cache['slot1'][0].shape[0],
                                    kwargs['slot0_rows']))
                return real_slot2(model, x, layer_mods, cache, gemm_impl, **kwargs)

            with (mock.patch.object(FR, 'rollout_fast_depth', side_effect=depth_spy),
                  mock.patch.object(FR, 'window_ahead_prefix_step', side_effect=prefix_spy),
                  mock.patch.object(FR, 'window_ahead_slot2_step', side_effect=slot2_spy)):
                FR.rollout_fast(self.model, z, actions, 'late', wide_chunk_roots=G, wide_chunk_min_depth=min_depth,
                                **options)
            with self.subTest(min_depth=min_depth):
                outer = []
                groups = []
                for kwargs in calls:
                    if 'wide_chunk_roots' in kwargs:
                        outer.append(kwargs)
                    else:
                        groups.append(kwargs)
                self.assertEqual(len(outer), 5)
                self.assertEqual(len(groups), (5 - min_depth) * GROUPS)
                for kwargs in outer + groups:
                    self.assertTrue(kwargs['window_ahead'])
                    self.assertFalse(kwargs['slot_share_window'])
                    self.assertTrue(kwargs['merged_stream'])
                # depth 3: one slot-2 step per group, on the group's rows (counts of the g-root plan).
                self.assertEqual(len(slot2_calls), GROUPS)
                for rows, slot0, slot1, slot0_rows in slot2_calls:
                    self.assertEqual(rows, int(group_plan.counts[3]))
                    self.assertEqual(slot0, int(group_plan.counts[1]))
                    self.assertEqual(slot1, int(group_plan.counts[2]))
                    self.assertTrue(torch.equal(slot0_rows, group_plan.parents[2]))
                    self.assertLess(int(slot0_rows.max()), slot0)
                # depths 1-2: per group when chunked from depth 0, else once on all R roots.
                if min_depth == 0:
                    expected = [(1, int(group_plan.counts[1]))] * GROUPS + [(2, int(group_plan.counts[2]))] * GROUPS
                else:
                    expected = [(1, int(full_plan.counts[1])), (2, int(full_plan.counts[2]))]
                self.assertEqual(prefix_calls, expected)

    def test_group_cache_slices_the_i38_dict(self):
        """group_cache / concat_caches: an I38 dict (None, a list of K|V rows, a list of (first, second) pairs) is sliced
        value by value (each group's own root-major rows) and concatenated back exactly."""
        torch.manual_seed(0)
        kv0 = [torch.randn(8, 1, 6), torch.randn(8, 1, 6)]
        kv1 = [torch.randn(16, 1, 6), torch.randn(16, 1, 6)]
        pairs = [(torch.randn(4, 1, 6), torch.randn(8, 1, 6)), (torch.randn(4, 1, 6), torch.randn(8, 1, 6))]
        cache = {'prefix': pairs, 'slot0': kv0, 'slot1': kv1, 'none': None}
        parts = []
        for group in range(2):
            part = FR.group_cache(cache, group, 2)
            self.assertEqual(sorted(part), sorted(cache))
            self.assertIsNone(part['none'])
            self.assertTrue(torch.equal(part['slot0'][1], kv0[1][group * 4:(group + 1) * 4]))
            self.assertTrue(torch.equal(part['slot1'][0], kv1[0][group * 8:(group + 1) * 8]))
            self.assertTrue(torch.equal(part['prefix'][0][0], pairs[0][0][group * 2:(group + 1) * 2]))
            self.assertTrue(torch.equal(part['prefix'][1][1], pairs[1][1][group * 4:(group + 1) * 4]))
            parts.append(part)
        back = FR.concat_caches(parts)
        self.assertIsNone(back['none'])
        for layer in range(2):
            self.assertTrue(torch.equal(back['slot0'][layer], kv0[layer]))
            self.assertTrue(torch.equal(back['slot1'][layer], kv1[layer]))
            self.assertTrue(torch.equal(back['prefix'][layer][0], pairs[layer][0]))
            self.assertTrue(torch.equal(back['prefix'][layer][1], pairs[layer][1]))
        # The list caches are unchanged.
        self.assertIsNone(FR.group_cache(None, 0, 2))
        self.assertIsNone(FR.concat_caches([None, None]))
        listed = FR.group_cache(kv0, 1, 2)
        self.assertTrue(torch.equal(listed[0], kv0[0][4:]))

    @torch.inference_mode()
    def test_stage_fns_with_i38_and_chunking(self):
        """profile_request's stage functions with the '_as_wa' options + chunking give the unchunked prediction."""
        z, actions = tree_inputs(R, 1903)
        options = rollout_options(T19_T17_AS_WA)
        ref = FR.rollout_fast(self.model, z, actions, 'late', **options)
        stage_options = dict(options)
        del stage_options['hoist_conditioning']
        for min_depth in (3, 0):
            with self.subTest(min_depth=min_depth):
                fns, plan = P.make_stage_fns(self.model, 'late', False, True, 'cpu', hoist_conditioning=True,
                                             batch_size=R, wide_chunk_roots=G, wide_chunk_min_depth=min_depth,
                                             **stage_options)
                mods = fns['conditioning'](actions)
                x, cache, pred = fns['depth0'](z, actions, mods)
                for depth in range(1, len(plan.counts)):
                    x, cache, pred = fns[f'depth{depth}'](x, cache, actions, mods)
                torch.testing.assert_close(pred.reshape(R, 300, 192), ref, rtol=1e-5, atol=1e-5)

    def test_check_chunk_options_accepts_i38(self):
        FR.check_chunk_options(4, 3, True, 'native', 'native', False, False)


# --------------------------------------------------------------------------------------------------
# Keys of the new choice kinds (I35-I37)
# --------------------------------------------------------------------------------------------------

class T19KeyTest(unittest.TestCase):
    def setUp(self):
        isolate_choice_table(self)
        LT.clear_choices()
        NG.clear_choices()
        self.addCleanup(LT.clear_choices)
        self.addCleanup(NG.clear_choices)

    def settings(self):
        """Every (search, tune mode, backend set) combination a runner can have (exhaustive needs burst + default)."""
        return [('heuristic', 'burst', LT.DEFAULT_GEMM_BACKENDS), ('heuristic', 'sustained', LT.DEFAULT_GEMM_BACKENDS),
                ('heuristic', 'burst', CUT), ('heuristic', 'sustained', CUT),
                ('exhaustive', 'burst', LT.DEFAULT_GEMM_BACKENDS)]

    @contextlib.contextmanager
    def setting(self, setting, use_async):
        search, mode, backends = setting
        with LT.search_mode(search), LT.using_tune_mode(mode), LT.using_gemm_backends(backends):
            with NG.async_mode(use_async):
                yield

    def small_shape(self):
        return LT.GemmShape(60, 192, 1024, True, False)

    def attn_site(self):
        return NG.AttnSite(60, 192, 2, 0, 1, 30, True, True)

    def test_sync_key_is_the_t17_key(self):
        """Outside async_mode (every config without narrow_async) the key is the T16 / T17 key: 10 elements."""
        shape = self.small_shape()
        key = NG.choice_key(DEV, shape, 'skl')
        self.assertEqual(len(key), 10)
        self.assertEqual(key[-2:], ('burst', LT.gemm_backends_tag(LT.DEFAULT_GEMM_BACKENDS)))
        self.assertEqual(NG.choice_key(DEV, shape, 'skl', use_async=False), key)
        with NG.async_mode(True):
            self.assertEqual(NG.choice_key(DEV, shape, 'skl', use_async=False), key)

    def test_async_elements_come_after_the_setting(self):
        """'as' (and 's6' / ('asf', tolerance) / 'c0') follow the tune mode + backend tag, and 'nr4' / 'p4'."""
        shape = self.small_shape()
        wide = LT.GemmShape(420, 192, 2048, True, False)
        for setting in self.settings():
            search, mode, backends = setting
            plain = NG.choice_key(DEV, shape, 'skl', search=search, mode=mode, backends=backends)
            with self.subTest(setting=setting), self.setting(setting, True):
                self.assertEqual(NG.choice_key(DEV, shape, 'skl'), plain + (NG.ASYNC_KEY,))
                with NG.stages6_mode(True):
                    self.assertEqual(NG.choice_key(DEV, shape, 'skl'), plain + (NG.ASYNC_KEY, NG.STAGES6_KEY))
                with NG.prefer_mode(0.1):
                    self.assertEqual(NG.choice_key(DEV, shape, 'skl'), plain + (NG.ASYNC_KEY, NG.PREFER_KEY, 0.1))
                self.assertEqual(NG.choice_key(DEV, shape, 'skl', cold0_site=True),
                                 plain + (NG.ASYNC_KEY, NG.COLD0_KEY))
                nr4 = NG.choice_key(DEV, wide, 'skl', max_rows=NG.WIDER_MAX_ROWS)
                self.assertEqual(nr4[-2:], ('nr4', NG.ASYNC_KEY))
                self.assertEqual(nr4[8:10], (mode, LT.gemm_backends_tag(backends)))

    def test_async_decision_is_invisible_elsewhere(self):
        """A decision made under one (setting, async) pair is read only there."""
        shape = self.small_shape()
        name = NG.VARIANT_NAMES[1]
        pairs = []
        for setting in self.settings():
            for use_async in (False, True):
                pairs.append((setting, use_async))
        for chosen in pairs:
            NG.clear_choices()
            with self.setting(*chosen):
                NG.set_choice(DEV, shape, 'skl', name, splits=0)
                self.assertEqual(NG.choice_for(DEV, shape, 'skl'), NG.NarrowChoice(1, 0))
            for other in pairs:
                if other == chosen:
                    continue
                with self.subTest(chosen=chosen, other=other), self.setting(*other):
                    self.assertIsNone(NG.choice_for(DEV, shape, 'skl'))

    def test_attn_keys_hold_the_setting_and_async(self):
        site = self.attn_site()
        keys = set()
        for setting in self.settings():
            search, mode, backends = setting
            plain = NG.attn_choice_key(DEV, site, 'skl', search=search, mode=mode, backends=backends)
            self.assertEqual(plain[-2:], (mode, LT.gemm_backends_tag(backends)))
            for use_async in (False, True):
                with self.setting(setting, use_async):
                    key = NG.attn_choice_key(DEV, site, 'skl')
                if use_async:
                    self.assertEqual(key, plain + (NG.ASYNC_KEY,))
                else:
                    self.assertEqual(key, plain)
                keys.add(key)
        self.assertEqual(len(keys), 2 * len(self.settings()))

    def test_choice_table_untouched(self):
        """The T08 key format is unchanged, and the async decisions never enter the choice table."""
        shape = LT.GemmShape(30, 192, 1024, True)
        self.assertEqual(LT.choice_key(shape, 'burst'), 'burst|30x192x1024|bias=1|gelu=0')
        table = LT.active_choice_table()
        before = None
        if table is not None:
            before = dict(table['choices'])
        with self.setting(('heuristic', 'burst', CUT), True):
            NG.set_choice(DEV, self.small_shape(), 'skl', NG.VARIANT_NAMES[0], splits=0)
            NG.set_attn_choice(DEV, self.attn_site(), 'skl', NG.VARIANT_NAMES[0])
        table = LT.active_choice_table()
        if table is None:
            self.assertIsNone(before)
        else:
            self.assertEqual(table['choices'], before)
        self.assertNotIn(LT.shape_key(DEV, self.small_shape()), LT._CHOICES)  # no lt_gemm choice was made


if __name__ == '__main__':
    unittest.main()
