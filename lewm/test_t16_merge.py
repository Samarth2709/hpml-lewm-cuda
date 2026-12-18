"""T16 tests: the latency options I23-I28 combined with the batched configs (T16_CONFIGS). CPU only.

I26 (cuBLASLt K-slice partials, splitk_fuse='lt') and I27 (SIMT narrow GEMMs, narrow_gemm='simt') are checked with
T07 tune modes, the T08 choice table and T09 backend sets. They and I24 / I25 / I28 are checked with T02 chunking
and T11 slot sharing. The CUDA-only paths run their CPU fallbacks.
  - the T16 configs (T14 + the L18 '_skl', L19 '_skl_sn' and L20 '_fp' options), and all other configs unchanged;
  - the runner build tunes the partials and narrow GEMMs in the runner's mode, on the chunked GEMM shapes;
  - chunked rollouts with the new options equal the unchunked rollout within 1e-6 (1e-5 with the real SKF_SPLITS);
  - the I26 / I27 decision keys hold the search mode, tune mode and backend set, and stay out of the choice table.

Run: cd lewm && python -m unittest test_t16_merge -v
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
SKL = T14_BEST + '_skl'
SKL_SN = T14_BEST + '_skl_sn'
NOCUT_SKL_SN = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_slot_skl_sn'
SKL_SN_FP = T14_BEST + '_skl_sn_fp'
# the latency option values (the L18 / L19 / L20 suffix tables).
I26 = dict(splitk_fuse='lt')
I26_I27 = dict(splitk_fuse='lt', narrow_gemm='simt')
I28 = dict(fuse_partials=True)
# config name -> (base config, extra options, dropped options)
EXPECTED_T16 = {
    SKL: (T14_BEST, I26, ()),
    SKL_SN: (T14_BEST, I26_I27, ()),
    NOCUT_SKL_SN: (T14_BEST, I26_I27, ('gemm_backends',)),
    SKL_SN_FP: (T14_BEST, dict(I26_I27, **I28), ()),
}
NEW_OPTIONS = ('splitk_fuse', 'side_norm', 'd2_three_part', 'narrow_gemm', 'fuse_partials')
# The T05 rollout options (I16 + I17 on the merged tree rollout) and L14's '_all3' (I20-I22).
T05_OPTIONS = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True)
ALL3 = dict(d0_shortcut=True, flat_mod_gather=True, kv_slots=True)
CUT = ('cublaslt', 'cutlass')
R = 4
G = 2
GROUPS = R // G
CLOSE = dict(rtol=1e-6, atol=1e-6)
SHAPE = LT.GemmShape(30, 192, 1024, True)
DEV = 'cuda:0'  # a device string with an index: the keys need no CUDA


class Stop(Exception):
    pass


class EveryShapeListed(dict):
    """Stands in for fast_rollout.SKF_SPLITS: every (rows, K) with K = 1024 / 2048 is listed with `splits` K slices,
    so the chunked and the unchunked rollout both take the K-slice partials path (only the GEMM M differs)."""

    def __init__(self, splits):
        super().__init__()
        self.splits = splits

    def get(self, key, default=None):
        rows, width = key
        if width in (1024, 2048):
            return self.splits
        return default

    def __contains__(self, key):
        return self.get(key) is not None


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
    """(search mode, tune mode, backend set) active in lt_gemm now."""
    return LT.active_search(), LT.active_tune_mode(), LT.active_gemm_backends()


def rollout_options(options):
    """The rollout_fast keyword arguments of a config's runner options (runner-only options dropped)."""
    kept = dict(options)
    for name in ('graph_encoder', 'gemm_backends', 'lt_search', 'lt_tune_mode'):
        kept.pop(name, None)
    return kept


# --------------------------------------------------------------------------------------------------
# Registry and runner options
# --------------------------------------------------------------------------------------------------

class T16ConfigTest(unittest.TestCase):
    def test_t16_table(self):
        self.assertEqual(B.T16_BASE, T14_BEST)
        self.assertIn(T14_BEST, B.T14_CONFIGS)
        self.assertEqual(B.T16_CONFIGS, EXPECTED_T16)
        for name, (base, extra, dropped) in EXPECTED_T16.items():
            with self.subTest(name=name):
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                expected = dict(B.RUNNER_OPTIONS[base])
                for key in dropped:
                    del expected[key]
                expected.update(extra)
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)

    def test_options_are_opt_loops(self):
        """The extra values are the latency configs' own: '_skl' (L18), the L19 best '_skl_sn' and '_fp' (L20)."""
        self.assertEqual(B.L18_SUFFIX_OPTIONS['_skl'], I26)
        self.assertEqual(B.L19_SUFFIX_OPTIONS['_skl_sn'], I26_I27)
        self.assertEqual(B.L20_SUFFIX_OPTIONS['_fp'], I28)
        self.assertEqual(B.L20_BEST, B.L19_BEST + '_skl_sn')
        their_best = B.RUNNER_OPTIONS[B.L19_BEST + '_skl_sn']
        for option in I26_I27:
            self.assertEqual(B.RUNNER_OPTIONS[SKL_SN][option], their_best[option])

    def test_options_written_out(self):
        t14 = dict(T05_OPTIONS, wide_chunk_roots=4, wide_chunk_min_depth=3, gemm_backends=CUT, slot_share_window=True,
                   graph_encoder=True, **ALL3)
        self.assertEqual(B.RUNNER_OPTIONS[T14_BEST], t14)  # the base is unchanged
        self.assertEqual(B.RUNNER_OPTIONS[SKL], dict(t14, splitk_fuse='lt'))
        self.assertEqual(B.RUNNER_OPTIONS[SKL_SN], dict(t14, splitk_fuse='lt', narrow_gemm='simt'))
        no_cut = dict(t14, splitk_fuse='lt', narrow_gemm='simt')
        del no_cut['gemm_backends']
        self.assertEqual(B.RUNNER_OPTIONS[NOCUT_SKL_SN], no_cut)
        self.assertEqual(B.RUNNER_OPTIONS[SKL_SN_FP], dict(t14, splitk_fuse='lt', narrow_gemm='simt',
                                                           fuse_partials=True))

    def test_existing_configs_keep_their_defaults(self):
        """Only the latency tables (L15-L32) and T16 / T17 / T19 set the new options; every other config keeps the
        defaults. (L21-L32, T17 and T19 build on configs that already have them.)"""
        theirs = set()
        for best, table in ((B.L15_BEST, B.L15_SUFFIX_OPTIONS), (B.L16_BEST, B.L16_SUFFIX_OPTIONS),
                            (B.L18_BEST, B.L18_SUFFIX_OPTIONS), (B.L19_BEST, B.L19_SUFFIX_OPTIONS),
                            (B.L20_BEST, B.L20_SUFFIX_OPTIONS), (B.L21_BEST, B.L21_SUFFIX_OPTIONS),
                            (B.L21_NEW_BEST, B.L21_NEW_SUFFIX_OPTIONS), (B.L22_BEST, B.L22_SUFFIX_OPTIONS),
                            (B.L23_BEST, B.L23_SUFFIX_OPTIONS), (B.L24_BEST, B.L24_SUFFIX_OPTIONS),
                            (B.L25_BEST, B.L25_SUFFIX_OPTIONS), (B.L26_BEST, B.L26_SUFFIX_OPTIONS),
                            (B.L27_BEST, B.L27_SUFFIX_OPTIONS), (B.L28_BEST, B.L28_SUFFIX_OPTIONS),
                            (B.L29_BEST, B.L29_SUFFIX_OPTIONS), (B.L30_BEST, B.L30_SUFFIX_OPTIONS),
                            (B.L32_BEST, B.L32_SUFFIX_OPTIONS),
                            (B.L34_BEST, B.L34_SUFFIX_OPTIONS),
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
            if name in theirs or name in B.T16_CONFIGS or name in B.T17_CONFIGS:
                continue
            if name in B.T19_CONFIGS:
                continue  # T19: the T16 / T17 bests + I35 (/ I38), test_t19_merge.py
            if name in B.T20_CONFIGS or name in B.T21_CONFIGS:
                continue  # T20 / T21: T19 + chunk retune / chunk_conditioning, test_t20_t21.py
            if name in B.T23_CONFIGS:
                continue  # T23: T19 + I45 persisting-L2 budget, test_t23_merge.py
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
            if name == B.L20_BEST:
                continue  # the L19 latency best (_skl_sn), the L20 base
            for option in NEW_OPTIONS:
                self.assertNotIn(option, options, name)

    def test_names_are_accepted_everywhere(self):
        names = list(EXPECTED_T16)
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
        args = T.parse_args(['--output', 'out/tp.json', '--configs'] + names + ['--reference', T14_BEST])
        self.assertEqual(args.configs, names)
        args = P.build_parser().parse_args(['--output-dir', 'unused', '--configs'] + names)
        self.assertEqual(args.configs, names)


    def test_runner_constructor(self):
        for name in EXPECTED_T16:
            options = B.RUNNER_OPTIONS[name]
            for r in (1, 4, 8, 16):
                with self.subTest(name=name, r=r):
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
                    self.assertEqual(runner.rollout_impl, 'fast')
                    self.assertEqual(runner.splitk_fuse, 'lt')
                    self.assertEqual(runner.narrow_gemm, 'simt' if '_sn' in name else 'off')
                    self.assertEqual(runner.fuse_partials, name.endswith('_fp'))
                    self.assertEqual(runner.wide_chunk_roots, 4)
                    self.assertTrue(runner.slot_share_window)
                    self.assertEqual(runner.lt_search, 'heuristic')
                    self.assertEqual(runner.lt_tune_mode, 'burst')
                    if name == NOCUT_SKL_SN:
                        self.assertEqual(runner.gemm_backends, LT.DEFAULT_GEMM_BACKENDS)
                    else:
                        self.assertEqual(runner.gemm_backends, CUT)

    def test_get_runner_and_get_batch_runner(self):
        model = fake_cuda_model()
        for name in EXPECTED_T16:
            with self.subTest(name=name):
                with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
                    runner = B.get_runner(model, name)
                    batch = B.get_batch_runner(model, name, 8)
                self.assertEqual(runner.batch_size, 1)
                self.assertEqual(batch.batch_size, 8)
                self.assertEqual(batch.splitk_fuse, 'lt')

    def test_new_options_with_t07_and_chunking(self):
        """The new options are accepted with a 'sustained' tune mode (T07) and every chunk setting (T02)."""
        options = dict(B.RUNNER_OPTIONS[SKL_SN_FP], lt_tune_mode='sustained')
        WholeSearchCUDAGraph(None, layout='late', batch_size=8, **options)
        for roots, min_depth in ((2, 3), (8, 3), (4, 0), (0, 3)):
            chunked = dict(B.RUNNER_OPTIONS[SKL_SN_FP], wide_chunk_roots=roots, wide_chunk_min_depth=min_depth)
            WholeSearchCUDAGraph(None, layout='late', batch_size=8, **chunked)
        FR.check_chunk_options(4, 3, True, 'native', 'native', True, False)


class T16RunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def build_until_compile(self, name, r, backends):
        """_build with tune_shapes / tune_partials / tune_narrow and torch.compile mocked. Returns (the cem_round
        given to torch.compile, the tune_partials call, the setting it ran in, the tune_narrow call, its setting)."""
        runner = WholeSearchCUDAGraph(self.model, layout='late', batch_size=r, **B.RUNNER_OPTIONS[name])
        runner.effective_gemm_backends = backends  # no CUTLASS build on CPU
        seen = {}
        compiled = []

        def partials_spy(shapes, **kwargs):
            seen['partials'] = (list(shapes), kwargs, active_setting())
            return dict(fake_tune_report())

        def narrow_spy(sites, **kwargs):
            seen['narrow'] = (list(sites), kwargs, active_setting())
            return dict(fake_tune_report())

        def fake_compile(fn, **kwargs):
            compiled.append(fn)
            raise Stop()

        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', return_value=fake_tune_report()),
              mock.patch.object(LT, 'tune_partials', side_effect=partials_spy),
              mock.patch.object(LT, 'summarize_partials', return_value=fake_summary()),
              mock.patch.object(NG, 'tune_narrow', side_effect=narrow_spy),
              mock.patch.object(NG, 'summarize_narrow', return_value=fake_summary()),
              mock.patch.object(CP.torch, 'compile', side_effect=fake_compile),
              contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaises(Stop):
                runner._build(torch.device('cpu'))
        self.assertEqual(active_setting(), ('heuristic', 'burst', LT.DEFAULT_GEMM_BACKENDS))  # restored
        return runner, compiled[0], seen

    def test_tuners_run_in_the_runner_setting(self):
        for name, backends in ((SKL_SN, CUT), (NOCUT_SKL_SN, LT.DEFAULT_GEMM_BACKENDS)):
            with self.subTest(name=name):
                runner, _, seen = self.build_until_compile(name, 1, backends)
                shapes, kwargs, setting = seen['partials']
                self.assertEqual(kwargs['search'], 'heuristic')
                self.assertEqual(setting, ('heuristic', 'burst', backends))
                # R = 1: the N=192 GEMMs with K=1024/2048 of SKF_SPLITS are offered to the I26 tuner.
                self.assertGreater(len(shapes), 0)
                for shape in shapes:
                    self.assertEqual((shape.n, shape.has_bias, shape.gelu), (192, True, False))
                    self.assertIn((shape.m, shape.k), FR.SKF_SPLITS)
                _, kwargs, setting = seen['narrow']
                self.assertEqual(kwargs['baseline'], 'skl')
                self.assertEqual(setting, ('heuristic', 'burst', backends))
                self.assertIn('partials', runner.lt_report)
                self.assertIn('narrow', runner.lt_report)

    def test_skl_runner_skips_the_narrow_tuner(self):
        _, _, seen = self.build_until_compile(SKL, 1, CUT)
        self.assertIn('partials', seen)
        self.assertNotIn('narrow', seen)

    @torch.inference_mode()
    def test_narrow_sites_are_the_chunked_ones(self):
        """R = 8, g = 4: the I27 site recording runs the chunked rollout, so its sites are those of a chunked
        rollout (the depth >= 3 GEMMs have the 4-root row counts), not those of the unchunked one."""
        _, _, seen = self.build_until_compile(SKL_SN, 8, CUT)
        sites = seen['narrow'][0]
        options = rollout_options(B.RUNNER_OPTIONS[SKL_SN])
        z = torch.zeros(8, 1, 192)
        actions = torch.zeros(8, 300, 5, 10)
        with NG.recording() as chunked:
            FR.rollout_fast(self.model, z, actions, 'late', **options)
        unchunked_options = dict(options, wide_chunk_roots=0)
        with NG.recording() as unchunked:
            FR.rollout_fast(self.model, z, actions, 'late', **unchunked_options)
        self.assertEqual(sites, chunked)
        self.assertNotEqual(sites, unchunked)
        rows = set()
        for shape, _ in sites:
            rows.add(shape.m)
        unchunked_rows = set()
        for shape, _ in unchunked:
            unchunked_rows.add(shape.m)
        self.assertNotEqual(rows, unchunked_rows)

    def test_compiled_round_gets_every_option(self):
        _, cem_round, _ = self.build_until_compile(SKL_SN_FP, 8, CUT)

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
        self.assertEqual(kwargs['splitk_fuse'], 'lt')
        self.assertEqual(kwargs['narrow_gemm'], 'simt')
        self.assertTrue(kwargs['fuse_partials'])
        self.assertFalse(kwargs['side_norm'])
        self.assertFalse(kwargs['d2_three_part'])
        self.assertEqual(kwargs['wide_chunk_roots'], 4)
        self.assertTrue(kwargs['slot_share_window'])
        self.assertIsNotNone(kwargs['chunk_slot_maps'])
        self.assertIsNotNone(kwargs['chunk_flat_gathers'])


# --------------------------------------------------------------------------------------------------
# Chunked rollouts with I23-I28 (CPU)
# --------------------------------------------------------------------------------------------------

class ChunkedT16Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def cases(self):
        base = dict(T05_OPTIONS, **ALL3)
        return [
            dict(base, **I26),
            dict(base, **I26_I27),
            dict(base, slot_share_window=True, **I26_I27),
            dict(base, slot_share_window=True, **I26_I27, **I28),
            dict(base, slot_share_window=True, side_norm=True, d2_three_part=True, **I26_I27, **I28),
            dict(base, splitk_fuse='all', fuse_partials=True),
        ]

    @torch.inference_mode()
    def test_chunked_equals_unchunked_every_shape_listed(self):
        model = self.model
        z, actions = tree_inputs(R, 1601)
        with mock.patch.object(FR, 'SKF_SPLITS', EveryShapeListed(4)):
            for options in self.cases():
                with mock.patch.object(FR, 'partial_products', wraps=FR.partial_products) as plain_spy:
                    ref = FR.rollout_fast(model, z, actions, 'late', **options)
                self.assertGreater(plain_spy.call_count, 0)  # the unchunked rollout runs the partials too
                for roots, min_depth in ((G, 3), (G, 0), (1, 3)):
                    with self.subTest(roots=roots, min_depth=min_depth, **options):
                        with mock.patch.object(FR, 'partial_products', wraps=FR.partial_products) as spy:
                            out = FR.rollout_fast(model, z, actions, 'late', wide_chunk_roots=roots,
                                                  wide_chunk_min_depth=min_depth, **options)
                        self.assertGreater(spy.call_count, 0)
                        self.assertEqual(tuple(out.shape), (R, 300, 192))
                        torch.testing.assert_close(out, ref, **CLOSE)

    @torch.inference_mode()
    def test_chunked_equals_unchunked_real_table(self):
        """The real SKF_SPLITS lists R = 1 row counts only, so a group's shape can be listed while the R-root shape
        is not (g = 1: every group shape; g = 2: the slot step's merged 2 * 150 = 300 rows, while the 4-root step has
        600). Such a GEMM is a K-slice partials sum in the group and F.linear in the R-root rollout: the same FP32
        products in another order (1e-5)."""
        model = self.model
        z, actions = tree_inputs(R, 1602)
        for options in self.cases():
            ref = FR.rollout_fast(model, z, actions, 'late', **options)
            for roots in (G, 1):
                with self.subTest(roots=roots, **options):
                    out = FR.rollout_fast(model, z, actions, 'late', wide_chunk_roots=roots, **options)
                    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    @torch.inference_mode()
    def test_i28_is_bitwise_inside_the_groups(self):
        """I28 only moves the partial sums into each side's consumer: bitwise the same chunked result."""
        model = self.model
        z, actions = tree_inputs(R, 1603)
        options = dict(T05_OPTIONS, slot_share_window=True, **ALL3, **I26_I27)
        with mock.patch.object(FR, 'SKF_SPLITS', EveryShapeListed(4)):
            plain = FR.rollout_fast(model, z, actions, 'late', wide_chunk_roots=G, **options)
            fused = FR.rollout_fast(model, z, actions, 'late', wide_chunk_roots=G, **options, **I28)
        self.assertTrue(torch.equal(plain, fused))

    @torch.inference_mode()
    def test_group_steps_get_the_options(self):
        """Spies (every depth chunked): each group step gets the new options; the narrow dispatch (SN mode), the K-slice
        partials (on the group's rows) and I28's per-side split run inside the groups."""
        model = self.model
        z = torch.zeros(R, 1, 192)
        actions = torch.zeros(R, 300, 5, 10)
        options = dict(T05_OPTIONS, slot_share_window=True, side_norm=True, d2_three_part=True, **ALL3, **I26_I27,
                       **I28)
        calls = []
        real_depth = FR.rollout_fast_depth

        def depth_spy(*args, **kwargs):
            calls.append(kwargs)
            return real_depth(*args, **kwargs)

        partial_rows = []
        real_partials = FR.partial_products

        def partials_spy(x2d, weight, splits):
            partial_rows.append(x2d.shape[0])
            return real_partials(x2d, weight, splits)

        with (mock.patch.object(FR, 'SKF_SPLITS', EveryShapeListed(4)),
              mock.patch.object(FR, 'rollout_fast_depth', side_effect=depth_spy),
              mock.patch.object(FR, 'partial_products', side_effect=partials_spy),
              mock.patch.object(FR, 'narrow_linear', wraps=FR.narrow_linear) as narrow_spy,
              mock.patch.object(FR, 'split_output_rows', wraps=FR.split_output_rows) as split_spy,
              mock.patch.object(FR, 'three_part_attention', wraps=FR.three_part_attention) as three_spy):
            FR.rollout_fast(model, z, actions, 'late', wide_chunk_roots=G, wide_chunk_min_depth=0, **options)

        outer = []
        groups = []
        for kwargs in calls:
            if 'wide_chunk_roots' in kwargs:
                outer.append(kwargs)
            else:
                groups.append(kwargs)
        self.assertEqual(len(outer), 5)
        self.assertEqual(len(groups), 5 * GROUPS)
        for kwargs in outer + groups:
            self.assertEqual(kwargs['splitk_fuse'], 'lt')
            self.assertEqual(kwargs['narrow_gemm'], 'simt')
            self.assertTrue(kwargs['fuse_partials'])
            self.assertTrue(kwargs['side_norm'])
            self.assertTrue(kwargs['d2_three_part'])
        for kwargs in groups:
            self.assertTrue(kwargs['slot_share_window'])
            self.assertIsNotNone(kwargs['slot_maps'])
        # The narrow dispatch runs in the SN gemm mode of I26 + I27 (it returns None on CPU).
        self.assertGreater(narrow_spy.call_count, 0)
        for call in narrow_spy.call_args_list:
            self.assertEqual(call.args[3], FR.LT_SKL_SN)
        # The partials only ever see a group's rows: at most the rows of the 2-root plan's widest GEMM.
        group_plan = O.tree_plan('late', 'cpu', batch_size=G)
        widest = 0
        for depth in range(len(group_plan.counts)):
            widest = max(widest, group_plan.counts[depth] * 3)
        self.assertGreater(len(partial_rows), 0)
        self.assertLessEqual(max(partial_rows), widest)
        # I28: depth 4 (the merged shared-window step) splits to_out and the MLP output per side, in every layer but
        # the last (that one runs the child rows only) of every group; I25: depth 2 reads the pair entries in every
        # layer of every group.
        layers = len(model.predictor.transformer.layers)
        self.assertEqual(split_spy.call_count, 2 * (layers - 1) * GROUPS)
        self.assertEqual(three_spy.call_count, layers * GROUPS)

    @torch.inference_mode()
    def test_stage_fns_with_the_new_options_and_chunking(self):
        """profile_request's stage functions with the new options + chunking give the unchunked rollout's prediction."""
        model = self.model
        z, actions = tree_inputs(R, 1604)
        options = dict(T05_OPTIONS, slot_share_window=True, **ALL3, **I26_I27, **I28)
        with mock.patch.object(FR, 'SKF_SPLITS', EveryShapeListed(4)):
            ref = FR.rollout_fast(model, z, actions, 'late', **options)
            stage_options = dict(options)
            del stage_options['hoist_conditioning']
            fns, plan = P.make_stage_fns(model, 'late', False, True, 'cpu', hoist_conditioning=True, batch_size=R,
                                         wide_chunk_roots=G, **stage_options)
            mods = fns['conditioning'](actions)
            x, cache, pred = fns['depth0'](z, actions, mods)
            for depth in range(1, len(plan.counts)):
                x, cache, pred = fns[f'depth{depth}'](x, cache, actions, mods)
        torch.testing.assert_close(pred.reshape(R, 300, 192), ref, **CLOSE)


# --------------------------------------------------------------------------------------------------
# Keys of the new choice kinds
# --------------------------------------------------------------------------------------------------

class T16KeyTest(unittest.TestCase):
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
                ('exhaustive', 'burst', LT.DEFAULT_GEMM_BACKENDS),
                ('exhaustive_wide', 'burst', LT.DEFAULT_GEMM_BACKENDS)]

    @contextlib.contextmanager
    def setting(self, setting):
        search, mode, backends = setting
        with LT.search_mode(search), LT.using_tune_mode(mode), LT.using_gemm_backends(backends):
            yield

    def test_partials_keys_are_separate(self):
        keys = set()
        for setting in self.settings():
            with self.setting(setting):
                key = LT.partials_key(DEV, 30, 192, 1024)
            search, mode, backends = setting
            self.assertEqual(key, LT.partials_key(DEV, 30, 192, 1024, search=search, mode=mode, backends=backends))
            self.assertEqual(key[0], 'partials')
            keys.add(key)
        self.assertEqual(len(keys), len(self.settings()))
        # Never a shape_key (those start with the device index) nor a T08 table key (a string).
        self.assertNotEqual(LT.shape_key(DEV, SHAPE)[0], 'partials')
        self.assertIsInstance(LT.choice_key(SHAPE, 'burst'), str)

    def test_partials_decision_is_invisible_elsewhere(self):
        for chosen in self.settings():
            LT.clear_choices()
            with self.setting(chosen):
                LT.set_partials_choice(DEV, 30, 192, 1024, 16, 3)
                self.assertEqual(LT.partials_choice(DEV, 30, 192, 1024), (16, 3))
            for other in self.settings():
                if other == chosen:
                    continue
                with self.subTest(chosen=chosen, other=other), self.setting(other):
                    self.assertIsNone(LT.partials_choice(DEV, 30, 192, 1024))
        LT.clear_choices()
        with self.setting(self.settings()[0]):
            self.assertIsNone(LT.partials_choice(DEV, 30, 192, 1024))

    def test_narrow_keys_are_separate(self):
        keys = set()
        for setting in self.settings():
            for baseline in NG.BASELINES:
                with self.setting(setting):
                    keys.add(NG.choice_key(DEV, SHAPE, baseline))
        self.assertEqual(len(keys), len(self.settings()) * len(NG.BASELINES))
        default = NG.choice_key(DEV, SHAPE, 'rows', search='heuristic', mode='burst',
                                backends=LT.DEFAULT_GEMM_BACKENDS)
        self.assertIn(default, keys)

    def test_narrow_decision_is_invisible_elsewhere(self):
        name = NG.VARIANT_NAMES[2]
        for chosen in self.settings():
            NG.clear_choices()
            with self.setting(chosen):
                NG.set_choice(DEV, SHAPE, 'skl', name, splits=16)
                self.assertEqual(NG.choice_for(DEV, SHAPE, 'skl'), NG.NarrowChoice(2, 16))
                self.assertIsNone(NG.choice_for(DEV, SHAPE, 'rows'))  # the other baseline
            for other in self.settings():
                if other == chosen:
                    continue
                with self.subTest(chosen=chosen, other=other), self.setting(other):
                    self.assertIsNone(NG.choice_for(DEV, SHAPE, 'skl'))

    def test_table_keys_unchanged_and_untouched(self):
        """The T08 key format is unchanged, and the partials / narrow decisions never enter the choice table."""
        self.assertEqual(LT.choice_key(SHAPE, 'burst'), 'burst|30x192x1024|bias=1|gelu=0')
        self.assertEqual(LT.choice_key(SHAPE, 'burst', CUT), 'burst|30x192x1024|bias=1|gelu=0|backends=cublaslt+cutlass')
        table = LT.active_choice_table()
        before = None
        if table is not None:
            before = dict(table['choices'])
        with self.setting(('heuristic', 'burst', CUT)):
            LT.set_partials_choice(DEV, 30, 192, 1024, 16, 3)
            NG.set_choice(DEV, SHAPE, 'skl', NG.VARIANT_NAMES[0])
        table = LT.active_choice_table()
        if table is None:
            self.assertIsNone(before)
        else:
            self.assertEqual(table['choices'], before)
        self.assertNotIn(LT.shape_key(DEV, SHAPE), LT._CHOICES)  # no lt_gemm choice was made

    def test_existing_path_of_a_cutlass_choice(self):
        index = LT.cutlass_choice_index(3)
        with mock.patch.object(LT, 'candidates', side_effect=AssertionError('no cuBLASLt list for CUTLASS')):
            self.assertIsNone(LT.existing_config(DEV, SHAPE, 'heuristic', index))
            self.assertIsNone(LT.existing_config(DEV, SHAPE, 'heuristic', LT.TORCH_DEFAULT))
        self.assertEqual(LT.existing_label(index, None), 'CUTLASS kernel 3')
        self.assertEqual(LT.existing_label(LT.TORCH_DEFAULT, None), 'F.linear')

    def test_existing_config_reads_the_runner_entry(self):
        """existing_config reads the entry of the active tune mode and backend set (shape_key), not another one's."""
        config = dict(algo_id=1, tile=2, stages=3, splitk=4, reduction=5, swizzle=0, custom=0)
        with self.setting(('heuristic', 'burst', CUT)):
            LT._ENTRIES[LT.shape_key(DEV, SHAPE)] = dict(chosen_config=config)
            self.assertEqual(LT.existing_config(DEV, SHAPE, 'heuristic', 5), config)
        other = dict(config, algo_id=9)
        LT._ENTRIES[LT.shape_key(DEV, SHAPE)] = dict(chosen_config=other)
        self.assertEqual(LT.existing_config(DEV, SHAPE, 'heuristic', 5), other)
        with self.setting(('heuristic', 'burst', CUT)):
            self.assertEqual(LT.existing_config(DEV, SHAPE, 'heuristic', 5), config)

    def test_clear_choices(self):
        LT.set_partials_choice(DEV, 30, 192, 1024, 16, 3)
        NG.set_choice(DEV, SHAPE, 'rows', NG.VARIANT_NAMES[0])
        LT.clear_choices()
        NG.clear_choices()
        self.assertIsNone(LT.partials_choice(DEV, 30, 192, 1024))
        self.assertIsNone(NG.choice_for(DEV, SHAPE, 'rows'))


if __name__ == '__main__':
    unittest.main()
