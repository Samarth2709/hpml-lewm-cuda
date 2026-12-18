"""T17 tests: the latency options I28-I33 combined with the batched configs (T17_CONFIGS). CPU only.

The best latency config (L25_BEST) adds six options to its _skl_sn: fuse_partials (I28), side_norm (I24),
d2_three_part (I25), narrow_rows=192 (I30a), encoder_fast (I30b) and merged_stream (I32). T17 adds them to the
T16 best. The CUDA-only paths run their CPU fallbacks.
  - the T17 configs and their '_nocut' / '_nowc' variants, and no other config sets the new options;
  - the runner build tunes the narrow GEMMs and encoder_fast in the runner's setting;
  - chunked rollouts with the T17 options equal the unchunked rollout within 1e-6 (1e-5 with the real SKF_SPLITS);
  - the narrow and fused-attention decision keys hold the search mode, tune mode and backend set.

Run: cd lewm && python -m unittest test_t17_merge -v
"""
import contextlib
import io
import types
import unittest
from unittest import mock

import torch

import benchmark as B
import cuda_planner as CP
import encoder_fast as EF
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
T17_NOCUT = T17_BEST + '_nocut'
T17_NOWC = T17_BEST + '_nowc'
THEIR_BEST = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms'
# What the best latency config adds on top of _skl_sn (L20 '_fp_ln2_d2a', L22 '_nr_ef' and L24 '_ms').
EXTRA = dict(fuse_partials=True, side_norm=True, d2_three_part=True, narrow_rows=192, encoder_fast=True,
             merged_stream=True)
CHUNK_KEYS = ('wide_chunk_roots', 'wide_chunk_min_depth')
# config name -> (base config, extra options, dropped options)
EXPECTED_T17 = {
    T17_BEST: (T16_BEST, EXTRA, ()),
    T17_NOCUT: (T16_BEST, EXTRA, ('gemm_backends',)),
    T17_NOWC: (T16_BEST, EXTRA, CHUNK_KEYS),
}
# The new options of I29-I33.
NEW_OPTIONS = ('fuse_attn_out', 'narrow_rows', 'encoder_fast', 'merged_stream', 'cond_lt')
# The T05 rollout options (I16 + I17 on the merged tree rollout), L14's '_all3' (I20-I22) and I26 + I27.
T05_OPTIONS = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True)
ALL3 = dict(d0_shortcut=True, flat_mod_gather=True, kv_slots=True)
I26_I27 = dict(splitk_fuse='lt', narrow_gemm='simt')
# The rollout part of EXTRA (encoder_fast only changes the graphed encoder).
ROLLOUT_EXTRA = dict(EXTRA)
del ROLLOUT_EXTRA['encoder_fast']
CUT = ('cublaslt', 'cutlass')
R = 4
G = 2
GROUPS = R // G
CLOSE = dict(rtol=1e-6, atol=1e-6)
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
    for name in ('graph_encoder', 'gemm_backends', 'lt_search', 'lt_tune_mode', 'encoder_fast'):
        kept.pop(name, None)
    return kept


def t17_rollout_options():
    """The rollout options of T17_BEST without the chunk options (T05 + I20-I22 + slot sharing + I26 / I27 + EXTRA)."""
    options = rollout_options(B.RUNNER_OPTIONS[T17_BEST])
    for key in CHUNK_KEYS:
        del options[key]
    return options


# --------------------------------------------------------------------------------------------------
# Registry and runner options
# --------------------------------------------------------------------------------------------------

class T17ConfigTest(unittest.TestCase):
    def test_t17_table(self):
        self.assertEqual(B.T17_BASE, T16_BEST)
        self.assertEqual(B.T17_BEST, T17_BEST)
        self.assertIn(T16_BEST, B.T16_CONFIGS)
        self.assertEqual(B.T17_CONFIGS, EXPECTED_T17)
        for name, (base, extra, dropped) in EXPECTED_T17.items():
            with self.subTest(name=name):
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                expected = dict(B.RUNNER_OPTIONS[base])
                for key in dropped:
                    del expected[key]
                expected.update(extra)
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)

    def test_extra_options_are_exactly_what_their_best_adds(self):
        """T17_EXTRA_OPTIONS = every option of the best latency config that _skl_sn does not have."""
        self.assertEqual(B.T17_LATENCY_BEST, THEIR_BEST)
        self.assertEqual(B.L25_BEST, THEIR_BEST)
        self.assertEqual(B.T17_EXTRA_OPTIONS, EXTRA)
        theirs = B.RUNNER_OPTIONS[THEIR_BEST]
        their_skl_sn = B.RUNNER_OPTIONS[B.L19_BEST + '_skl_sn']
        added = {}
        for key, value in theirs.items():
            if their_skl_sn.get(key, None) != value:
                added[key] = value
        self.assertEqual(added, EXTRA)
        for key in their_skl_sn:
            self.assertIn(key, theirs)  # nothing was removed
        # The values come from the latency tables.
        self.assertEqual(B.L20_SUFFIX_OPTIONS['_fp_ln2_d2a'], dict(fuse_partials=True, side_norm=True,
                                                                  d2_three_part=True))
        self.assertEqual(B.L22_SUFFIX_OPTIONS['_nr_ef'], dict(narrow_rows=192, encoder_fast=True))
        self.assertEqual(B.L24_SUFFIX_OPTIONS['_ms'], dict(merged_stream=True))
        # The I33 bundle (under test in L25) is not part of T17.
        for suffix in B.L25_SUFFIX_OPTIONS:
            for key in B.L25_SUFFIX_OPTIONS[suffix]:
                if key != 'narrow_rows':
                    self.assertNotIn(key, B.RUNNER_OPTIONS[T17_BEST])
        self.assertEqual(B.RUNNER_OPTIONS[T17_BEST]['narrow_rows'], 192)

    def test_options_written_out(self):
        t16 = dict(T05_OPTIONS, wide_chunk_roots=4, wide_chunk_min_depth=3, gemm_backends=CUT, slot_share_window=True,
                   graph_encoder=True, **ALL3, **I26_I27)
        self.assertEqual(B.RUNNER_OPTIONS[T16_BEST], t16)  # the base is unchanged
        self.assertEqual(B.RUNNER_OPTIONS[T17_BEST], dict(t16, **EXTRA))
        no_cut = dict(t16, **EXTRA)
        del no_cut['gemm_backends']
        self.assertEqual(B.RUNNER_OPTIONS[T17_NOCUT], no_cut)
        no_wc = dict(t16, **EXTRA)
        for key in CHUNK_KEYS:
            del no_wc[key]
        self.assertEqual(B.RUNNER_OPTIONS[T17_NOWC], no_wc)

    def test_existing_configs_keep_their_defaults(self):
        """Only the latency tables (L21-L32 and their bests) and T17 / T19 set the I29-I33 options. (L26-L32 and T19
        build on configs that already have them.)"""
        theirs = set()
        for best, table in ((B.L21_BEST, B.L21_SUFFIX_OPTIONS), (B.L21_NEW_BEST, B.L21_NEW_SUFFIX_OPTIONS),
                            (B.L22_BEST, B.L22_SUFFIX_OPTIONS), (B.L23_BEST, B.L23_SUFFIX_OPTIONS),
                            (B.L24_BEST, B.L24_SUFFIX_OPTIONS), (B.L25_BEST, B.L25_SUFFIX_OPTIONS),
                            (B.L26_BEST, B.L26_SUFFIX_OPTIONS), (B.L27_BEST, B.L27_SUFFIX_OPTIONS),
                            (B.L28_BEST, B.L28_SUFFIX_OPTIONS), (B.L29_BEST, B.L29_SUFFIX_OPTIONS),
                            (B.L30_BEST, B.L30_SUFFIX_OPTIONS), (B.L32_BEST, B.L32_SUFFIX_OPTIONS),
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
            if name in theirs or name in B.T17_CONFIGS or name in B.T19_CONFIGS:
                continue
            if name in B.T20_CONFIGS or name in B.T21_CONFIGS:
                continue  # T20 / T21: T19 + chunk retune / chunk_conditioning (test_t20_t21.py)
            if name in B.T23_CONFIGS:
                continue  # T23: T19 + I45 persisting-L2 budget (test_t23_merge.py)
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
            for option in NEW_OPTIONS:
                self.assertNotIn(option, options, name)

    def test_names_are_accepted_everywhere(self):
        names = list(EXPECTED_T17)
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
        for name in EXPECTED_T17:
            options = B.RUNNER_OPTIONS[name]
            for r in (1, 4, 8, 16):
                with self.subTest(name=name, r=r):
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
                    self.assertEqual(runner.rollout_impl, 'fast')
                    self.assertTrue(runner.merged_stream)
                    self.assertTrue(runner.fuse_partials)
                    self.assertTrue(runner.encoder_fast)
                    self.assertEqual(runner.narrow_rows, 192)
                    self.assertFalse(runner.fuse_attn_out)
                    self.assertFalse(runner.cond_lt)
                    self.assertTrue(runner.slot_share_window)
                    self.assertEqual(runner.lt_search, 'heuristic')
                    self.assertEqual(runner.lt_tune_mode, 'burst')
                    if name == T17_NOWC:
                        self.assertEqual(runner.wide_chunk_roots, 0)
                    else:
                        self.assertEqual(runner.wide_chunk_roots, 4)
                    if name == T17_NOCUT:
                        self.assertEqual(runner.gemm_backends, LT.DEFAULT_GEMM_BACKENDS)
                    else:
                        self.assertEqual(runner.gemm_backends, CUT)

    def test_get_runner_and_get_batch_runner(self):
        model = fake_cuda_model()
        for name in EXPECTED_T17:
            with self.subTest(name=name):
                with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
                    runner = B.get_runner(model, name)
                    batch = B.get_batch_runner(model, name, 8)
                self.assertEqual(runner.batch_size, 1)
                self.assertEqual(batch.batch_size, 8)
                self.assertTrue(batch.merged_stream)

    def test_new_options_with_t07_and_chunking(self):
        """The T17 options are accepted with a 'sustained' tune mode (T07) and every chunk setting (T02)."""
        options = dict(B.RUNNER_OPTIONS[T17_BEST], lt_tune_mode='sustained')
        WholeSearchCUDAGraph(None, layout='late', batch_size=8, **options)
        for roots, min_depth in ((2, 3), (8, 3), (4, 0), (4, 4), (0, 3)):
            chunked = dict(B.RUNNER_OPTIONS[T17_BEST], wide_chunk_roots=roots, wide_chunk_min_depth=min_depth)
            WholeSearchCUDAGraph(None, layout='late', batch_size=8, **chunked)
        # merged_stream still needs its own prerequisites, chunked or not.
        bad = dict(B.RUNNER_OPTIONS[T17_BEST], flat_mod_gather=False)
        with self.assertRaises(ValueError):
            WholeSearchCUDAGraph(None, layout='late', batch_size=8, **bad)


class T17RunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def build_until_compile(self, name, r, backends):
        """_build with tune_shapes / tune_partials / tune_narrow and torch.compile mocked. Returns (the runner, the
        cem_round given to torch.compile, the spied tuner calls)."""
        runner = WholeSearchCUDAGraph(self.model, layout='late', batch_size=r, **B.RUNNER_OPTIONS[name])
        runner.effective_gemm_backends = backends  # no CUTLASS build on CPU
        seen = {}
        compiled = []

        def narrow_spy(sites, **kwargs):
            seen['narrow'] = (list(sites), kwargs, active_setting())
            return dict(fake_tune_report())

        def fake_compile(fn, **kwargs):
            compiled.append(fn)
            raise Stop()

        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', return_value=fake_tune_report()),
              mock.patch.object(LT, 'tune_partials', return_value=fake_tune_report()),
              mock.patch.object(LT, 'summarize_partials', return_value=fake_summary()),
              mock.patch.object(NG, 'tune_narrow', side_effect=narrow_spy),
              mock.patch.object(NG, 'summarize_narrow', return_value=fake_summary()),
              mock.patch.object(CP.torch, 'compile', side_effect=fake_compile),
              contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaises(Stop):
                runner._build(torch.device('cpu'))
        self.assertEqual(active_setting(), ('heuristic', 'burst', LT.DEFAULT_GEMM_BACKENDS))  # restored
        return runner, compiled[0], seen

    @torch.inference_mode()
    def test_narrow_tuner_gets_the_chunked_i32_sites(self):
        """R = 8, g = 4: the narrow tuner runs in the runner's setting with max_rows=192 (I30a), on the sites of the
        chunked rollout with I32 (merged_stream), not those of the unchunked one."""
        for name, backends in ((T17_BEST, CUT), (T17_NOCUT, LT.DEFAULT_GEMM_BACKENDS)):
            with self.subTest(name=name):
                _, _, seen = self.build_until_compile(name, 8, backends)
                sites, kwargs, setting = seen['narrow']
                self.assertEqual(kwargs['baseline'], 'skl')
                self.assertEqual(kwargs['max_rows'], 192)
                self.assertEqual(setting, ('heuristic', 'burst', backends))
                options = rollout_options(B.RUNNER_OPTIONS[name])
                z = torch.zeros(8, 1, 192)
                actions = torch.zeros(8, 300, 5, 10)
                with NG.recording() as chunked:
                    FR.rollout_fast(self.model, z, actions, 'late', **options)
                with NG.recording() as unchunked:
                    FR.rollout_fast(self.model, z, actions, 'late', **dict(options, wide_chunk_roots=0))
                self.assertEqual(sites, chunked)
                self.assertNotEqual(sites, unchunked)

    def test_compiled_round_gets_every_option(self):
        _, cem_round, _ = self.build_until_compile(T17_BEST, 8, CUT)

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
        for key, value in ROLLOUT_EXTRA.items():
            self.assertEqual(kwargs[key], value, key)
        self.assertFalse(kwargs['fuse_attn_out'])
        self.assertFalse(kwargs['cond_lt'])
        self.assertEqual(kwargs['splitk_fuse'], 'lt')
        self.assertEqual(kwargs['narrow_gemm'], 'simt')
        self.assertEqual(kwargs['wide_chunk_roots'], 4)
        self.assertTrue(kwargs['slot_share_window'])
        self.assertIsNotNone(kwargs['chunk_slot_maps'])
        gathers = kwargs['chunk_flat_gathers']
        self.assertEqual(len(gathers), 2)
        for gather in gathers:
            self.assertIn(4, gather.merged)  # I32's rows for the depth-4 merged step of each group

    def test_plan_encoder_gets_the_batch_size(self):
        """_plan_encoder passes the runner's batch size, search mode and lt_gemm switch to encoder_fast.choose_plan."""
        for r in (1, 8):
            runner = WholeSearchCUDAGraph(self.model, layout='late', batch_size=r, **B.RUNNER_OPTIONS[T17_BEST])
            runner.lt_report = dict(shapes=1)
            plan = EF.EncoderPlan('sdpa', True)
            report = dict(plan=plan._asdict())
            with mock.patch.object(EF, 'choose_plan', return_value=(plan, report)) as choose:
                self.assertEqual(runner._plan_encoder('cpu'), plan)
            kwargs = choose.call_args.kwargs
            self.assertEqual(kwargs['batch_size'], r)
            self.assertEqual(kwargs['search'], 'heuristic')
            self.assertTrue(kwargs['use_lt'])
            self.assertIs(runner.lt_report['encoder_fast'], report)

    def test_encoder_plan_runs_in_the_runner_setting(self):
        """The encoder GEMMs are recorded at 2R images and tuned inside _build's tune mode / backend set / search mode;
        the attention candidates are checked and timed at batch 2R; the plan's gate passes on CPU."""
        r = 2
        options = dict(B.RUNNER_OPTIONS[T17_BEST], lt_tune_mode='sustained')
        runner = WholeSearchCUDAGraph(self.model, layout='late', batch_size=r, **options)
        runner.effective_gemm_backends = CUT  # no CUTLASS build on CPU
        seen = {}

        def tune_spy(shapes, **kwargs):
            seen['tune'] = (list(shapes), kwargs, active_setting())
            return fake_tune_report()

        def errors_spy(device, **kwargs):
            seen['errors'] = kwargs
            return dict(sdpa=0.0, math=0.0, explicit=0.0), 1.0

        def timing_spy(device, **kwargs):
            seen['timing'] = kwargs
            return dict(sdpa=10.0, math=20.0, explicit=30.0)

        def build_runner(device):
            seen['plan'] = runner._plan_encoder(device)

        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', side_effect=tune_spy),
              mock.patch.object(EF, 'attention_errors', side_effect=errors_spy),
              mock.patch.object(EF, 'time_attention', side_effect=timing_spy),
              mock.patch.object(runner, '_build_runner', side_effect=build_runner),
              contextlib.redirect_stdout(io.StringIO())):
            runner._build('cpu')
        shapes, kwargs, setting = seen['tune']
        self.assertEqual(setting, ('heuristic', 'sustained', CUT))
        self.assertNotIn('tune_mode', kwargs)  # None: the active (runner's) mode
        self.assertEqual(seen['errors']['batch'], 2 * r)
        self.assertEqual(seen['timing']['batch'], 2 * r)
        # The projector's GEMMs have one row per image: 2R rows.
        rows = set()
        for shape in shapes:
            rows.add(shape.m)
        self.assertIn(2 * r, rows)
        self.assertNotIn(2, rows)
        self.assertEqual(seen['plan'], EF.EncoderPlan('sdpa', True))
        self.assertTrue(runner.encoder_report['gate']['passed'])
        self.assertEqual(runner.encoder_report['batch_size'], r)

    def test_gate_pixels_layout(self):
        """encoder_fast.gate_pixels at batch R: R observation copies, then R goal copies (the T03 encoder rows)."""
        one = EF.gate_pixels('cpu')
        self.assertEqual(tuple(one.shape), (2, 1, 3, 224, 224))
        many = EF.gate_pixels('cpu', batch_size=3)
        self.assertEqual(tuple(many.shape), (6, 1, 3, 224, 224))
        for i in range(3):
            self.assertTrue(torch.equal(many[i], one[0]))
            self.assertTrue(torch.equal(many[3 + i], one[1]))
        q, k, v = EF.attention_inputs('cpu', batch=6)
        self.assertEqual(tuple(q.shape), (6, EF.ATTN_HEADS, EF.ATTN_TOKENS, EF.ATTN_HEAD_SIZE))

    @torch.inference_mode()
    def test_encoder_fast_encode_at_batch_r(self):
        """encoder_fast.encode on 2R images equals model.encode (the T03 batched encoder input)."""
        pixels = EF.gate_pixels('cpu', batch_size=2)
        reference = self.model.encode({'pixels': pixels})['emb']
        for attention in ('sdpa', 'explicit'):
            out = EF.encode(self.model, pixels, EF.EncoderPlan(attention, True))
            torch.testing.assert_close(out, reference, rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------------------------------
# Chunked rollouts with I28-I32 (CPU)
# --------------------------------------------------------------------------------------------------

class ChunkedT17Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def cases(self):
        base = dict(T05_OPTIONS, **ALL3, **I26_I27)
        return [
            t17_rollout_options(),
            dict(base, **ROLLOUT_EXTRA),                        # without slot sharing
            dict(base, slot_share_window=True, fuse_partials=True, flat_mod_gather=True, merged_stream=True),
            dict(base, slot_share_window=True, fuse_partials=True, narrow_rows=192),
        ]

    def test_t17_rollout_options(self):
        expected = dict(T05_OPTIONS, slot_share_window=True, **ALL3, **I26_I27, **ROLLOUT_EXTRA)
        self.assertEqual(t17_rollout_options(), expected)

    @torch.inference_mode()
    def test_chunked_equals_unchunked_every_shape_listed(self):
        model = self.model
        z, actions = tree_inputs(R, 1701)
        with mock.patch.object(FR, 'SKF_SPLITS', EveryShapeListed(4)):
            for options in self.cases():
                ref = FR.rollout_fast(model, z, actions, 'late', **options)
                for roots, min_depth in ((G, 3), (G, 0), (G, 4), (1, 3)):
                    with self.subTest(roots=roots, min_depth=min_depth, **options):
                        out = FR.rollout_fast(model, z, actions, 'late', wide_chunk_roots=roots,
                                              wide_chunk_min_depth=min_depth, **options)
                        self.assertEqual(tuple(out.shape), (R, 300, 192))
                        torch.testing.assert_close(out, ref, **CLOSE)

    @torch.inference_mode()
    def test_chunked_equals_unchunked_real_table(self):
        """With the real SKF_SPLITS (R = 1 row counts) a group's shape can be listed while the R-root shape is not:
        the same FP32 products summed in another order (1e-5)."""
        model = self.model
        z, actions = tree_inputs(R, 1702)
        for options in self.cases():
            ref = FR.rollout_fast(model, z, actions, 'late', **options)
            for roots in (G, 1):
                with self.subTest(roots=roots, **options):
                    out = FR.rollout_fast(model, z, actions, 'late', wide_chunk_roots=roots, **options)
                    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    @torch.inference_mode()
    def test_i32_is_bitwise_inside_the_groups(self):
        """I32 keeps the same per-row math (LayerNorm per row, the same partials in the same order): bitwise the
        chunked result without it on CPU."""
        model = self.model
        z, actions = tree_inputs(R, 1703)
        options = t17_rollout_options()
        plain_options = dict(options, merged_stream=False)
        with mock.patch.object(FR, 'SKF_SPLITS', EveryShapeListed(4)):
            plain = FR.rollout_fast(model, z, actions, 'late', wide_chunk_roots=G, **plain_options)
            merged = FR.rollout_fast(model, z, actions, 'late', wide_chunk_roots=G, **options)
        self.assertTrue(torch.equal(plain, merged))

    def test_group_merged_rows_are_group_local(self):
        """GroupFlatGather.merged[d] gathers from the FULL table exactly the rows that the g-root plan's
        FlatGather.merged[d] gathers from the group's own table (each timestep's block of the group's rows)."""
        plan = O.tree_plan('late', 'cpu', batch_size=R)
        chunk_plan = FR.get_chunk_plan(plan, G)
        gather = FR.FlatGather(plan)
        chunk_gather = FR.FlatGather(chunk_plan)
        counts = [int(count) for count in plan.counts]
        total = sum(counts)
        table = torch.arange(total)
        blocks = list(torch.split(table, counts))
        groups = FR.get_group_flat_gathers(gather, GROUPS)
        self.assertEqual(len(groups), GROUPS)
        self.assertEqual(sorted(gather.merged), [3, 4])
        for group in range(GROUPS):
            own = []
            for block in blocks:
                own.append(FR.group_rows(block, group, GROUPS))
            group_table = torch.cat(own)
            for depth in gather.merged:
                with self.subTest(group=group, depth=depth):
                    got = table.index_select(0, groups[group].merged[depth])
                    want = group_table.index_select(0, chunk_gather.merged[depth])
                    self.assertTrue(torch.equal(got, want))
                    # The window / parents rows (T02 + I21) keep the same property.
                    got = table.index_select(0, groups[group].parents[depth])
                    want = group_table.index_select(0, chunk_gather.parents[depth])
                    self.assertTrue(torch.equal(got, want))
        # Cached on the FlatGather, like the other group gathers.
        self.assertIs(FR.get_group_flat_gathers(gather, GROUPS), groups)

    @torch.inference_mode()
    def test_group_steps_get_the_options(self):
        """Spies (every depth chunked): each group step gets the new options; I32's merged step runs once per group on
        the group's rows (the g-root plan's parent map); the narrow dispatch runs in the I30a gemm mode."""
        model = self.model
        z = torch.zeros(R, 1, 192)
        actions = torch.zeros(R, 300, 5, 10)
        options = t17_rollout_options()
        calls = []
        real_depth = FR.rollout_fast_depth

        def depth_spy(*args, **kwargs):
            calls.append(kwargs)
            return real_depth(*args, **kwargs)

        merged_calls = []
        real_merged = FR.fast_merged_stream_step

        def merged_spy(model_in, x, merged_mods, parent, gemm_impl, **kwargs):
            merged_calls.append((x.shape[0], merged_mods[0][0].shape[0], int(parent.max()), gemm_impl))
            return real_merged(model_in, x, merged_mods, parent, gemm_impl, **kwargs)

        with (mock.patch.object(FR, 'SKF_SPLITS', EveryShapeListed(4)),
              mock.patch.object(FR, 'rollout_fast_depth', side_effect=depth_spy),
              mock.patch.object(FR, 'fast_merged_stream_step', side_effect=merged_spy),
              mock.patch.object(FR, 'narrow_linear', wraps=FR.narrow_linear) as narrow_spy,
              mock.patch.object(FR, 'narrow_rows_output', wraps=FR.narrow_rows_output) as rows_spy):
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
            for key, value in ROLLOUT_EXTRA.items():
                self.assertEqual(kwargs[key], value, key)
            self.assertFalse(kwargs['fuse_attn_out'])
            self.assertEqual(kwargs['splitk_fuse'], 'lt')
            self.assertEqual(kwargs['narrow_gemm'], 'simt')
        for kwargs in groups:
            self.assertIsNotNone(kwargs['mod_table'])
            self.assertIsInstance(kwargs['flat_gather'], FR.GroupFlatGather)
        # I32: the depth-4 merged step runs once per group, on the 2-root plan's rows.
        group_plan = O.tree_plan('late', 'cpu', batch_size=G)
        parents = int(group_plan.counts[3])
        children = int(group_plan.counts[4])
        self.assertEqual(len(merged_calls), GROUPS)
        for rows, merged_rows, parent_max, gemm_impl in merged_calls:
            self.assertEqual(rows, parents)
            self.assertEqual(merged_rows, parents * 2 + children)
            self.assertLess(parent_max, parents)
            self.assertEqual(gemm_impl, FR.LT_SKL_SN_NR)
        # The narrow dispatch runs in the I26 + I27 + I30a gemm mode (it returns None on CPU).
        self.assertGreater(narrow_spy.call_count + rows_spy.call_count, 0)
        for call in narrow_spy.call_args_list + rows_spy.call_args_list:
            self.assertEqual(call.args[3], FR.LT_SKL_SN_NR)

    @torch.inference_mode()
    def test_stage_fns_with_the_new_options_and_chunking(self):
        """profile_request's stage functions with the T17 options + chunking give the unchunked rollout's prediction."""
        model = self.model
        z, actions = tree_inputs(R, 1704)
        options = t17_rollout_options()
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

    def test_check_chunk_options_accepts_t17(self):
        FR.check_chunk_options(4, 3, True, 'native', 'native', True, False)
        for roots, min_depth in ((2, 3), (4, 0), (4, 4)):
            WholeSearchCUDAGraph(None, layout='late', batch_size=8,
                                 **dict(B.RUNNER_OPTIONS[T17_BEST], wide_chunk_roots=roots,
                                        wide_chunk_min_depth=min_depth))


# --------------------------------------------------------------------------------------------------
# Keys of the new choice kinds
# --------------------------------------------------------------------------------------------------

class T17KeyTest(unittest.TestCase):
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

    def wide_shape(self):
        return LT.GemmShape(420, 192, 2048, True, False)

    def attn_site(self):
        return NG.AttnSite(60, 192, 2, 0, 1, 30, True, True)

    def test_narrow_key_of_existing_configs_is_the_t16_key(self):
        """M <= 64: the T16 key (10 elements) whatever max_rows; a 64 < M <= 192 shape: the T16 key for narrow_rows
        64 / 192 / 420 and an 'nr4' key only for 480; an M = 420 shape: the T16 key for 64 / 192."""
        small = LT.GemmShape(60, 192, 1024, True, False)
        key = NG.choice_key(DEV, small, 'skl')
        self.assertEqual(len(key), 10)
        self.assertEqual(key[-2:], ('burst', LT.gemm_backends_tag(LT.DEFAULT_GEMM_BACKENDS)))
        for rows in NG.ROLLOUT_ROWS_OPTIONS:
            self.assertEqual(NG.choice_key(DEV, small, 'skl', max_rows=rows), key)
        middle = LT.GemmShape(180, 192, 1024, True, False)
        key = NG.choice_key(DEV, middle, 'skl')
        self.assertEqual(len(key), 10)
        for rows in (NG.MAX_ROWS, NG.WIDE_MAX_ROWS, NG.P4_MAX_ROWS):
            self.assertEqual(NG.choice_key(DEV, middle, 'skl', max_rows=rows), key)
        self.assertEqual(NG.choice_key(DEV, middle, 'skl', max_rows=NG.WIDER_MAX_ROWS), key + ('nr4',))
        wide = self.wide_shape()
        self.assertEqual(len(NG.choice_key(DEV, wide, 'skl')), 10)
        self.assertEqual(NG.choice_key(DEV, wide, 'skl', max_rows=NG.WIDE_MAX_ROWS), NG.choice_key(DEV, wide, 'skl'))

    def test_wide_keys_hold_the_setting(self):
        """The 'nr4' / 'p4' keys come after the tune mode + backend tag: one key per setting and pool."""
        wide = self.wide_shape()
        keys = set()
        for setting in self.settings():
            with self.setting(setting):
                for rows in (NG.WIDE_MAX_ROWS, NG.WIDER_MAX_ROWS, NG.P4_MAX_ROWS):
                    keys.add(NG.choice_key(DEV, wide, 'skl', max_rows=rows))
                nr4 = NG.choice_key(DEV, wide, 'skl', max_rows=NG.WIDER_MAX_ROWS)
                p4 = NG.choice_key(DEV, wide, 'skl', max_rows=NG.P4_MAX_ROWS)
            search, mode, backends = setting
            self.assertEqual(nr4[-1], 'nr4')
            self.assertEqual(p4[-1], 'p4')
            self.assertEqual(nr4[:-1], NG.choice_key(DEV, wide, 'skl', search=search, mode=mode, backends=backends))
        self.assertEqual(len(keys), 3 * len(self.settings()))

    def test_wide_decision_is_invisible_elsewhere(self):
        wide = self.wide_shape()
        name = NG.VARIANT_NAMES[2]
        for rows in (NG.WIDER_MAX_ROWS, NG.P4_MAX_ROWS):
            for chosen in self.settings():
                NG.clear_choices()
                with self.setting(chosen):
                    NG.set_choice(DEV, wide, 'skl', name, splits=8, max_rows=rows)
                    self.assertEqual(NG.choice_for(DEV, wide, 'skl', rows), NG.NarrowChoice(2, 8))
                    self.assertIsNone(NG.choice_for(DEV, wide, 'skl', NG.WIDE_MAX_ROWS))  # the other pool
                for other in self.settings():
                    if other == chosen:
                        continue
                    with self.subTest(rows=rows, chosen=chosen, other=other), self.setting(other):
                        self.assertIsNone(NG.choice_for(DEV, wide, 'skl', rows))

    def test_attn_keys_hold_the_setting(self):
        site = self.attn_site()
        keys = set()
        for setting in self.settings():
            for baseline in NG.BASELINES:
                with self.setting(setting):
                    key = NG.attn_choice_key(DEV, site, baseline)
                search, mode, backends = setting
                self.assertEqual(key, NG.attn_choice_key(DEV, site, baseline, search=search, mode=mode,
                                                         backends=backends))
                self.assertEqual(key[-2:], (mode, LT.gemm_backends_tag(backends)))
                keys.add(key)
        self.assertEqual(len(keys), len(self.settings()) * len(NG.BASELINES))

    def test_attn_decision_is_invisible_elsewhere(self):
        site = self.attn_site()
        name = NG.VARIANT_NAMES[0]
        for chosen in self.settings():
            NG.clear_choices()
            with self.setting(chosen):
                NG.set_attn_choice(DEV, site, 'skl', name)
                self.assertEqual(NG.attn_choice_for(DEV, site, 'skl'), 0)
                self.assertIsNone(NG.attn_choice_for(DEV, site, 'rows'))  # the other baseline
            for other in self.settings():
                if other == chosen:
                    continue
                with self.subTest(chosen=chosen, other=other), self.setting(other):
                    self.assertIsNone(NG.attn_choice_for(DEV, site, 'skl'))

    def test_choice_table_untouched(self):
        """The T08 key format is unchanged, and the wide / fused-attention decisions never enter the choice table."""
        shape = LT.GemmShape(30, 192, 1024, True)
        self.assertEqual(LT.choice_key(shape, 'burst'), 'burst|30x192x1024|bias=1|gelu=0')
        table = LT.active_choice_table()
        before = None
        if table is not None:
            before = dict(table['choices'])
        with self.setting(('heuristic', 'burst', CUT)):
            NG.set_choice(DEV, self.wide_shape(), 'skl', NG.VARIANT_NAMES[0], splits=8, max_rows=NG.P4_MAX_ROWS)
            NG.set_attn_choice(DEV, self.attn_site(), 'skl', NG.VARIANT_NAMES[0])
        table = LT.active_choice_table()
        if table is None:
            self.assertIsNone(before)
        else:
            self.assertEqual(table['choices'], before)
        self.assertNotIn(LT.shape_key(DEV, self.wide_shape()), LT._CHOICES)  # no lt_gemm choice was made

    def test_clear_choices(self):
        NG.set_choice(DEV, self.wide_shape(), 'skl', NG.VARIANT_NAMES[0], splits=8, max_rows=NG.WIDER_MAX_ROWS)
        NG.set_attn_choice(DEV, self.attn_site(), 'skl', NG.VARIANT_NAMES[0])
        NG.clear_choices()
        self.assertIsNone(NG.choice_for(DEV, self.wide_shape(), 'skl', NG.WIDER_MAX_ROWS))
        self.assertIsNone(NG.attn_choice_for(DEV, self.attn_site(), 'skl'))


if __name__ == '__main__':
    unittest.main()
