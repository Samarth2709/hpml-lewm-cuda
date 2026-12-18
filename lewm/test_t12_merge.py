"""T12 tests: the latency options I18-I22 combined with the batched configs (T12_CONFIGS). CPU only.

I18 / I19 (exhaustive cuBLASLt search) are checked with T07 tune modes, the T08 choice table and T09 backend sets.
I20-I22 (d0_shortcut, flat_mod_gather, kv_slots) are checked with T02 chunking and T11 slot sharing.
  - the T12 configs, the runner at R = 1 / 4 / 8 / 16, and the exhaustive-search option checks;
  - chunked rollouts with the I20-I22 options equal the unchunked rollout within 1e-6, and every group step gets them;
  - exhaustive choices use their own keys, apart from 'burst' / 'sustained', in memory and in the choice table.

Run: cd lewm && python -m unittest test_t12_merge -v
"""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

import benchmark as B
import cuda_planner as CP
import fast_rollout as FR
import lt_gemm as LT
import model as M
import optimized as O
from cuda_planner import WholeSearchCUDAGraph
from test_t07_tune_mode import FakeGpu, isolate_choice_table
from test_t08_choice_table import fake_process

L14_BEST = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x'
L14_ALL3 = L14_BEST + '_all3'
X_WC4 = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_x_wc4'
X_ENC_WC4 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_wc4'
ALL3_WC4 = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_x_all3_wc4'
ALL3_ENC_WC4 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_wc4'
# config name -> (base config, keeps graph_encoder)
EXPECTED_T12 = {
    X_WC4: (L14_BEST, False),
    X_ENC_WC4: (L14_BEST, True),
    ALL3_WC4: (L14_ALL3, False),
    ALL3_ENC_WC4: (L14_ALL3, True),
}
# The T05 rollout options (I16 + I17 on the merged tree rollout).
T05_OPTIONS = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True)
ALL3 = dict(d0_shortcut=True, flat_mod_gather=True, kv_slots=True)
R = 8
G = 4
GROUPS = R // G
CLOSE = dict(rtol=1e-6, atol=1e-6)

SHAPE = LT.GemmShape(30, 192, 1024, True)
SHAPE2 = LT.GemmShape(32, 16, 64, False)
DEVICE_NAME = 'fake L4'
DRIVER = '550.54.15'
FAST_POSITION = 7   # FakeSearch: the fastest correct configuration (a hand-built one)
BAD_POSITION = 5    # FakeSearch: a configuration with a wrong result
REAL_RANDOM_PROBLEM = LT.random_problem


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


def cpu_random_problem(shape, device, seed):
    return REAL_RANDOM_PROBLEM(shape, torch.device('cpu'), seed)


# --------------------------------------------------------------------------------------------------
# Registry and runner
# --------------------------------------------------------------------------------------------------

class T12ConfigTest(unittest.TestCase):
    def test_t12_table_and_options(self):
        self.assertEqual(B.L14_BEST, L14_BEST)
        self.assertEqual(B.T12_CONFIGS, EXPECTED_T12)
        self.assertEqual((B.T12_CHUNK_ROOTS, B.T12_CHUNK_MIN_DEPTH), (4, 3))
        for name, (base, encoder) in EXPECTED_T12.items():
            with self.subTest(name=name):
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name][0], 'cuda_whole_graph')
                expected = dict(B.RUNNER_OPTIONS[base])
                if not encoder:
                    del expected['graph_encoder']
                expected['wide_chunk_roots'] = 4
                expected['wide_chunk_min_depth'] = 3
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)
                self.assertEqual(B.uses_graph_encoder(name), encoder)
                self.assertEqual('_enc_' in name, encoder)

    def test_options_written_out(self):
        best = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                    lt_nocopy=True, lt_search='exhaustive', wide_chunk_roots=4, wide_chunk_min_depth=3)
        self.assertEqual(B.RUNNER_OPTIONS[X_WC4], best)
        self.assertEqual(B.RUNNER_OPTIONS[X_ENC_WC4], dict(best, graph_encoder=True))
        self.assertEqual(B.RUNNER_OPTIONS[ALL3_WC4], dict(best, **ALL3))
        self.assertEqual(B.RUNNER_OPTIONS[ALL3_ENC_WC4], dict(best, graph_encoder=True, **ALL3))
        # the latency configs are unchanged.
        self.assertEqual(B.RUNNER_OPTIONS[L14_BEST], dict(hoist_conditioning=True, graph_encoder=True,
                                                          merge_shared_window=True, gemm_impl='cublaslt',
                                                          attn_impl='triton_split', lt_nocopy=True,
                                                          lt_search='exhaustive'))


    def test_runner_constructor(self):
        for name in EXPECTED_T12:
            options = B.RUNNER_OPTIONS[name]
            for r in (1, 4, 8, 16):
                with self.subTest(name=name, r=r):
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **options)
                    self.assertEqual(runner.lt_search, 'exhaustive')
                    self.assertEqual(runner.lt_tune_mode, 'burst')
                    self.assertEqual(runner.gemm_backends, LT.DEFAULT_GEMM_BACKENDS)
                    self.assertEqual(runner.wide_chunk_roots, 4)
                    self.assertEqual(runner.rollout_impl, 'fast')
                    self.assertEqual(runner.d0_shortcut, 'all3' in name)
                    self.assertEqual(runner.flat_mod_gather, 'all3' in name)
                    self.assertEqual(runner.kv_slots, 'all3' in name)
        with self.assertRaisesRegex(ValueError, 'wide_chunk_roots'):
            WholeSearchCUDAGraph(None, layout='late', batch_size=6, **B.RUNNER_OPTIONS[ALL3_WC4])

    def test_get_batch_runner(self):
        model = fake_cuda_model()
        for name in EXPECTED_T12:
            with self.subTest(name=name):
                with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
                    runner = B.get_batch_runner(model, name, R)
                self.assertIsInstance(runner, WholeSearchCUDAGraph)
                self.assertEqual(runner.batch_size, R)
                self.assertEqual(runner.lt_search, 'exhaustive')
                self.assertEqual(runner.graph_encoder, B.uses_graph_encoder(name))

    def test_exhaustive_search_needs_burst(self):
        options = B.RUNNER_OPTIONS[X_WC4]
        with self.assertRaisesRegex(ValueError, 'burst'):
            WholeSearchCUDAGraph(None, layout='late', batch_size=R, **dict(options, lt_tune_mode='sustained'))
        # I41 (L34) lifted the default-backend rule: the exhaustive search combines with the CUTLASS candidates.
        WholeSearchCUDAGraph(None, layout='late', batch_size=R, **dict(options, gemm_backends=('cublaslt', 'cutlass')))
        with self.assertRaisesRegex(ValueError, 'burst'):
            WholeSearchCUDAGraph(None, layout='late', batch_size=R,
                                 **dict(options, lt_search='exhaustive_wide', lt_tune_mode='sustained'))
        # The heuristic search combines with both (T07 / T09 unchanged).
        heuristic = dict(options)
        del heuristic['lt_search']
        WholeSearchCUDAGraph(None, layout='late', batch_size=R, **dict(heuristic, lt_tune_mode='sustained'))
        WholeSearchCUDAGraph(None, layout='late', batch_size=R,
                             **dict(heuristic, gemm_backends=('cublaslt', 'cutlass')))
        CP.check_search_tune_options('exhaustive', 'burst', ('cublaslt',))
        with self.assertRaises(ValueError):
            CP.check_search_tune_options('exhaustive', 'burst', ('cutlass',))  # no 'cublaslt': unknown set


class T12RunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def test_tuning_call(self):
        """_tune_gemms (tune_shapes mocked): the exhaustive search, 'burst', the default backends, and the eager
        recording rollout with the chunk options and I20-I22."""
        model = self.model
        plan = O.tree_plan('late', 'cpu', batch_size=R)
        tables = FR.get_conditioning_tables(model, plan)
        for name in (X_WC4, ALL3_WC4):
            runner = WholeSearchCUDAGraph(model, layout='late', batch_size=R, **B.RUNNER_OPTIONS[name])
            with (mock.patch.object(LT, 'check_strict_fp32'),
                  mock.patch.object(LT, 'tune_shapes', return_value=fake_tune_report()) as tune,
                  mock.patch.object(FR, 'rollout_fast', wraps=FR.rollout_fast) as rollout_spy,
                  contextlib.redirect_stdout(io.StringIO()) as printed):
                runner._tune_gemms(torch.device('cpu'), plan, tables)
            with self.subTest(name=name):
                kwargs = tune.call_args.kwargs
                self.assertEqual(kwargs['search'], 'exhaustive')
                self.assertEqual(kwargs['tune_mode'], 'burst')
                self.assertEqual(kwargs['gemm_backends'], LT.DEFAULT_GEMM_BACKENDS)
                rollout = rollout_spy.call_args.kwargs
                self.assertEqual(rollout['wide_chunk_roots'], G)
                self.assertEqual(rollout['wide_chunk_min_depth'], 3)
                for option in ALL3:
                    self.assertEqual(rollout[option], 'all3' in name)
                self.assertIn('(burst timing, exhaustive search)', printed.getvalue())

    def test_compiled_round_gets_the_group_gathers(self):
        """_build (torch.compile mocked): built in the exhaustive search mode; the round passes the R-root FlatGather
        and its group gathers (built eagerly), the chunk plan and the I20 / I22 options."""
        model = self.model
        plan = O.tree_plan('late', 'cpu', batch_size=R)
        chunk_plan = FR.get_chunk_plan(plan, G)
        flat_gather = FR.get_flat_gather(plan)
        group_gathers = FR.get_group_flat_gathers(flat_gather, GROUPS)
        compiled = []
        searches = []

        def fake_compile(fn, **kwargs):
            compiled.append(fn)
            searches.append(LT.active_search())
            raise Stop()

        runner = WholeSearchCUDAGraph(model, layout='late', batch_size=R, **B.RUNNER_OPTIONS[ALL3_WC4])
        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', return_value=fake_tune_report()),
              mock.patch.object(CP.torch, 'compile', side_effect=fake_compile),
              contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaises(Stop):
                runner._build(torch.device('cpu'))
        self.assertEqual(searches, ['exhaustive'])
        self.assertEqual(LT.active_search(), 'heuristic')  # restored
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
        self.assertIs(kwargs['flat_gather'], flat_gather)
        self.assertIs(kwargs['chunk_flat_gathers'], group_gathers)
        self.assertEqual(kwargs['chunk_plan'].batch_size, chunk_plan.batch_size)
        self.assertEqual(kwargs['wide_chunk_roots'], G)
        for option in ALL3:
            self.assertTrue(kwargs[option])


# --------------------------------------------------------------------------------------------------
# Chunked rollouts with I20-I22 (CPU)
# --------------------------------------------------------------------------------------------------

class ChunkedNewOptionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def test_chunked_equals_unchunked(self):
        model = self.model
        z, actions = tree_inputs(R, 1201)
        cases = [dict(d0_shortcut=True), dict(flat_mod_gather=True), dict(kv_slots=True), dict(ALL3)]
        for extra in cases:
            ref = FR.rollout_fast(model, z, actions, 'late', **T05_OPTIONS, **extra)
            for min_depth in (3, 0):
                with self.subTest(min_depth=min_depth, **extra):
                    out = FR.rollout_fast(model, z, actions, 'late', wide_chunk_roots=G,
                                          wide_chunk_min_depth=min_depth, **T05_OPTIONS, **extra)
                    self.assertEqual(tuple(out.shape), (R, 300, 192))
                    torch.testing.assert_close(out, ref, **CLOSE)

    @torch.inference_mode()
    def test_slot_sharing_with_all3(self):
        """T11 slot sharing + I20-I22 + chunking equals the unchunked slot rollout (and the plain all3 one)."""
        model = self.model
        z, actions = tree_inputs(R, 1202)
        plain = FR.rollout_fast(model, z, actions, 'late', **T05_OPTIONS, **ALL3)
        ref = FR.rollout_fast(model, z, actions, 'late', slot_share_window=True, **T05_OPTIONS, **ALL3)
        out = FR.rollout_fast(model, z, actions, 'late', slot_share_window=True, wide_chunk_roots=G,
                              **T05_OPTIONS, **ALL3)
        torch.testing.assert_close(out, ref, **CLOSE)
        torch.testing.assert_close(out, plain, **CLOSE)

    @torch.inference_mode()
    def test_group_steps_get_the_options(self):
        """Spies (prefix depths chunked too): each group step gets d0_shortcut, kv_slots, the full hoisted table and
        its own GroupFlatGather; only the flat gathers run; the I20 / I22 prefix paths run inside the groups."""
        model = self.model
        z = torch.zeros(R, 1, 192)
        actions = torch.zeros(R, 300, 5, 10)
        calls = []
        real_depth = FR.rollout_fast_depth

        def depth_spy(*args, **kwargs):
            calls.append(kwargs)
            return real_depth(*args, **kwargs)

        gathered_plans = []
        real_get = FR.get_flat_gather

        def get_spy(plan_in):
            gathered_plans.append(plan_in.batch_size)
            return real_get(plan_in)

        native = AssertionError('per-timestep modulation gather in a flat_mod_gather rollout')
        with (mock.patch.object(FR, 'rollout_fast_depth', side_effect=depth_spy),
              mock.patch.object(FR, 'get_flat_gather', side_effect=get_spy),
              mock.patch.object(FR, 'flat_window_modulations', wraps=FR.flat_window_modulations) as window_spy,
              mock.patch.object(FR, 'flat_shared_window_modulations',
                                wraps=FR.flat_shared_window_modulations) as shared_spy,
              mock.patch.object(FR, 'window_modulations', side_effect=native),
              mock.patch.object(FR, 'shared_window_modulations', side_effect=native),
              mock.patch.object(FR, 'depth0_shortcut_attention',
                                wraps=FR.depth0_shortcut_attention) as d0_spy,
              mock.patch.object(FR, 'slot_prefix_attention', wraps=FR.slot_prefix_attention) as slot_spy):
            FR.rollout_fast(model, z, actions, 'late', wide_chunk_roots=G, wide_chunk_min_depth=0, **T05_OPTIONS,
                            **ALL3)

        outer = []
        groups = []
        for kwargs in calls:
            if 'wide_chunk_roots' in kwargs:
                outer.append(kwargs)
            else:
                groups.append(kwargs)
        self.assertEqual(len(outer), 5)
        self.assertEqual(len(groups), 5 * GROUPS)  # every depth chunked (min depth 0)
        table = outer[0]['mod_table']
        full_gather = outer[0]['flat_gather']
        group_gathers = outer[0]['chunk_flat_gathers']
        self.assertIsInstance(full_gather, FR.FlatGather)
        self.assertEqual(len(group_gathers), GROUPS)
        for kwargs in outer:
            self.assertIs(kwargs['mod_table'], table)
            self.assertIs(kwargs['chunk_flat_gathers'], group_gathers)
        self.assertEqual(gathered_plans, [R])  # never a FlatGather of the g-root plan
        for position, kwargs in enumerate(groups):
            group = position % GROUPS
            self.assertTrue(kwargs['d0_shortcut'])
            self.assertTrue(kwargs['kv_slots'])
            self.assertIs(kwargs['mod_table'], table)
            self.assertIs(kwargs['flat_gather'], group_gathers[group])
            self.assertIsInstance(kwargs['flat_gather'], FR.GroupFlatGather)
            self.assertEqual(kwargs['attn_impl'], 'triton_split')
            self.assertTrue(kwargs['lt_nocopy'])
        # 'late': depth 3 is a plain window step, depth 4 a shared-window step; one call per group each.
        self.assertEqual(window_spy.call_count, GROUPS)
        self.assertEqual(shared_spy.call_count, GROUPS)
        for call in window_spy.call_args_list + shared_spy.call_args_list:
            self.assertIs(call.args[0], table)
        # Depth 0: the shortcut in every layer of every group; depths 1-2: the slot attention.
        layers = len(model.predictor.transformer.layers)
        self.assertEqual(d0_spy.call_count, layers * GROUPS)
        self.assertEqual(slot_spy.call_count, 2 * layers * GROUPS)

    @torch.inference_mode()
    def test_group_gather_selects_the_group_rows(self):
        """A group's slice of the R-root flat indices, applied to the full table, gives exactly the rows that the
        g-root plan's FlatGather gives on a table of the group's own rows."""
        model = self.model
        plan = O.tree_plan('late', 'cpu', batch_size=R)
        chunk_plan = FR.get_chunk_plan(plan, G)
        tables = FR.get_conditioning_tables(model, plan)
        _, actions = tree_inputs(R, 1203)
        acts = actions.reshape(R * 300, 5, 10)
        table = FR.hoisted_table(model, acts, plan, tables)
        mods = FR.split_table(table, tables)
        full = FR.get_flat_gather(plan)
        chunk = FR.get_flat_gather(chunk_plan)
        groups = FR.get_group_flat_gathers(full, GROUPS)
        self.assertIs(FR.get_group_flat_gathers(full, GROUPS), groups)  # cached on the FlatGather
        self.assertEqual(sorted(groups[0].window), sorted(chunk.window))
        for group in range(GROUPS):
            parts = []
            for rows in mods:
                parts.append(FR.group_rows(rows, group, GROUPS))
            group_table = torch.cat(parts, dim=0)
            for depth in chunk.window:
                want = group_table.index_select(0, chunk.window[depth])
                got = table.index_select(0, groups[group].window[depth])
                self.assertTrue(torch.equal(got, want), f'window depth {depth} group {group}')
                want = group_table.index_select(0, chunk.parents[depth])
                got = table.index_select(0, groups[group].parents[depth])
                self.assertTrue(torch.equal(got, want), f'parents depth {depth} group {group}')

    @torch.inference_mode()
    def test_stage_fns_with_all3_and_chunking_match_unchunked(self):
        """profile_request.make_stage_fns with I20-I22, I16 / I17 and g = 4 at R = 8: the same chain output as the
        unchunked stages; the chunked depth stages pass the group gathers (built eagerly)."""
        import profile_request as P
        model = self.model
        cpu = torch.device('cpu')
        gen = torch.Generator().manual_seed(1204)
        z = torch.randn(R, 1, 192, generator=gen)
        target = torch.randn(R, 192, generator=gen)
        mean = torch.zeros(R, 5, 10)
        std = torch.ones(R, 5, 10)
        eps = torch.randn(R, 300, 5, 10, generator=gen)
        options = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', batch_size=R,
                       attn_impl='triton_split', lt_nocopy=True, **ALL3)
        plain_fns, plan = P.make_stage_fns(model, 'late', False, True, cpu, **options)
        ref = P.run_stage_chain(plain_fns, z, target, mean, std, eps)
        chunked_fns, _ = P.make_stage_fns(model, 'late', False, True, cpu, wide_chunk_roots=G, **options)
        with mock.patch.object(FR, 'rollout_fast_depth', wraps=FR.rollout_fast_depth) as depth_spy:
            out = P.run_stage_chain(chunked_fns, z, target, mean, std, eps)
        for got, want in zip(out, ref):
            torch.testing.assert_close(got, want, **CLOSE)
        group_gathers = FR.get_group_flat_gathers(FR.get_flat_gather(plan), GROUPS)
        stage_calls = []
        for call in depth_spy.call_args_list:
            if 'wide_chunk_roots' in call.kwargs:
                stage_calls.append(call.kwargs)
        self.assertEqual(len(stage_calls), 5)
        for kwargs in stage_calls:
            self.assertIs(kwargs['chunk_flat_gathers'], group_gathers)
            self.assertTrue(kwargs['d0_shortcut'] and kwargs['kv_slots'])
            self.assertIsNotNone(kwargs['mod_table'])

    def test_cache_helpers_take_slot_buffers(self):
        """group_cache / concat_caches handle I22 K|V slot buffers (one tensor per layer) and (k, v) pairs."""
        buffers = [torch.arange(8 * 2 * 3, dtype=torch.float32).reshape(8, 2, 3), torch.ones(8, 2, 3)]
        pairs = [(torch.arange(8.0).reshape(8, 1), torch.arange(8.0, 16.0).reshape(8, 1))]
        for cache in (buffers, pairs):
            parts = []
            for group in range(2):
                parts.append(FR.group_cache(cache, group, 2))
            first = parts[1][0]
            if isinstance(first, tuple):
                first = first[0]
            self.assertEqual(first.shape[0], 4)
            joined = FR.concat_caches(parts)
            for got, want in zip(joined, cache):
                if isinstance(want, tuple):
                    self.assertTrue(torch.equal(got[0], want[0]))
                    self.assertTrue(torch.equal(got[1], want[1]))
                else:
                    self.assertTrue(torch.equal(got, want))
        self.assertIsNone(FR.group_cache(None, 0, 2))
        self.assertIsNone(FR.concat_caches([None, None]))
        with self.assertRaisesRegex(ValueError, 'group gathers'):
            FR.chunked_rollout_depth(None, torch.zeros(8, 1), None, torch.zeros(8, 1), 3, [], None, None, 2, {},
                                     group_gathers=[object()])


# --------------------------------------------------------------------------------------------------
# Exhaustive choices: keys, refusals, the choice table
# --------------------------------------------------------------------------------------------------

class FakeSearch:
    """The cuBLASLt extension and GPU of exhaustive_autotune on the CPU.

    The exhaustive list holds `count` configurations; position p has algo_id p % 3, tile 10 + p, split-K 1 + p % 4.
    The first heuristic_count are the heuristic's (table index = position); the others get table index position +
    shift, as when another process builds its lists in another order. BAD_POSITION computes a wrong result. Times:
    F.linear 10 us, FAST_POSITION 5 us, every other position 9 + p / 100 us. timed: what time_in_graph timed;
    runs: the positions lt_linear ran; lists: lt_candidates_exhaustive calls.
    """
    cublaslt_version = 120000
    compute_type = 'CUBLAS_COMPUTE_32F'

    def __init__(self, count=12, heuristic_count=3, shift=0, waves=1.0):
        self.count = count
        self.heuristic_count = heuristic_count
        self.shift = shift
        self.waves = waves
        self.timed = []
        self.runs = []
        self.lists = 0
        self.last = None

    def index_of(self, position):
        if position < self.heuristic_count:
            return position
        return position + self.shift

    def position_of(self, index):
        if index < self.heuristic_count:
            return index
        return index - self.shift

    def description(self, position):
        source = 'heuristic'
        if position >= self.heuristic_count:
            source = 'exhaustive'
        return dict(index=self.index_of(position), algo_id=position % 3, tile=10 + position, stages=0,
                    splitk=1 + position % 4, reduction=0, swizzle=0, custom=0, workspace_bytes=0, waves=self.waves,
                    source=source, impl_flags=1)

    def config(self, position):
        return LT.config_of(self.description(position))

    def lt_candidates_exhaustive(self, m, n, k, epilogue, max_candidates, max_checks, even, device):
        self.lists += 1
        candidates = []
        for position in range(self.count):
            candidates.append(self.description(position))
        stats = dict(algo_ids=[0, 1, 2], checked=100, added=self.count - self.heuristic_count)
        return dict(candidates=candidates, heuristic_count=self.heuristic_count, stats=stats)

    def aligned_copies(self):
        return 0

    def lt_linear(self, x, weight, bias, algo, epilogue=-1):
        self.last = self.position_of(algo)
        self.runs.append(self.last)
        out = F.linear(x, weight, bias)
        if self.last == BAD_POSITION:
            out = out + 1.0
        return out

    def time_in_graph(self, call, repeats, warmups, calls=LT.GRAPH_CALLS):
        self.last = 'F.linear'
        call()
        self.timed.append(self.last)
        if self.last == 'F.linear':
            return 10.0
        if self.last == FAST_POSITION:
            return 5.0
        return 9.0 + self.last / 100.0


@contextlib.contextmanager
def search_process(fake, report_dir):
    """The process side of exhaustive_autotune without CUDA (report_dir: $LEWM_LT_REPORT_DIR, the cache folder)."""
    patches = [mock.patch.dict(os.environ, {LT.REPORT_DIR_ENV: str(report_dir)}),
               mock.patch.object(LT, 'load_extension', return_value=fake),
               mock.patch.object(LT, 'ensure_workspace'),
               mock.patch.object(LT, 'random_problem', side_effect=cpu_random_problem),
               mock.patch.object(LT, 'lt_linear', side_effect=fake.lt_linear),
               mock.patch.object(LT, 'time_in_graph', side_effect=fake.time_in_graph),
               mock.patch.object(LT, 'driver_version', return_value=DRIVER),
               mock.patch.object(torch.cuda, 'get_device_name', return_value=DEVICE_NAME),
               mock.patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False),
               mock.patch.object(torch.cuda, 'synchronize'),
               mock.patch.object(torch.cuda, 'empty_cache'),
               contextlib.redirect_stdout(io.StringIO())]
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        yield


def heuristic_entry(index, source='committed.json'):
    return dict(index=index, candidate=dict(index=index, tile=f'tile{index}'), chosen_us=7.0, default_us=10.0,
                source=source)


class ExhaustiveKeyTest(unittest.TestCase):
    def setUp(self):
        LT.clear_choices()
        self.addCleanup(LT.clear_choices)

    def test_memory_keys(self):
        base = LT.shape_key('cuda:0', SHAPE)
        self.assertEqual(base, (0, 30, 192, 1024, True, False, 'burst'))  # heuristic keys are unchanged
        self.assertEqual(LT.shape_key('cuda:0', SHAPE, search='exhaustive'), base + ('exhaustive',))
        self.assertEqual(LT.shape_key('cuda:0', SHAPE, 'sustained', search='exhaustive_wide'),
                         (0, 30, 192, 1024, True, False, 'sustained', 'exhaustive_wide'))
        self.assertEqual(LT.shape_key('cuda:0', SHAPE, 'burst', ('cublaslt', 'cutlass'), 'exhaustive'),
                         base + ('cublaslt+cutlass', 'exhaustive'))
        with LT.search_mode('exhaustive'):
            self.assertEqual(LT.shape_key('cuda:0', SHAPE), base + ('exhaustive',))
            self.assertEqual(LT.shape_key('cuda:0', SHAPE, search='heuristic'), base)
        LT.set_choice('cuda:0', SHAPE, 1, 'burst', 'heuristic')
        LT.set_choice('cuda:0', SHAPE, 2, 'sustained', 'heuristic')
        LT.set_choice('cuda:0', SHAPE, 3, 'burst', 'exhaustive')
        LT.set_choice('cuda:0', SHAPE, 4, 'burst', 'exhaustive_wide')
        self.assertEqual(len(LT._CHOICES), 4)
        self.assertEqual(LT.choice_for('cuda:0', SHAPE), 1)
        with LT.using_tune_mode('sustained'):
            self.assertEqual(LT.choice_for('cuda:0', SHAPE), 2)
            with LT.search_mode('exhaustive'):
                self.assertIsNone(LT.choice_for('cuda:0', SHAPE))  # no sustained exhaustive choice
        with LT.search_mode('exhaustive'):
            self.assertEqual(LT.choice_for('cuda:0', SHAPE), 3)
        with LT.search_mode('exhaustive_wide'):
            self.assertEqual(LT.choice_for('cuda:0', SHAPE), 4)
        self.assertEqual(LT.active_search(), 'heuristic')
        with self.assertRaises(ValueError):
            LT.shape_key('cuda:0', SHAPE, search='random')

    def test_table_keys(self):
        self.assertEqual(LT.choice_key(SHAPE, 'burst'), 'burst|30x192x1024|bias=1|gelu=0')
        self.assertEqual(LT.choice_key(SHAPE, 'burst', search='exhaustive'),
                         'burst|30x192x1024|bias=1|gelu=0|search=exhaustive')
        self.assertEqual(LT.exhaustive_table_key(SHAPE, 'exhaustive_wide'),
                         'burst|30x192x1024|bias=1|gelu=0|search=exhaustive_wide')
        with LT.search_mode('exhaustive'):
            self.assertEqual(LT.choice_key(SHAPE, 'burst'), 'burst|30x192x1024|bias=1|gelu=0|search=exhaustive')
            self.assertEqual(LT.choice_key(SHAPE, 'sustained', search='heuristic'), 'sustained|30x192x1024|bias=1|gelu=0')
            # Under an active exhaustive search the heuristic table helpers still use heuristic keys.
            with mock.patch.object(LT, 'active_choice_table', return_value=LT.new_choice_table({})):
                table = LT.active_choice_table()
                LT.record_choice(SHAPE, 'cuda:0', 'burst', dict(chosen_index=LT.TORCH_DEFAULT, chosen_us=1.0,
                                                                default_us=1.0), [], 'test')
        self.assertEqual(list(table['choices']), ['burst|30x192x1024|bias=1|gelu=0'])

    def test_settings_are_checked(self):
        LT.check_search_setting('heuristic', 'sustained', ('cublaslt', 'cutlass'))
        LT.check_search_setting('exhaustive', 'burst', ('cublaslt',))
        with self.assertRaisesRegex(ValueError, 'burst'):
            LT.check_search_setting('exhaustive', 'sustained', ('cublaslt',))
        LT.check_search_setting('exhaustive_wide', 'burst', ('cublaslt', 'cutlass'))   # I41 (L34): accepted
        with mock.patch.object(LT, 'check_strict_fp32'):
            with self.assertRaisesRegex(ValueError, 'burst'):
                LT.tune_shapes([SHAPE], search='exhaustive', tune_mode='sustained')
            with self.assertRaisesRegex(ValueError, 'burst'):
                LT.tune_shapes([SHAPE], search='exhaustive', gemm_backends=('cublaslt', 'cutlass'),
                               tune_mode='sustained')
            with LT.using_tune_mode('sustained'):
                with self.assertRaisesRegex(ValueError, 'burst'):
                    LT.exhaustive_autotune(SHAPE)

    @torch.inference_mode()
    def test_heuristic_tuning_keeps_heuristic_keys(self):
        """lt_autotune under an active exhaustive search mode: the choice (cache and table) is a heuristic one."""
        isolate_choice_table(self)
        with tempfile.TemporaryDirectory() as directory:
            LT.use_choice_table(Path(directory) / 'table.json')
            gpu = FakeGpu()
            with fake_process(), gpu.active(), contextlib.redirect_stdout(io.StringIO()):
                with LT.search_mode('exhaustive'):
                    entry = LT.lt_autotune(SHAPE2, device='cuda:0')
                table = LT.active_choice_table()
        self.assertEqual(LT.choice_for('cuda:0', SHAPE2, 'burst', 'heuristic'), entry['chosen_index'])
        self.assertIsNone(LT.choice_for('cuda:0', SHAPE2, 'burst', 'exhaustive'))
        self.assertEqual(list(table['choices']), [LT.choice_key(SHAPE2, 'burst', search='heuristic')])


class ExhaustiveChoiceTableTest(unittest.TestCase):
    def setUp(self):
        isolate_choice_table(self)
        LT.clear_choices()
        self.addCleanup(LT.clear_choices)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.reports = 0
        self.key = LT.exhaustive_table_key(SHAPE, 'exhaustive')
        self.list_params = dict(max_candidates=LT.EXHAUSTIVE_MAX_CANDIDATES, max_checks=LT.EXHAUSTIVE_MAX_CHECKS,
                                even=False)

    def launch_dir(self, name):
        path = self.directory / name
        path.mkdir()
        return path

    def tune(self, fake, launch):
        """tune_shapes([SHAPE] x 2, search='exhaustive') in the fake process of one launch."""
        self.reports += 1
        report_path = self.directory / f'report_{self.reports}.json'
        with search_process(fake, launch):
            return LT.tune_shapes([SHAPE, SHAPE], device='cuda:0', search='exhaustive', report_path=report_path)

    def new_process(self, table_path):
        LT.clear_choices()
        LT.reset_choice_table()
        LT.use_choice_table(table_path)

    def first_launch(self):
        """A table with a heuristic 'burst' and a 'sustained' entry of SHAPE; the exhaustive search adds its own
        entry. Returns (report, fake, written table path)."""
        committed = self.directory / 'committed.json'
        versions = dict(cublaslt_version=FakeSearch.cublaslt_version, cuda_runtime=torch.version.cuda, driver=DRIVER,
                        device_name=DEVICE_NAME, torch=torch.__version__)
        table = LT.new_choice_table(versions)
        table['choices'][LT.choice_key(SHAPE, 'burst')] = heuristic_entry(1)
        table['choices'][LT.choice_key(SHAPE, 'sustained')] = heuristic_entry(2)
        LT.save_choice_table(table, committed)
        out_path = self.directory / 'out' / 'lt_choices_l4.json'
        LT.use_choice_table(committed)
        fake = FakeSearch()
        with mock.patch.dict(os.environ, {LT.CHOICES_OUT_ENV: str(out_path)}):
            report = self.tune(fake, self.launch_dir('launch1'))
        return report, fake, out_path

    def test_search_is_stored_by_configuration(self):
        report, fake, out_path = self.first_launch()
        self.assertIn('F.linear', fake.timed)  # searched
        row = report['shapes'][0]
        self.assertEqual(row['choice_source'], 'tuned')
        self.assertEqual(row['calls'], 2)
        self.assertEqual(row['chosen_index'], FAST_POSITION)
        self.assertEqual(row['chosen_config'], fake.config(FAST_POSITION))
        self.assertEqual((row['tune_mode'], row['backend']), ('burst', 'cublaslt'))
        self.assertEqual(report['search'], 'exhaustive')
        self.assertEqual(report['choice_table']['tuned'], 1)
        # The in-memory choice is an exhaustive one; the table's heuristic entry was not read into the cache.
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'burst', 'exhaustive'), FAST_POSITION)
        self.assertIsNone(LT.choice_for('cuda:0', SHAPE, 'burst', 'heuristic'))
        self.assertIsNone(LT.choice_for('cuda:0', SHAPE, 'sustained', 'heuristic'))
        written = LT.load_choice_table(out_path)
        stored = written['choices'][self.key]
        self.assertEqual(stored['index'], FAST_POSITION)
        self.assertEqual(stored['config'], fake.config(FAST_POSITION))
        self.assertEqual(stored['candidate'], fake.description(FAST_POSITION))
        self.assertEqual(stored['list'], self.list_params)
        self.assertEqual(stored['search'], 'exhaustive')
        self.assertEqual(stored['source'], report['path'])
        self.assertEqual((stored['chosen_us'], stored['default_us']), (5.0, 10.0))
        # The heuristic entries of the same shape are unchanged.
        self.assertEqual(written['choices'][LT.choice_key(SHAPE, 'burst')], heuristic_entry(1))
        self.assertEqual(written['choices'][LT.choice_key(SHAPE, 'sustained')], heuristic_entry(2))
        self.assertEqual(len(written['choices']), 3)
        summary = LT.summarize_report(report)
        self.assertEqual(summary['search'], 'exhaustive')
        self.assertEqual(summary['chosen']['M30_N192_K1024_bias']['source'], 'tuned')

    def test_new_process_reuses_the_configuration(self):
        report, _, out_path = self.first_launch()
        # Another process: the same configuration has another table index (shift 5) and the cache is empty.
        self.new_process(out_path)
        fake = FakeSearch(shift=5)
        again = self.tune(fake, self.launch_dir('launch2'))
        self.assertEqual(fake.timed, [])  # no timing at all
        self.assertEqual(fake.runs, [FAST_POSITION, FAST_POSITION])  # checked on both problems
        row = again['shapes'][0]
        self.assertEqual(row['choice_source'], 'table')
        self.assertEqual(row['chosen_index'], FAST_POSITION + 5)
        self.assertEqual(row['chosen_config'], fake.config(FAST_POSITION))
        self.assertEqual(row['table_source'], report['path'])
        self.assertEqual(row['candidate_count'], fake.count)
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'burst', 'exhaustive'), FAST_POSITION + 5)
        self.assertEqual(again['choice_table']['from_table'], 1)

    def test_changed_description_searches_again(self):
        _, _, out_path = self.first_launch()
        self.new_process(out_path)
        fake = FakeSearch(waves=2.0)  # the same configuration, described differently
        with mock.patch.dict(os.environ, {LT.CHOICES_OUT_ENV: str(out_path)}):
            again = self.tune(fake, self.launch_dir('launch2'))
        self.assertIn('F.linear', fake.timed)
        row = again['shapes'][0]
        self.assertEqual(row['choice_source'], 'tuned')
        self.assertIn('changed', row['table_mismatch'])
        self.assertEqual(again['choice_table']['retuned'], 1)
        replaced = LT.load_choice_table(out_path)['choices'][self.key]
        self.assertEqual(replaced['candidate']['waves'], 2.0)

    def test_changed_list_searches_again(self):
        _, _, out_path = self.first_launch()
        self.new_process(out_path)
        fake = FakeSearch()
        with mock.patch.object(LT, 'EXHAUSTIVE_MAX_CANDIDATES', 300):
            again = self.tune(fake, self.launch_dir('launch2'))
        row = again['shapes'][0]
        self.assertEqual(row['choice_source'], 'tuned')
        self.assertIn('list', row['table_mismatch'])
        self.assertIn('F.linear', fake.timed)

    def test_torch_default_entry_needs_no_list(self):
        path = self.directory / 'table.json'
        versions = dict(cublaslt_version=FakeSearch.cublaslt_version, cuda_runtime=torch.version.cuda, driver=DRIVER,
                        device_name=DEVICE_NAME, torch=torch.__version__)
        table = LT.new_choice_table(versions)
        table['choices'][self.key] = dict(index=LT.TORCH_DEFAULT, candidate=None, chosen_us=10.0, default_us=10.0,
                                          source='earlier.json', search='exhaustive', config=None,
                                          list=self.list_params)
        LT.save_choice_table(table, path)
        LT.use_choice_table(path)
        fake = FakeSearch()
        report = self.tune(fake, self.launch_dir('launch1'))
        self.assertEqual((fake.lists, fake.timed, fake.runs), (0, [], []))
        row = report['shapes'][0]
        self.assertEqual((row['choice_source'], row['chosen_index']), ('table', LT.TORCH_DEFAULT))
        self.assertIsNone(row['chosen_config'])

    def test_other_max_candidates_bypasses_the_table(self):
        path = self.directory / 'table.json'
        LT.use_choice_table(path)  # starts empty
        fake = FakeSearch()
        with search_process(fake, self.launch_dir('launch1')):
            entry = LT.exhaustive_autotune(SHAPE, device='cuda:0', max_candidates=50)
            self.assertIsNone(LT._TABLE)  # the table was not even read
            table = LT.active_choice_table('cuda:0')
        self.assertEqual(entry['choice_source'], 'tuned')
        self.assertEqual(table['choices'], {})
        # With the mode's own list the choice goes into the table.
        LT.clear_choices()
        fake = FakeSearch()
        with search_process(fake, self.launch_dir('launch2')):
            LT.exhaustive_autotune(SHAPE, device='cuda:0')
        self.assertEqual(list(table['choices']), [self.key])


if __name__ == '__main__':
    unittest.main()
