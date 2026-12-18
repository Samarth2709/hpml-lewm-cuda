"""T23 tests: the I45 persisting-L2 budget (l2_persist0) on T19, at any batch size R. CPU only.

T23 = T19 + l2_persist0 = 27 / 18 / 9 ('_p27' / '_p18' / '_p9', the L39 option values). The L2 extension is a fake
that records every call, and the runners of throughput.py / evaluate.py are stand-ins.
  - the T23 configs and the names each script accepts;
  - the runner accepts the budget at every R, with the same depth-0 packing, limit and window as at R = 1;
  - throughput.py and evaluate.py run each request of a budget config with the device in that budget, and each
    request of other configs with the previous limit.

Run: cd lewm && python -m unittest test_t23_merge -v
"""
import evaluate as E  # first: evaluate imports the simulator adapter before torch

import contextlib
import copy
import io
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import torch

import benchmark as B
import cuda_planner as CP
import fast_rollout as FR
import l2_policy as L2P
import lt_gemm as LT
import model as M
import narrow_gemm as NG
import profile_request as P
import throughput as T
from cuda_planner import WholeSearchCUDAGraph
from test_eval_batched import FakeBatchRunner, Fakes, fake_plan, run_main
from test_t19_merge import Stop, fake_cuda_model, fake_summary, fake_tune_report

T19 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa'
P27 = T19 + '_p27'
P18 = T19 + '_p18'
P9 = T19 + '_p9'
# config name -> (base config, extra options, dropped options)
EXPECTED_T23 = {
    P27: (T19, dict(l2_persist0=27), ()),
    P18: (T19, dict(l2_persist0=18), ()),
    P9: (T19, dict(l2_persist0=9), ()),
}
BUDGETS = {P27: 27, P18: 18, P9: 9}
CUT = ('cublaslt', 'cutlass')
MIB = 1024 * 1024
DEVICE = 'cuda:0'
NORMAL_LIMIT = 9 * MIB  # the limit the driver starts with in the fake (L38's ncu report: 9 MiB)


class FakeL2Extension:
    """Stands in for the l2_policy extension (no CUDA): records every call and keeps the current limit."""

    def __init__(self, limit=NORMAL_LIMIT, max_persisting=36 * MIB):
        self.calls = []
        self.limit = limit
        self.max_persisting = max_persisting

    def l2_info(self, device):
        self.calls.append(('l2_info', device))
        return dict(device=device, l2_cache_bytes=48 * MIB, max_persisting_l2_bytes=self.max_persisting,
                    max_access_policy_window_bytes=128 * MIB, persisting_l2_limit_bytes=self.limit,
                    cuda_runtime_version=12080)

    def set_persisting_limit(self, device, value):
        self.calls.append(('set_persisting_limit', device, value))
        self.limit = value
        return value

    def reset_persisting_lines(self):
        self.calls.append(('reset_persisting_lines',))

    def resets(self):
        count = 0
        for call in self.calls:
            if call[0] == 'reset_persisting_lines':
                count += 1
        return count


@contextlib.contextmanager
def fake_l2(fake):
    """The fake extension, an empty mode record and no remembered normal limit (all restored afterwards)."""
    with (mock.patch.object(L2P, '_EXTENSION', fake), mock.patch.dict(L2P._MODES, clear=True),
          mock.patch.dict(L2P._NORMAL_LIMITS, clear=True)):
        yield fake


class L2Log:
    """What the device looked like at every planner request: (config, R, mode, limit, resets so far)."""

    def __init__(self, fake):
        self.fake = fake
        self.entries = []

    def note(self, name, r):
        mode = L2P.current_mode(DEVICE)
        self.entries.append((name, r, mode, self.fake.limit, self.fake.resets()))

    def names(self):
        out = set()
        for entry in self.entries:
            out.add(entry[0])
        return out


def expected_mode(name):
    budget = L2P.config_budget(name, B.RUNNER_OPTIONS)
    if budget > 0:
        return L2P.budget_mode(budget), budget * MIB
    return L2P.MODE_NORMAL, NORMAL_LIMIT


class L2LogChecks:
    """Assertions shared by the throughput and evaluate tests (mixed into their TestCase)."""

    def check_log(self, log):
        """Every request saw its config's mode and limit; every mode switch reset the persisting lines."""
        self.assertTrue(log.entries)
        previous = None
        switches = 0
        for name, r, mode, limit, resets in log.entries:
            want_mode, want_limit = expected_mode(name)
            with self.subTest(name=name, r=r):
                self.assertEqual(mode, want_mode)
                self.assertEqual(limit, want_limit)
            if previous is not None and previous[2] != mode:
                switches += 1
                self.assertGreater(resets, previous[4], f'no persisting-line reset between {previous[0]} and {name}')
            previous = (name, r, mode, limit, resets)
        return switches


# --------------------------------------------------------------------------------------------------
# Registry and runner options
# --------------------------------------------------------------------------------------------------

class T23ConfigTest(unittest.TestCase):
    def test_table(self):
        self.assertEqual(B.T23_BASE, T19)
        self.assertEqual(B.T20_BASE, T19)
        self.assertEqual(B.T23_CONFIGS, EXPECTED_T23)
        for name, (base, extra, dropped) in EXPECTED_T23.items():
            with self.subTest(name=name):
                self.assertEqual(dropped, ())
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                self.assertEqual(B.RUNNER_OPTIONS[name], dict(B.RUNNER_OPTIONS[base], **extra))

    def test_option_values_are_opt_loops(self):
        """The budgets are the L39 option values (exact name and value)."""
        for suffix in ('_p27', '_p18', '_p9'):
            self.assertEqual(B.T23_CONFIGS[T19 + suffix][1], B.L39_SUFFIX_OPTIONS[suffix])

    def test_options_written_out(self):
        t19 = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True, wide_chunk_roots=4, wide_chunk_min_depth=3, gemm_backends=CUT, graph_encoder=True,
                   d0_shortcut=True, flat_mod_gather=True, kv_slots=True, splitk_fuse='lt', narrow_gemm='simt',
                   fuse_partials=True, side_norm=True, d2_three_part=True, narrow_rows=192, encoder_fast=True,
                   merged_stream=True, narrow_async=True, window_ahead=True)
        self.assertEqual(B.RUNNER_OPTIONS[T19], t19)  # the base is unchanged
        self.assertEqual(B.RUNNER_OPTIONS[P27], dict(t19, l2_persist0=27))
        self.assertEqual(B.RUNNER_OPTIONS[P18], dict(t19, l2_persist0=18))
        self.assertEqual(B.RUNNER_OPTIONS[P9], dict(t19, l2_persist0=9))

    def test_no_overrides_and_no_larger_window(self):
        """I42's '_rt1' override file names the sites of the R = 1 latency config, so T23 does not take it; I46's
        larger window (rejected in L40) is not used either."""
        for name in EXPECTED_T23:
            options = B.RUNNER_OPTIONS[name]
            self.assertNotIn('choice_overrides', options)
            self.assertNotIn('l2_persist0_window', options)
            self.assertNotIn('l2_persist', options)
            self.assertNotIn('private_streams', options)
            self.assertEqual(L2P.config_window(name, B.RUNNER_OPTIONS), 0)
            self.assertFalse(L2P.config_uses_l2(name, B.RUNNER_OPTIONS))
            self.assertEqual(L2P.config_budget(name, B.RUNNER_OPTIONS), BUDGETS[name])
        self.assertEqual(L2P.config_budget(T19, B.RUNNER_OPTIONS), 0)

    def test_only_opt_loop_and_t23_set_a_budget(self):
        theirs = set()
        # the latency configs with a budget: I45-I60 (budgets, _pv, _rt4_pv, and the rejected candidates on
        # _p27 / rt1).
        for best, table in ((B.L39_BEST, B.L39_SUFFIX_OPTIONS), (B.L40_BEST, B.L40_SUFFIX_OPTIONS),
                            (B.I47_BEST, B.I47_SUFFIX_OPTIONS), (B.I48_BEST, B.I48_SUFFIX_OPTIONS),
                            (B.I49_BUDGET_BEST, B.I49_BUDGET_SUFFIX_OPTIONS), (B.I49_BEST, B.I49_SUFFIX_OPTIONS),
                            (B.I50_BEST, B.I50_SUFFIX_OPTIONS),
                            (B.I50_BUDGET_BEST, B.I50_BUDGET_SUFFIX_OPTIONS),
                            (B.I53_BEST, B.I53_SUFFIX_OPTIONS), (B.I55_BEST, B.I55_SUFFIX_OPTIONS),
                            (B.I59_BEST, B.I59_SUFFIX_OPTIONS), (B.I60_BEST, B.I60_SUFFIX_OPTIONS)):
            for suffix in table:
                theirs.add(best + suffix)
        for name, options in B.RUNNER_OPTIONS.items():
            if name in theirs or name in EXPECTED_T23:
                continue
            if name in B.T24_CONFIGS:
                continue   # T24: T19 + the same budgets up to a batch size R (test_t24_rbudget.py)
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
            self.assertNotIn('l2_persist0', options, name)


    def test_names_are_accepted_everywhere(self):
        names = list(EXPECTED_T23)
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
        args = T.parse_args(['--output', 'out/tp.json', '--configs'] + names + ['--reference', T19])
        self.assertEqual(args.configs, names)
        args = E.parse_args(['--device', 'cuda', '--policies', T19, '--batch-size', '8', '--batch-policies'] + names
                            + ['--output', 'unused.json'])
        self.assertEqual(args.batch_policies, names)
        args = P.build_parser().parse_args(['--output-dir', 'unused', '--configs'] + names)
        self.assertEqual(args.configs, names)


# --------------------------------------------------------------------------------------------------
# The budget at R > 1
# --------------------------------------------------------------------------------------------------

class T23BatchSizeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def test_constructor_accepts_every_batch_size(self):
        """The budget has no batch-size rule: every R and every T20 chunk setting is accepted."""
        for name in EXPECTED_T23:
            for r in (1, 2, 4, 8, 16, 32):
                with self.subTest(name=name, r=r):
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **B.RUNNER_OPTIONS[name])
                    self.assertEqual(runner.batch_size, r)
                    self.assertEqual(runner.l2_persist0, BUDGETS[name])
                    self.assertEqual(runner.rollout_impl, 'fast')
                    self.assertFalse(runner.release_l2())  # nothing packed yet
        for chunk in (dict(wide_chunk_roots=2), dict(wide_chunk_roots=8), dict(wide_chunk_min_depth=2),
                      dict(chunk_conditioning=True)):
            options = dict(B.RUNNER_OPTIONS[P27], **chunk)
            WholeSearchCUDAGraph(None, layout='late', batch_size=16, **options)
        # The rules that stay: no I12 window next to it, no private streams (T06).
        for bad in (dict(l2_persist=True), dict(private_streams=True)):
            with self.assertRaises(ValueError):
                WholeSearchCUDAGraph(None, layout='late', batch_size=8, **dict(B.RUNNER_OPTIONS[P27], **bad))

    def runner(self, name, r):
        options = B.RUNNER_OPTIONS[name]
        return WholeSearchCUDAGraph(copy.deepcopy(self.model), layout='late', batch_size=r, **options)

    def test_packing_and_window_do_not_depend_on_r(self):
        reports = {}
        windows = {}
        for r in (1, 8, 32):
            runner = self.runner(P18, r)
            runner._pack_depth0_l2()
            fake = FakeL2Extension()
            with fake_l2(fake), contextlib.redirect_stdout(io.StringIO()) as printed:
                runner._enable_depth0_l2(torch.device(DEVICE))
                self.assertEqual(L2P.current_mode(DEVICE), 'budget_18')
            self.assertIn('[l2_persist0] budget 18 MiB', printed.getvalue())
            self.assertEqual(fake.limit, 18 * MIB)
            report = dict(runner.l2_report)
            window = dict(report['window'])
            # The buffer address differs per runner; the offset of the window inside it does not.
            window['offset'] = window.pop('ptr') - runner.l2_buffer.data_ptr()
            windows[r] = window
            reports[r] = dict(budget_mb=report['budget_mb'], limit=report['persisting_limit_bytes'],
                              depth0=report['depth0'], hit_ratio=window['hit_ratio'])
            layers = runner.model.predictor.transformer.layers
            self.assertEqual(layers[0].attn.to_qkv.weight.data_ptr(), runner.l2_buffer.data_ptr())
        self.assertEqual(reports[8], reports[1])
        self.assertEqual(reports[32], reports[1])
        self.assertEqual(windows[8], windows[1])
        self.assertEqual(windows[32], windows[1])
        self.assertEqual(reports[1]['hit_ratio'], 1.0)
        self.assertEqual(reports[1]['limit'], 18 * MIB)

    def test_build_at_r8_packs_a_private_copy_first(self):
        """_build at R = 8 (tuners and torch.compile mocked): the model is replaced by a packed private copy before
        the conditioning tables, the tuning recordings and the trace; the caller's model is untouched."""
        model = copy.deepcopy(self.model)
        original_qkv = model.predictor.transformer.layers[0].attn.to_qkv.weight.data_ptr()
        runner = WholeSearchCUDAGraph(model, layout='late', batch_size=8, **B.RUNNER_OPTIONS[P27])
        runner.effective_gemm_backends = CUT  # no CUTLASS build on CPU
        seen = {}
        real_tables = FR.get_conditioning_tables
        real_rollout = FR.rollout_fast

        def packed_now(m):
            qkv = m.predictor.transformer.layers[0].attn.to_qkv.weight.data_ptr()
            return runner.l2_buffer is not None and qkv == runner.l2_buffer.data_ptr()

        def tables_spy(m, plan):
            seen.setdefault('tables', []).append((m is runner.model, packed_now(m), plan.batch_size))
            return real_tables(m, plan)

        def rollout_spy(m, *args, **kwargs):
            seen.setdefault('rollouts', []).append((m is runner.model, packed_now(m)))
            return real_rollout(m, *args, **kwargs)

        def fake_compile(fn, **kwargs):
            seen['compile'] = packed_now(runner.model)
            raise Stop()

        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', return_value=fake_tune_report()),
              mock.patch.object(LT, 'tune_partials', return_value=fake_tune_report()),
              mock.patch.object(LT, 'summarize_partials', return_value=fake_summary()),
              mock.patch.object(NG, 'tune_narrow', return_value=fake_tune_report()),
              mock.patch.object(NG, 'summarize_narrow', return_value=fake_summary()),
              mock.patch.object(FR, 'get_conditioning_tables', side_effect=tables_spy),
              mock.patch.object(FR, 'rollout_fast', side_effect=rollout_spy),
              mock.patch.object(CP.torch, 'compile', side_effect=fake_compile),
              contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaises(Stop):
                runner._build(torch.device('cpu'))
        self.assertIsNot(runner.model, model)
        self.assertEqual(model.predictor.transformer.layers[0].attn.to_qkv.weight.data_ptr(), original_qkv)
        # The same depth-0 Linears as an R = 1 runner packs (27 MiB: 18 of the 24).
        single = self.runner(P27, 1)
        single._pack_depth0_l2()
        self.assertEqual(runner.l2_depth0, single.l2_depth0)
        self.assertEqual(runner.l2_depth0['items'], 18)
        # The full R = 8 plan's tables first, then the g = 4 chunk plan's tables (T02 from depth 3; the recording
        # rollouts ask for them again), all on the packed copy.
        self.assertEqual(seen['tables'][:2], [(True, True, 8), (True, True, 4)])
        for entry in seen['tables']:
            self.assertEqual(entry[:2], (True, True))
        self.assertTrue(seen['rollouts'])
        for entry in seen['rollouts']:
            self.assertEqual(entry, (True, True))
        self.assertTrue(seen['compile'])

    def test_drop_runner_releases_a_batched_budget_runner(self):
        runner = self.runner(P9, 8)
        runner._pack_depth0_l2()
        runner.l2_buffer = types.SimpleNamespace(device=torch.device(DEVICE))   # as if built on CUDA
        fake_model = fake_cuda_model()
        fake = FakeL2Extension()
        with fake_l2(fake):
            B.apply_l2_policy(P9, DEVICE)
            self.assertEqual(fake.limit, 9 * MIB)
            fake.calls.clear()
            with mock.patch.dict(B._RUNNER_CACHE, {(id(fake_model), P9, 8): runner}, clear=True):
                self.assertTrue(B.drop_runner(fake_model, P9, 8))
            self.assertEqual(fake.calls, [('reset_persisting_lines',), ('set_persisting_limit', 0, NORMAL_LIMIT)])
            self.assertEqual(L2P.current_mode(DEVICE), L2P.MODE_NORMAL)


# --------------------------------------------------------------------------------------------------
# throughput.py: the per-config switch before every request
# --------------------------------------------------------------------------------------------------

class ModeRunner:
    """A runner stand-in that notes the device's L2 mode at every request. Plans: zeros (all configs agree)."""

    def __init__(self, name, r, log):
        self.name = name
        self.r = r
        self.log = log
        self.l2_persist0 = L2P.config_budget(name, B.RUNNER_OPTIONS)
        self.l2_report = None
        if self.l2_persist0 > 0:
            self.l2_report = dict(budget_mb=self.l2_persist0, batch_size=r)

    def request(self, pixels, goals, seeds):
        self.log.note(self.name, self.r)
        actions = torch.zeros(self.r, M.HORIZON, M.ACTION_DIM)
        return {'actions': actions, 'std': torch.ones_like(actions), 'cost': torch.zeros(self.r)}


def fake_image_pair(scene):
    pixels = torch.full((1, 1, 3, 2, 2), float(scene))
    return pixels, pixels.clone()


class FakeSampler:
    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def summary(self):
        return {}


class ModeWorld:
    """benchmark patched so throughput.py runs ModeRunners: batched ones (get_batch_runner) and R = 1 ones
    (get_runner, used by the REAL benchmark.run for the twin / single-truth plans). apply_l2_policy is real."""

    def __init__(self, log):
        self.log = log
        self.batched = {}
        self.single = {}

    def get_batch_runner(self, model, name, r):
        key = (name, r)
        if key not in self.batched:
            self.batched[key] = ModeRunner(name, r, self.log)
        return self.batched[key]

    def get_runner(self, model, name, batch_size=1):
        key = (name, batch_size)
        if key not in self.single:
            self.single[key] = ModeRunner(name, batch_size, self.log)
        return self.single[key]

    @contextlib.contextmanager
    def patched(self):
        with (mock.patch.object(B, 'get_batch_runner', side_effect=self.get_batch_runner),
              mock.patch.object(B, 'get_runner', side_effect=self.get_runner),
              mock.patch.object(B, 'sync'),
              mock.patch.object(M, 'image_pair', side_effect=fake_image_pair),
              mock.patch.object(P, 'GpuSampler', FakeSampler),
              mock.patch.object(P, 'CpuSampler', FakeSampler),
              contextlib.redirect_stdout(io.StringIO())):
            yield


class ThroughputSwitchTest(L2LogChecks, unittest.TestCase):
    CONFIGS = [B.BATCHED_BASELINE, T19, P27, P9]

    def args(self, output, *extra):
        words = ['--device', DEVICE, '--configs'] + self.CONFIGS + ['--reference', T19, '--batch-sizes', '1', '2',
                                                                     '--scenes', '12', '3', '--repeats', '4',
                                                                     '--warmups', '2', '--bootstrap-resamples', '20',
                                                                     '--output', str(output)]
        return T.parse_args(words + list(extra))

    def test_every_request_of_every_stage(self):
        fake = FakeL2Extension()
        log = L2Log(fake)
        world = ModeWorld(log)
        apply_calls = []
        real_apply = B.apply_l2_policy

        def apply_spy(name, device, batch_size=None):
            apply_calls.append(name)
            return real_apply(name, device, batch_size)   # T24: the request's R is passed on

        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(Path(tmp) / 'tp.json', '--check-roots-single', '--single-truth', T19,
                             '--sustained-seconds', '0.002')
            with fake_l2(fake), world.patched(), mock.patch.object(B, 'apply_l2_policy', side_effect=apply_spy):
                points = []
                plan_cache = {}
                for r in args.batch_sizes:
                    points.append(T.measure_batch_size(fake_cuda_model(), r, args, {}, plan_cache))
        switches = self.check_log(log)
        self.assertGreater(switches, 10)   # the paired design interleaves the configs repeat by repeat
        self.assertEqual(log.names(), set(self.CONFIGS) | {'baseline_compiled'})
        # Every config ran at both R: per scene 1 cold start + 2 warm-ups + 4 timed repeats, then >= 1 sustained.
        for r in (1, 2):
            for name in self.CONFIGS:
                count = 0
                for entry in log.entries:
                    if entry[0] == name and entry[1] == r:
                        count += 1
                self.assertGreaterEqual(count, 2 * (1 + 2 + 4) + 1, (name, r))
        # The root-0 twins and the --check-roots-single truth ran through the real benchmark.run (R = 1 runners).
        self.assertIn((T19, 1), world.single)
        self.assertIn((P27, 1), world.single)
        self.assertIn(('baseline_compiled', 1), world.single)
        # The switch ran at least once per batched request (sustained: once per run, before its loop).
        batched_requests = 0
        for runner in world.batched.values():
            batched_requests += 1
        self.assertGreater(len(apply_calls), 2 * 2 * len(self.CONFIGS) * (1 + 2 + 4))
        self.assertEqual(batched_requests, 2 * len(self.CONFIGS))
        # The budget runners' l2 reports are recorded per R.
        for point in points:
            r = point['batch_size']
            self.assertEqual(sorted(point['l2']), sorted([P27, P9]))
            self.assertEqual(point['l2'][P27], dict(budget_mb=27, batch_size=r))
            self.assertEqual(len(point['sustained']), len(self.CONFIGS))
        # A config without a budget after a budget config: the lines reset and the limit from before is back.
        self.assertIn(('set_persisting_limit', 0, NORMAL_LIMIT), fake.calls)

    def test_timed_repeat_order_with_spied_requests(self):
        """time_scene: before every timed request the device is in that config's mode, whatever the order."""
        fake = FakeL2Extension()
        log = L2Log(fake)
        world = ModeWorld(log)
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(Path(tmp) / 'tp.json')
            with fake_l2(fake), world.patched():
                runners = {}
                for name in self.CONFIGS:
                    runners[name] = world.get_batch_runner(None, name, 2)
                _, pixels, goals, seeds = B.batch_inputs(12, 47, 2)
                samples, orders = T.time_scene(None, 2, 12, list(self.CONFIGS), runners, (pixels, goals, seeds),
                                               args, {})
        self.assertEqual(len(orders), 4)
        self.assertEqual(len(log.entries), 4 * len(self.CONFIGS))
        order = []
        for entry in log.entries:
            order.append(entry[0])
        flat = []
        for repeat in orders:
            flat.extend(repeat)
        self.assertEqual(order, flat)   # the requests ran in the shuffled order
        self.check_log(log)
        for name in self.CONFIGS:
            self.assertEqual(len(samples[name]), 4)

    def test_probe_applies_the_budget(self):
        fake = FakeL2Extension()
        log = L2Log(fake)
        world = ModeWorld(log)
        with fake_l2(fake), world.patched(), mock.patch.object(B, 'drop_runner') as drop:
            for name in (P27, T19, P9, B.BATCHED_BASELINE, P18):
                record = T.probe_one(fake_cuda_model(), name, 4, 12, 47, DEVICE)
                self.assertTrue(record['ok'], record)
        self.assertEqual(len(log.entries), 5)
        self.check_log(log)
        self.assertEqual(drop.call_count, 5)

    def test_sustained_run_applies_the_budget_once_before_the_loop(self):
        fake = FakeL2Extension()
        log = L2Log(fake)
        world = ModeWorld(log)
        with tempfile.TemporaryDirectory() as tmp, fake_l2(fake), world.patched():
            for name in (P27, T19, P18):
                runner = world.get_batch_runner(None, name, 8)
                inputs = B.batch_inputs(12, 47, 8)[1:]
                record = T.run_sustained(runner, name, 8, inputs, 0.002, DEVICE, Path(tmp) / f'{name}.csv')
                self.assertGreaterEqual(record['batched_requests'], 1)
        self.check_log(log)
        self.assertEqual(log.names(), {P27, T19, P18})


# --------------------------------------------------------------------------------------------------
# evaluate.py: the per-config switch before every replan
# --------------------------------------------------------------------------------------------------

class ModeBatchRunner(FakeBatchRunner):
    """test_eval_batched's fake batched runner that also notes the device's L2 mode at every request."""

    def __init__(self, config, batch_size, calls, log):
        super().__init__(config, batch_size, calls, 0.0)
        self.log = log

    def request(self, pixels, goal, seeds):
        self.log.note(self.config, self.batch_size)
        return super().request(pixels, goal, seeds)


class ModeSingleRunner:
    """An R = 1 runner for the REAL benchmark.run (single-request policies): notes the mode, plans like fake_run."""

    def __init__(self, name, log):
        self.name = name
        self.log = log

    def request(self, pixels, goal, seed):
        self.log.note(self.name, 1)
        return {'actions': fake_plan(pixels, goal, seed, self.name)[None]}


class ModeFakes(Fakes):
    """test_eval_batched's Fakes with a 'cuda:0' model (so the L2 policy acts), mode-noting batched runners, and the
    real benchmark.run for the single-request policies (its runner is a ModeSingleRunner)."""

    def __init__(self, log):
        super().__init__()
        self.model = fake_cuda_model()
        self.log = log

    def get_batch_runner(self, model, name, batch_size):
        self.runner_builds.append((name, batch_size))
        return ModeBatchRunner(name, batch_size, self.calls, self.log)

    def get_runner(self, model, name, batch_size=1):
        return ModeSingleRunner(name, self.log)

    def __enter__(self):
        super().__enter__()
        self.stack.enter_context(mock.patch.object(E, 'run', B.run))
        self.stack.enter_context(mock.patch.object(B, 'get_runner', self.get_runner))
        return self


class EvaluateSwitchTest(L2LogChecks, unittest.TestCase):
    ARGS = ['--device', 'cuda', '--set', 'dev', '--max-rows', '3', '--bootstrap-resamples', '50']

    def test_batched_and_single_policies(self):
        fake = FakeL2Extension()
        log = L2Log(fake)
        fakes = ModeFakes(log)
        with fake_l2(fake), fakes:
            report = run_main(self.ARGS + ['--policies', T19, P27, '--batch-size', '2', '--batch-policies',
                                           P27, T19, P9])
        switches = self.check_log(log)
        self.assertGreater(switches, 4)
        # 3 rows x 2 seeds: 6 single episodes x 2 replans per single policy; 3 groups x 2 replans per batched one.
        single = 0
        batched = 0
        for name, r, _, _, _ in log.entries:
            if r == 1:
                single += 1
            else:
                batched += 1
        self.assertEqual(single, 2 * 6 * 2)
        self.assertEqual(batched, 3 * 3 * 2)
        self.assertEqual(fakes.runner_builds, [(P27, 2), (T19, 2), (P9, 2)])
        for name in (P27 + '@R2', T19 + '@R2', P9 + '@R2'):
            self.assertIn(name, report['gates'])
        # The batched T19 replans came right after the batched _p27 ones: lines reset and the old limit is back.
        first_t19 = None
        for index, entry in enumerate(log.entries):
            if entry[0] == T19 and entry[1] == 2:
                first_t19 = index
                break
        before = log.entries[first_t19 - 1]
        self.assertEqual(before[:3], (P27, 2, 'budget_27'))
        self.assertEqual(log.entries[first_t19][2:4], (L2P.MODE_NORMAL, NORMAL_LIMIT))

    def test_batched_group_switches_before_each_replan(self):
        """batched_group alone: a no-budget config's first replan right after a budget was set finds the normal
        limit, and a budget config's replans find its budget."""
        fake = FakeL2Extension()
        log = L2Log(fake)
        fakes = ModeFakes(log)
        data = __import__('test_eval_batched').synthetic_data()
        scale, offset = E.load_normalization()
        group = [(0, 42), (3, 43)]
        with fake_l2(fake), fakes:
            for config in (P18, T19, P27, P27, B.BATCHED_BASELINE):
                runner = fakes.get_batch_runner(fakes.model, config, 2)
                E.batched_group(data, group, config, fakes.model, runner, scale, offset)
        self.assertEqual(len(log.entries), 5 * 2)
        self.check_log(log)


if __name__ == '__main__':
    unittest.main()
