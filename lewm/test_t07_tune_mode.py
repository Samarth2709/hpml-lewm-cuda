"""T07 tests: power-aware (sustained-load) cuBLASLt algorithm selection (lt_gemm tune_mode='sustained').

CPU: the per-mode choice cache ('burst' is the default, two modes never share a choice, torch.compile re-traces
when the mode changes); calls_per_graph, round_robin, summarize_rounds and sustained_choice; time_sustained, Heater
and GpuSampler with fakes; lt_autotune / gelu_autotune / tune_shapes on fake GPU primitives (FakeGpu); the
lt_tune_mode planner option, profile_request and the T07 configs.
GPU (CUDA and LEWM_CANDIDATE_TESTS=1): three real GEMM shapes tuned in both modes and checked against F.linear, and
the _wc4_pw runner at R = 8 vs _wc4 (all roots within 1e-5).

Run: cd lewm && python -m unittest test_t07_tune_mode -v
GPU: cd lewm && LEWM_CANDIDATE_TESTS=1 python -m unittest test_t07_tune_mode.TuneModeCudaTest -v
"""
import contextlib
import io
import json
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
import lt_gemm as LT
import model as M
import optimized as O
import fast_rollout as FR
import profile_request as P
import throughput as T
from cuda_planner import ConcurrentRunner, WholeSearchCUDAGraph

BASE = 'optimized_tree_cuda_cond_merge_lt'
WC4 = 'optimized_tree_cuda_cond_merge_lt_wc4'
ENC_WC4 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4'
PW = 'optimized_tree_cuda_cond_merge_lt_pw'
WC4_PW = 'optimized_tree_cuda_cond_merge_lt_wc4_pw'
ENC_WC4_PW = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4_pw'
# The expected T07 table: config name -> base config.
EXPECTED_T07 = {PW: BASE, WC4_PW: WC4, ENC_WC4_PW: ENC_WC4}
GPU_TESTS = torch.cuda.is_available() and os.environ.get('LEWM_CANDIDATE_TESTS') == '1'
REAL_RANDOM_PROBLEM = LT.random_problem
SHAPE = LT.GemmShape(64, 32, 16, True)
GELU_SHAPE = LT.GemmShape(64, 32, 16, True, True)
# Per-round factors of the fake sustained replays: the median is 1.01 (the 3.0 outlier does not matter).
ROUND_FACTORS = (1.00, 1.20, 0.95, 1.05, 3.00, 0.98, 1.01)
# Fake us per call. Key TORCH_DEFAULT (-1) = the default path, else the algorithm index. Candidate 3 is wrong.
BURST_US = {LT.TORCH_DEFAULT: 10.0, 0: 9.0, 1: 9.5, 2: 12.0, 3: 5.0}
SUSTAINED_US = {LT.TORCH_DEFAULT: 10.0, 0: 9.8, 1: 8.0, 2: 11.0, 3: 4.0}


def fake_cuda_model():
    """Stands in for a model in benchmark.get_runner: only parameters() -> one 'cuda' device is used."""
    param = types.SimpleNamespace(device='cuda:0')
    return types.SimpleNamespace(parameters=lambda: iter([param]))


class FakeCudaInput:
    """Stands in for a CUDA x in lt_gemm.linear: only shape, numel, device and reshape are used."""

    def __init__(self, rows, width):
        self.shape = (rows, width)
        self.device = torch.device('cuda', 0)

    def numel(self):
        return self.shape[0] * self.shape[1]

    def reshape(self, *shape):
        return self


class FakeOutput:
    """What the mocked lt_linear returns: remembers the algorithm index and epilogue."""

    def __init__(self, index, epilogue):
        self.index = index
        self.epilogue = epilogue

    def reshape(self, *shape):
        return self


def fake_lt_linear(x, weight, bias, index, epilogue=LT.EPILOGUE_AUTO):
    return FakeOutput(index, epilogue)


class FakeGraph:
    def __init__(self, key, calls):
        self.key = key
        self.calls = calls
        self.replays = 0


class FakeHeater:
    def __init__(self, log):
        self.log = log
        self.seconds = 0.0
        log.append(('heater',))

    def heat(self, seconds):
        self.log.append(('heat', seconds))
        self.seconds += seconds


class FakeSampler:
    def __init__(self):
        self.count = 0

    def sample(self):
        self.count += 1

    def summary(self):
        return dict(sm_clock_mhz=1110.0, power_w=72.0, telemetry_samples=self.count)


class FakeGpu:
    """Runs lt_gemm's tuning code on the CPU: fake candidates, CPU problems, fake timings, fake graphs and heater.

    burst_us / sustained_us: {key: us per call} (key TORCH_DEFAULT for the default path, else the algorithm index).
    Candidates in `bad` return a wrong result, so they fail the check. log: ('heater',), ('heat', s),
    ('capture', key, calls) and ('replay', key) in order. capture_modes: the active tune mode at every capture.
    """

    def __init__(self, burst_us=None, sustained_us=None, bad=(3,), count=4):
        self.burst_us = dict(BURST_US if burst_us is None else burst_us)
        self.sustained_us = dict(SUSTAINED_US if sustained_us is None else sustained_us)
        self.bad = set(bad)
        self.count = count
        self.last = None
        self.epilogues = {}
        self.log = []
        self.capture_modes = []
        self.timed = []

    def candidates(self, shape, device=None):
        rows = []
        for index in range(self.count):
            rows.append(dict(index=index, tile=f'tile{index}'))
        return rows

    def random_problem(self, shape, device, seed):
        return REAL_RANDOM_PROBLEM(LT.GemmShape(*shape), 'cpu', seed)

    def lt_linear(self, x, w, bias, algo, epilogue=LT.EPILOGUE_AUTO):
        self.last = algo
        self.epilogues[algo] = epilogue
        out = F.linear(x, w, bias)
        if epilogue == LT.EPILOGUE_GELU_BIAS:
            out = F.gelu(out)
        if algo in self.bad:
            out = out + 1.0
        return out

    def key_of(self, call):
        """The key of a timing call: the algorithm index it runs (TORCH_DEFAULT: no lt_linear call)."""
        self.last = LT.TORCH_DEFAULT
        call()
        return self.last

    def time_in_graph(self, call, repeats, warmups, calls=LT.GRAPH_CALLS):
        key = self.key_of(call)
        self.timed.append(key)
        return self.burst_us[key]

    def capture_graph(self, call, calls, pool=None):
        key = self.key_of(call)
        self.log.append(('capture', key, calls))
        self.capture_modes.append(LT.active_tune_mode())
        return FakeGraph(key, calls)

    def replay_us(self, graph):
        self.log.append(('replay', graph.key))
        factor = ROUND_FACTORS[graph.replays]
        graph.replays += 1
        return self.sustained_us[graph.key] * graph.calls * factor

    @contextlib.contextmanager
    def active(self):
        patches = [
            mock.patch.object(LT, 'candidates', side_effect=self.candidates),
            mock.patch.object(LT, 'random_problem', side_effect=self.random_problem),
            mock.patch.object(LT, 'lt_linear', side_effect=self.lt_linear),
            mock.patch.object(LT, 'time_in_graph', side_effect=self.time_in_graph),
            mock.patch.object(LT, 'capture_graph', side_effect=self.capture_graph),
            mock.patch.object(LT, 'replay_us', side_effect=self.replay_us),
            mock.patch.object(LT, 'Heater', side_effect=lambda device=None: FakeHeater(self.log)),
            mock.patch.object(LT, 'GpuSampler', side_effect=lambda device=None: FakeSampler()),
            mock.patch.object(torch.cuda, 'synchronize'),
            mock.patch.object(torch.cuda, 'graph_pool_handle', return_value='pool'),
        ]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            yield self

    def events(self, kind):
        result = []
        for event in self.log:
            if event[0] == kind:
                result.append(event)
        return result


def expected_sustained_log(keys, burst_us):
    """The log of one time_sustained call: every capture, heat, then the rounds with the heater in between."""
    log = []
    for key in keys:
        log.append(('capture', key, LT.calls_per_graph(burst_us[key])))
    log.append(('heat', LT.HEAT_SECONDS))
    for round_index in range(LT.SUSTAINED_ROUNDS):
        if round_index > 0:
            log.append(('heat', LT.BETWEEN_ROUNDS_SECONDS))
        for key in keys:
            log.append(('replay', key))
    return log


def isolate_choice_table(test):
    """T08: run `test` without the environment's choice table (LEWM_LT_CHOICES / LEWM_LT_CHOICES_OUT unset), so
    fake tunings never read a committed table nor write a launch's table. Undone at the test's cleanup."""
    patch = mock.patch.dict(os.environ)
    patch.start()
    test.addCleanup(patch.stop)
    os.environ.pop(LT.CHOICES_ENV, None)
    os.environ.pop(LT.CHOICES_OUT_ENV, None)
    LT.reset_choice_table()
    test.addCleanup(LT.reset_choice_table)


def median_factor():
    values = sorted(ROUND_FACTORS)
    return values[len(values) // 2]


# --------------------------------------------------------------------------------------------------
# The tune-mode cache
# --------------------------------------------------------------------------------------------------

class TuneModeCacheTest(unittest.TestCase):
    def setUp(self):
        LT.clear_choices()

    def tearDown(self):
        LT.clear_choices()

    def test_default_mode_and_context(self):
        self.assertEqual(LT.TUNE_MODES, ('burst', 'sustained'))
        self.assertEqual(LT.DEFAULT_TUNE_MODE, 'burst')
        self.assertEqual(LT.active_tune_mode(), 'burst')
        with LT.using_tune_mode('sustained') as mode:
            self.assertEqual(mode, 'sustained')
            self.assertEqual(LT.active_tune_mode(), 'sustained')
            with LT.using_tune_mode('burst'):
                self.assertEqual(LT.active_tune_mode(), 'burst')
            self.assertEqual(LT.active_tune_mode(), 'sustained')
        self.assertEqual(LT.active_tune_mode(), 'burst')
        # Restored after an exception too.
        with self.assertRaises(KeyError):
            with LT.using_tune_mode('sustained'):
                raise KeyError('boom')
        self.assertEqual(LT.active_tune_mode(), 'burst')
        with self.assertRaisesRegex(ValueError, 'tune_mode must be one of'):
            with LT.using_tune_mode('fast'):
                pass
        self.assertEqual(LT.active_tune_mode(), 'burst')
        self.assertEqual(LT.resolve_tune_mode(None), 'burst')
        self.assertEqual(LT.resolve_tune_mode('sustained'), 'sustained')
        with self.assertRaises(ValueError):
            LT.resolve_tune_mode('Burst')

    def test_shape_key_includes_the_mode(self):
        burst = LT.shape_key('cuda:0', SHAPE, 'burst')
        sustained = LT.shape_key('cuda:0', SHAPE, 'sustained')
        self.assertEqual(burst, (0, 64, 32, 16, True, False, 'burst'))
        self.assertEqual(sustained, (0, 64, 32, 16, True, False, 'sustained'))
        self.assertNotEqual(burst, sustained)
        # No mode: the active one.
        self.assertEqual(LT.shape_key('cuda:0', SHAPE), burst)
        with LT.using_tune_mode('sustained'):
            self.assertEqual(LT.shape_key('cuda:0', SHAPE), sustained)
        # GELU shapes still have their own keys in each mode.
        self.assertNotEqual(LT.shape_key('cuda:0', GELU_SHAPE, 'burst'), burst)

    def test_two_modes_never_share_choices(self):
        LT.set_choice('cuda:0', SHAPE, 3)
        self.assertEqual(LT.choice_for('cuda:0', SHAPE), 3)
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'burst'), 3)
        self.assertIsNone(LT.choice_for('cuda:0', SHAPE, 'sustained'))
        with LT.using_tune_mode('sustained'):
            self.assertIsNone(LT.choice_for('cuda:0', SHAPE))
            LT.set_choice('cuda:0', SHAPE, 5)
            self.assertEqual(LT.choice_for('cuda:0', SHAPE), 5)
        # The sustained choice did not overwrite the burst one.
        self.assertEqual(LT.choice_for('cuda:0', SHAPE), 3)
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'sustained'), 5)
        LT.set_choice('cuda:0', SHAPE, LT.TORCH_DEFAULT, 'burst')
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'burst'), LT.TORCH_DEFAULT)
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'sustained'), 5)
        LT.clear_choices()
        self.assertIsNone(LT.choice_for('cuda:0', SHAPE, 'burst'))
        self.assertIsNone(LT.choice_for('cuda:0', SHAPE, 'sustained'))

    def test_compiled_code_retraces_when_the_mode_changes(self):
        """torch.compile reads the choice at trace time and guards on the active mode, so a function traced in
        one mode never runs with another mode's algorithm index baked in."""
        LT.set_choice('cuda:0', SHAPE, 3, 'burst')
        LT.set_choice('cuda:0', SHAPE, 5, 'sustained')

        def add_choice(t):
            return t + LT.choice_for('cuda:0', SHAPE)

        torch._dynamo.reset()
        try:
            compiled = torch.compile(add_choice, backend='eager', dynamic=False)
            t = torch.zeros(2)
            self.assertEqual(compiled(t).tolist(), [3.0, 3.0])
            with LT.using_tune_mode('sustained'):
                self.assertEqual(compiled(t).tolist(), [5.0, 5.0])
            self.assertEqual(compiled(t).tolist(), [3.0, 3.0])
        finally:
            torch._dynamo.reset()

    def test_linear_uses_the_active_mode(self):
        x = FakeCudaInput(64, 16)
        weight = torch.zeros(32, 16)
        bias = torch.zeros(32)
        LT.set_choice('cuda:0', SHAPE, 3, 'burst')
        LT.set_choice('cuda:0', SHAPE, 5, 'sustained')
        LT.set_choice('cuda:0', GELU_SHAPE, 1, 'burst')
        LT.set_choice('cuda:0', GELU_SHAPE, 2, 'sustained')
        with mock.patch.object(LT, 'lt_linear', side_effect=fake_lt_linear):
            self.assertEqual(LT.linear(x, weight, bias).index, 3)
            out = LT.linear_gelu(x, weight, bias)
            self.assertEqual((out.index, out.epilogue), (1, LT.EPILOGUE_GELU_BIAS))
            with LT.using_tune_mode('sustained'):
                self.assertEqual(LT.linear(x, weight, bias).index, 5)
                out = LT.linear_gelu(x, weight, bias)
                self.assertEqual((out.index, out.epilogue), (2, LT.EPILOGUE_GELU_BIAS))
            self.assertEqual(LT.linear(x, weight, bias).index, 3)
        # A mode without a choice uses F.linear.
        LT.clear_choices()
        LT.set_choice('cuda:0', SHAPE, 3, 'burst')
        with (mock.patch.object(LT, 'lt_linear', side_effect=fake_lt_linear) as op,
              mock.patch.object(LT.F, 'linear', return_value='flinear')):
            with LT.using_tune_mode('sustained'):
                self.assertEqual(LT.linear(x, weight, bias), 'flinear')
            op.assert_not_called()


# --------------------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------------------

class SustainedHelperTest(unittest.TestCase):
    def test_calls_per_graph(self):
        self.assertEqual(LT.SUSTAINED_GRAPH_US, 5000.0)
        self.assertEqual(LT.GRAPH_CALLS, 20)
        self.assertEqual(LT.calls_per_graph(2.0), 2500)
        self.assertEqual(LT.calls_per_graph(3.0), 1667)        # ceil(1666.7)
        self.assertEqual(LT.calls_per_graph(100.0), 50)
        self.assertEqual(LT.calls_per_graph(250.0), 20)        # exactly 20
        self.assertEqual(LT.calls_per_graph(400.0), 20)        # 13 < GRAPH_CALLS
        self.assertEqual(LT.calls_per_graph(5000.0), 20)
        for bad in (None, 0.0, -1.0, float('nan')):
            with self.subTest(estimate=bad):
                self.assertEqual(LT.calls_per_graph(bad), LT.GRAPH_CALLS)
        self.assertEqual(LT.calls_per_graph(1e-6), LT.SUSTAINED_MAX_CALLS)
        self.assertEqual(LT.calls_per_graph(10.0, target_us=1000.0, minimum=5), 100)
        self.assertEqual(LT.calls_per_graph(10.0, maximum=300), 300)
        # One replay lasts at least the target (when the minimum and the guard do not apply).
        for estimate in (1.7, 2.3, 9.9, 37.0, 180.0):
            with self.subTest(estimate=estimate):
                self.assertGreaterEqual(LT.calls_per_graph(estimate) * estimate, LT.SUSTAINED_GRAPH_US)

    def test_round_robin(self):
        schedule = LT.round_robin(['a', 'b', 'c'], 3)
        self.assertEqual(schedule, [['a', 'b', 'c'], ['a', 'b', 'c'], ['a', 'b', 'c']])
        schedule[0].append('x')
        self.assertEqual(schedule[1], ['a', 'b', 'c'])  # every round is its own list
        self.assertEqual(LT.round_robin([LT.TORCH_DEFAULT, 4, 2], 1), [[LT.TORCH_DEFAULT, 4, 2]])
        self.assertEqual(LT.round_robin(['a'], 0), [])
        self.assertEqual(len(LT.round_robin(['a', 'b'], LT.SUSTAINED_ROUNDS)), 7)

    def test_summarize_rounds_takes_the_median(self):
        per_call = {LT.TORCH_DEFAULT: [10.0, 11.0, 9.0, 30.0, 10.5, 9.5, 10.2], 4: [5.0, 5.0, 5.0]}
        results = LT.summarize_rounds(per_call, {LT.TORCH_DEFAULT: 500, 4: 1000})
        self.assertEqual(results[LT.TORCH_DEFAULT]['median_us'], 10.2)
        self.assertEqual(results[LT.TORCH_DEFAULT]['calls'], 500)
        self.assertEqual(results[LT.TORCH_DEFAULT]['round_us'], per_call[LT.TORCH_DEFAULT])
        self.assertIsNot(results[LT.TORCH_DEFAULT]['round_us'], per_call[LT.TORCH_DEFAULT])
        self.assertEqual(results[4], dict(calls=1000, round_us=[5.0, 5.0, 5.0], median_us=5.0))

    def burst_entry(self):
        rows = [dict(index=0, ok=True, median_us=9.0), dict(index=1, ok=True, median_us=9.5),
                dict(index=2, ok=False, error='wrong'), dict(index=3, ok=True, median_us=12.0)]
        chosen_index, chosen_us = LT.choose(10.0, rows)
        entry = dict(default_us=10.0, chosen_index=chosen_index, chosen_us=chosen_us, speedup=10.0 / chosen_us,
                     candidates=rows)
        return entry, rows

    def results(self, values):
        results = {}
        for key, value in values.items():
            results[key] = dict(calls=100, round_us=[value] * 7, median_us=value)
        return results

    def test_burst_estimates(self):
        entry, rows = self.burst_entry()
        self.assertEqual(LT.burst_estimates(entry, rows), {LT.TORCH_DEFAULT: 10.0, 0: 9.0, 1: 9.5, 3: 12.0})

    def test_sustained_choice_can_differ_from_burst(self):
        entry, rows = self.burst_entry()
        self.assertEqual(entry['chosen_index'], 0)  # burst winner
        results = self.results({LT.TORCH_DEFAULT: 10.0, 0: 9.8, 1: 8.0, 3: 11.0})
        out = LT.sustained_choice(entry, rows, results)
        self.assertIs(out, entry)
        self.assertEqual(entry['chosen_index'], 1)
        self.assertEqual(entry['chosen_us'], 8.0)
        self.assertEqual(entry['speedup'], 10.0 / 8.0)
        self.assertEqual(entry['default_us'], 10.0)
        self.assertEqual((entry['burst_chosen_index'], entry['burst_chosen_us']), (0, 9.0))
        self.assertEqual(entry['burst_default_us'], 10.0)
        self.assertEqual(entry['burst_speedup'], 10.0 / 9.0)
        self.assertEqual(entry['default_sustained_calls'], 100)
        self.assertEqual([row.get('burst_us') for row in rows], [9.0, 9.5, None, 12.0])
        self.assertEqual([row.get('median_us') for row in rows], [9.8, 8.0, None, 11.0])
        self.assertEqual(rows[1]['sustained_calls'], 100)
        self.assertEqual(len(rows[1]['sustained_round_us']), 7)
        self.assertNotIn('sustained_calls', rows[2])

    def test_sustained_choice_keeps_the_min_gain_rule(self):
        # Best candidate only 0.5% faster than the default under sustained load: the default stays.
        entry, rows = self.burst_entry()
        LT.sustained_choice(entry, rows, self.results({LT.TORCH_DEFAULT: 10.0, 0: 9.95, 1: 9.99, 3: 10.5}))
        self.assertEqual(entry['chosen_index'], LT.TORCH_DEFAULT)
        self.assertEqual(entry['chosen_us'], 10.0)
        self.assertEqual(entry['burst_chosen_index'], 0)
        # The default gets slower under load than the candidates: a candidate wins even if burst chose the default.
        rows = [dict(index=0, ok=True, median_us=10.5)]
        entry = dict(default_us=10.0, chosen_index=LT.TORCH_DEFAULT, chosen_us=10.0, speedup=1.0)
        LT.sustained_choice(entry, rows, self.results({LT.TORCH_DEFAULT: 14.0, 0: 12.0}))
        self.assertEqual((entry['chosen_index'], entry['chosen_us']), (0, 12.0))
        self.assertEqual(entry['burst_chosen_index'], LT.TORCH_DEFAULT)

    def test_sustained_settings(self):
        settings = LT.sustained_settings()
        self.assertEqual(settings['heat_seconds'], 0.3)
        self.assertEqual(settings['rounds'], 7)
        self.assertEqual(settings['between_seconds'], LT.BETWEEN_ROUNDS_SECONDS)
        self.assertEqual(settings['graph_target_us'], 5000.0)
        self.assertEqual((settings['heater_size'], settings['heater_gemms']), (2048, LT.HEATER_GEMMS))


# --------------------------------------------------------------------------------------------------
# GPU primitives with fakes
# --------------------------------------------------------------------------------------------------

class SustainedTimingFakeTest(unittest.TestCase):
    def test_time_sustained_order(self):
        gpu = FakeGpu()
        x, w, bias = REAL_RANDOM_PROBLEM(SHAPE, 'cpu', 0)

        def default_call():
            return F.linear(x, w, bias)

        calls = {LT.TORCH_DEFAULT: default_call}
        for algo in (0, 1, 2):
            calls[algo] = lambda algo=algo: gpu.lt_linear(x, w, bias, algo)
        estimates = {LT.TORCH_DEFAULT: 10.0, 0: 9.0, 1: 9.5, 2: 12.0}
        heater = FakeHeater(gpu.log)
        gpu.log.clear()
        sampler = FakeSampler()
        with gpu.active():
            results = LT.time_sustained(calls, estimates, heater, sampler)
        keys = [LT.TORCH_DEFAULT, 0, 1, 2]
        self.assertEqual(gpu.log, expected_sustained_log(keys, estimates))
        self.assertEqual(sampler.count, 4 * LT.SUSTAINED_ROUNDS)
        self.assertEqual(list(results), keys)
        for key in keys:
            with self.subTest(key=key):
                result = results[key]
                self.assertEqual(result['calls'], LT.calls_per_graph(estimates[key]))
                self.assertEqual(len(result['round_us']), 7)
                self.assertAlmostEqual(result['median_us'], SUSTAINED_US[key] * median_factor())
                self.assertAlmostEqual(max(result['round_us']), SUSTAINED_US[key] * 3.0)
        self.assertAlmostEqual(heater.seconds, LT.HEAT_SECONDS + 6 * LT.BETWEEN_ROUNDS_SECONDS)

    def test_heater_heat_loops_until_the_time_is_up(self):
        heater = object.__new__(LT.Heater)
        heater.graph = mock.Mock()
        heater.device = torch.device('cuda', 0)
        heater.replays = 0
        heater.seconds = 0.0
        clock = iter([0.0, 0.1, 0.2, 0.35, 10.0, 10.0])
        with (mock.patch.object(torch.cuda, 'synchronize') as sync,
              mock.patch.object(LT.time, 'perf_counter', side_effect=lambda: next(clock))):
            heater.heat(0.3)
            self.assertEqual(heater.graph.replay.call_count, 3)
            self.assertAlmostEqual(heater.seconds, 0.35)
            heater.heat(0.0)  # at least one replay
        self.assertEqual(heater.graph.replay.call_count, 4)
        self.assertEqual(heater.replays, 4)
        self.assertEqual(sync.call_count, 4)

    def test_gpu_sampler(self):
        with mock.patch.object(torch.cuda, '_get_pynvml_handler', side_effect=ModuleNotFoundError('no pynvml'),
                               create=True):
            sampler = LT.GpuSampler('cuda:0')
        self.assertIsNone(sampler.handle)
        sampler.sample()
        self.assertEqual(sampler.summary(), dict(sm_clock_mhz=None, power_w=None, telemetry_samples=0))

        readings = iter([(1100, 72000), (1200, 70000)])
        current = {}

        def clock_info(handle, kind):
            current['value'] = next(readings)
            return current['value'][0]

        nvml = types.SimpleNamespace(NVML_CLOCK_SM=1, nvmlDeviceGetClockInfo=clock_info,
                                     nvmlDeviceGetPowerUsage=lambda handle: current['value'][1])
        sampler.handle = 'handle'
        sampler.nvml = nvml
        sampler.sample()
        sampler.sample()
        self.assertEqual(sampler.summary(), dict(sm_clock_mhz=1150.0, power_w=71.0, telemetry_samples=2))
        sampler.sample()  # the readings are used up: an NVML error stops the sampling silently
        self.assertIsNone(sampler.handle)
        sampler.sample()
        self.assertEqual(sampler.summary()['telemetry_samples'], 2)


# --------------------------------------------------------------------------------------------------
# lt_autotune / gelu_autotune / tune_shapes with fake GPU primitives
# --------------------------------------------------------------------------------------------------

class AutotuneModeFakeTest(unittest.TestCase):
    def setUp(self):
        isolate_choice_table(self)
        LT.clear_choices()

    def tearDown(self):
        LT.clear_choices()

    def test_burst_is_the_original_tuning(self):
        gpu = FakeGpu()
        with gpu.active():
            entry = LT.lt_autotune(SHAPE, device='cuda:0', tune_mode='burst')
        self.assertEqual(gpu.log, [])  # no heater, no sustained graphs
        self.assertEqual(gpu.timed, [LT.TORCH_DEFAULT, 0, 1, 2])
        self.assertEqual(entry['tune_mode'], 'burst')
        self.assertEqual(entry['default_us'], 10.0)
        self.assertEqual((entry['chosen_index'], entry['chosen_us']), (0, 9.0))
        self.assertEqual(entry['speedup'], 10.0 / 9.0)
        self.assertEqual(entry['candidate_count'], 4)
        self.assertFalse(entry['candidates'][3]['ok'])
        self.assertEqual([row.get('median_us') for row in entry['candidates']], [9.0, 9.5, 12.0, None])
        for field in ('burst_default_us', 'burst_chosen_index', 'sustained', 'default_round_us'):
            self.assertNotIn(field, entry)
        for row in entry['candidates']:
            self.assertNotIn('burst_us', row)
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'burst'), 0)
        self.assertIsNone(LT.choice_for('cuda:0', SHAPE, 'sustained'))
        self.assertIs(LT._ENTRIES[LT.shape_key('cuda:0', SHAPE, 'burst')], entry)
        # No mode given: the active one ('burst').
        LT.clear_choices()
        with gpu.active():
            entry = LT.lt_autotune(SHAPE, device='cuda:0')
        self.assertEqual(entry['tune_mode'], 'burst')
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'burst'), 0)

    def test_sustained_retimes_and_keeps_the_caches_apart(self):
        gpu = FakeGpu()
        with gpu.active():
            sustained = LT.lt_autotune(SHAPE, device='cuda:0', tune_mode='sustained')
        keys = [LT.TORCH_DEFAULT, 0, 1, 2]
        # The burst timing first (same as 'burst'), then a heater and the sustained rounds.
        self.assertEqual(gpu.timed, keys)
        self.assertEqual(gpu.log, [('heater',)] + expected_sustained_log(keys, BURST_US))
        self.assertEqual(sustained['tune_mode'], 'sustained')
        self.assertEqual((sustained['burst_chosen_index'], sustained['burst_chosen_us']), (0, 9.0))
        self.assertEqual(sustained['burst_default_us'], 10.0)
        self.assertEqual(sustained['chosen_index'], 1)
        self.assertAlmostEqual(sustained['chosen_us'], 8.0 * median_factor())
        self.assertAlmostEqual(sustained['default_us'], 10.0 * median_factor())
        rows = sustained['candidates']
        self.assertEqual([row.get('burst_us') for row in rows], [9.0, 9.5, 12.0, None])
        self.assertEqual(rows[1]['sustained_calls'], LT.calls_per_graph(9.5))
        self.assertEqual(sustained['default_sustained_calls'], LT.calls_per_graph(10.0))
        info = sustained['sustained']
        self.assertEqual(info['rounds'], 7)
        self.assertEqual(info['heat_seconds'], 0.3)
        self.assertEqual((info['sm_clock_mhz'], info['power_w']), (1110.0, 72.0))
        self.assertEqual(info['telemetry_samples'], 4 * 7)
        self.assertIn('seconds', info)
        json.dumps(sustained)  # JSON-ready
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'sustained'), 1)
        self.assertIsNone(LT.choice_for('cuda:0', SHAPE, 'burst'))

        # Then a burst tuning of the same shape: its own entry; the sustained choice stays.
        gpu = FakeGpu()
        with gpu.active():
            burst = LT.lt_autotune(SHAPE, device='cuda:0', tune_mode='burst')
        self.assertEqual(burst['chosen_index'], 0)
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'burst'), 0)
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'sustained'), 1)
        self.assertIs(LT._ENTRIES[LT.shape_key('cuda:0', SHAPE, 'sustained')], sustained)
        self.assertIs(LT._ENTRIES[LT.shape_key('cuda:0', SHAPE, 'burst')], burst)

    def test_sustained_reuses_a_given_heater(self):
        gpu = FakeGpu()
        heater = FakeHeater(gpu.log)
        with gpu.active():
            LT.lt_autotune(SHAPE, device='cuda:0', tune_mode='sustained', heater=heater)
        self.assertEqual(len(gpu.events('heater')), 1)  # only the one made here
        self.assertAlmostEqual(heater.seconds, LT.HEAT_SECONDS + 6 * LT.BETWEEN_ROUNDS_SECONDS)

    def test_gelu_autotune_follows_the_mode(self):
        gpu = FakeGpu()
        name = LT.shape_name(GELU_SHAPE._asdict())
        gate = dict(exact=True, reason=None, exact_candidates={name: [0, 1, 2]})
        with gpu.active():
            entry = LT.gelu_autotune(GELU_SHAPE, gate, device='cuda:0', tune_mode='sustained')
        twin_key = LT.shape_key('cuda:0', LT.bias_twin(GELU_SHAPE), 'sustained')
        twin = LT._ENTRIES[twin_key]
        self.assertEqual(twin['tune_mode'], 'sustained')
        self.assertEqual(twin['chosen_index'], 1)
        self.assertEqual(entry['tune_mode'], 'sustained')
        self.assertEqual(entry['bias_choice'], 1)
        self.assertEqual(entry['chosen_index'], 1)
        self.assertEqual(entry['burst_chosen_index'], 0)
        self.assertEqual(LT.choice_for('cuda:0', GELU_SHAPE, 'sustained'), 1)
        self.assertIsNone(LT.choice_for('cuda:0', GELU_SHAPE, 'burst'))
        self.assertIsNone(LT.choice_for('cuda:0', LT.bias_twin(GELU_SHAPE), 'burst'))
        # Two sustained timings (twin, then GELU), each with its own heater (none was given).
        self.assertEqual(len(gpu.events('heater')), 2)
        self.assertEqual(len(gpu.events('capture')), 8)
        # Every capture ran with 'sustained' active (the default path's `linear` reads the twin's choice).
        self.assertEqual(set(gpu.capture_modes), {'sustained'})
        self.assertEqual(gpu.epilogues[2], LT.EPILOGUE_GELU_BIAS)
        self.assertEqual(LT.active_tune_mode(), 'burst')

    def test_tune_shapes_per_mode(self):
        shape2 = LT.GemmShape(32, 16, 64, False)
        extension = types.SimpleNamespace(compute_type='CUBLAS_COMPUTE_32F', cublaslt_version=120000,
                                          aligned_copies=lambda: 0)
        others = [mock.patch.object(LT, 'load_extension', return_value=extension),
                  mock.patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False),
                  mock.patch.object(torch.cuda, 'get_device_name', return_value='fake L4')]
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            for patch in others:
                stack.enter_context(patch)
            gpu = FakeGpu()
            with gpu.active():
                report = LT.tune_shapes([SHAPE, SHAPE, shape2], device='cuda:0', tune_mode='sustained',
                                        report_path=Path(directory) / 'sustained.json')
            self.assertEqual(len(gpu.events('heater')), 1)  # one heater for all shapes
            self.assertEqual(report['tune_mode'], 'sustained')
            self.assertEqual(report['sustained']['rounds'], 7)
            self.assertAlmostEqual(report['sustained']['heater_seconds'],
                                   2 * (LT.HEAT_SECONDS + 6 * LT.BETWEEN_ROUNDS_SECONDS))
            self.assertEqual([row['calls'] for row in report['shapes']], [2, 1])
            self.assertEqual([row['tune_mode'] for row in report['shapes']], ['sustained', 'sustained'])
            written = json.loads((Path(directory) / 'sustained.json').read_text())
            self.assertEqual(written['tune_mode'], 'sustained')
            summary = LT.summarize_report(report)
            self.assertEqual(summary['tune_mode'], 'sustained')
            item = summary['chosen'][LT.shape_name(SHAPE._asdict())]
            self.assertEqual((item['index'], item['burst_index']), (1, 0))
            self.assertEqual((item['sm_clock_mhz'], item['power_w']), (1110.0, 72.0))

            # Again in 'sustained': every entry is reused (no heater, no timing).
            gpu = FakeGpu()
            with gpu.active():
                again = LT.tune_shapes([SHAPE, shape2], device='cuda:0', tune_mode='sustained',
                                       report_path=Path(directory) / 'again.json')
            self.assertEqual(gpu.log, [])
            self.assertEqual(gpu.timed, [])
            self.assertEqual(again['sustained']['heater_seconds'], 0.0)

            # 'burst' tunes its own entries, without a heater, and leaves the sustained choices alone.
            gpu = FakeGpu()
            with gpu.active():
                burst = LT.tune_shapes([SHAPE, shape2], device='cuda:0', tune_mode='burst',
                                       report_path=Path(directory) / 'burst.json')
            self.assertEqual(gpu.log, [])
            self.assertEqual(len(gpu.timed), 8)
            self.assertEqual(burst['tune_mode'], 'burst')
            self.assertIsNone(burst['sustained'])
            summary = LT.summarize_report(burst)
            self.assertEqual(summary['tune_mode'], 'burst')
            self.assertNotIn('burst_index', summary['chosen'][LT.shape_name(SHAPE._asdict())])
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'burst'), 0)
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'sustained'), 1)
        # An old report without tune_mode summarizes as 'burst'.
        old = dict(shapes=[], weighted=dict(default_us=1.0, chosen_us=1.0, speedup=1.0))
        self.assertEqual(LT.summarize_report(old)['tune_mode'], 'burst')


# --------------------------------------------------------------------------------------------------
# Planner, profile_request, benchmark registry
# --------------------------------------------------------------------------------------------------

class PlannerOptionTest(unittest.TestCase):
    def test_option_checks(self):
        plain = WholeSearchCUDAGraph(None, layout='late')
        self.assertEqual(plain.lt_tune_mode, 'burst')
        runner = WholeSearchCUDAGraph(None, layout='late', **B.RUNNER_OPTIONS[WC4_PW])
        self.assertEqual(runner.lt_tune_mode, 'sustained')
        self.assertEqual(runner.gemm_impl, 'cublaslt')
        with self.assertRaisesRegex(ValueError, "lt_tune_mode='sustained' needs gemm_impl='cublaslt'"):
            WholeSearchCUDAGraph(None, layout='late', lt_tune_mode='sustained')
        with self.assertRaisesRegex(ValueError, 'tune_mode must be one of'):
            WholeSearchCUDAGraph(None, layout='late', lt_tune_mode='hot', **B.RUNNER_OPTIONS[BASE])
        CP.check_lt_tune_mode_options('burst', 'torch')
        CP.check_lt_tune_mode_options('sustained', 'cublaslt')

    def test_build_runs_inside_the_runner_mode(self):
        seen = []

        def fake_build_runner(self, device):
            seen.append((self.lt_tune_mode, LT.active_tune_mode(), device))

        burst = WholeSearchCUDAGraph(None, layout='late', **B.RUNNER_OPTIONS[BASE])
        sustained = WholeSearchCUDAGraph(None, layout='late', **B.RUNNER_OPTIONS[PW])
        with mock.patch.object(WholeSearchCUDAGraph, '_build_runner', fake_build_runner):
            sustained._build('cuda:0')
            self.assertEqual(LT.active_tune_mode(), 'burst')
            # A burst runner built while another mode is active still uses 'burst'.
            with LT.using_tune_mode('sustained'):
                burst._build('cuda:0')
            self.assertEqual(LT.active_tune_mode(), 'burst')
        self.assertEqual(seen, [('sustained', 'sustained', 'cuda:0'), ('burst', 'burst', 'cuda:0')])

    def test_build_restores_the_mode_after_an_error(self):
        runner = WholeSearchCUDAGraph(None, layout='late', **B.RUNNER_OPTIONS[PW])
        with mock.patch.object(WholeSearchCUDAGraph, '_build_runner', side_effect=RuntimeError('boom')):
            with self.assertRaisesRegex(RuntimeError, 'boom'):
                runner._build('cuda:0')
        self.assertEqual(LT.active_tune_mode(), 'burst')

    def test_concurrent_runner_passes_the_mode(self):
        options = dict(B.RUNNER_OPTIONS[WC4_PW])
        runner = ConcurrentRunner(None, parts=2, batch_size=8, layout='late', **options)
        self.assertEqual(runner.runner_options['lt_tune_mode'], 'sustained')
        for part in runner.runners:
            self.assertEqual(part.lt_tune_mode, 'sustained')
            self.assertTrue(part.private_streams)


class TuneGemmsModeTest(unittest.TestCase):
    """_tune_gemms (tune_shapes mocked) passes the runner's tune mode."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def test_tune_gemms_passes_the_mode(self):
        plan = O.tree_plan('late', 'cpu', batch_size=1)
        tables = FR.get_conditioning_tables(self.model, plan)
        for name, mode in ((BASE, 'burst'), (PW, 'sustained')):
            report = dict(shapes=[], weighted=dict(default_us=1.0, chosen_us=1.0, speedup=1.0),
                          path='/tmp/fake.json', tune_seconds=0.0, compute_type='CUBLAS_COMPUTE_32F', tune_mode=mode)
            runner = WholeSearchCUDAGraph(self.model, layout='late', **B.RUNNER_OPTIONS[name])
            with self.subTest(name=name):
                with (mock.patch.object(LT, 'check_strict_fp32'),
                      mock.patch.object(LT, 'tune_shapes', return_value=report) as tune,
                      contextlib.redirect_stdout(io.StringIO()) as out):
                    summary = runner._tune_gemms(torch.device('cpu'), plan, tables)
                self.assertEqual(tune.call_args.kwargs['tune_mode'], mode)
                self.assertEqual(LT.count_shapes(tune.call_args.args[0]), LT.ROUND_SHAPES)
                self.assertEqual(summary['tune_mode'], mode)
                self.assertIn(f'({mode} timing)', out.getvalue())


class ProfileRequestModeTest(unittest.TestCase):
    def test_stage_profile_runs_in_the_config_mode(self):
        seen = []

        def fake_in_mode(args, model, name):
            seen.append((name, LT.active_tune_mode()))
            return {'name': name}

        with mock.patch.object(P, 'profile_round_stages_in_mode', side_effect=fake_in_mode):
            self.assertEqual(P.profile_round_stages(None, None, WC4_PW), {'name': WC4_PW})
            P.profile_round_stages(None, None, WC4)
            P.profile_round_stages(None, None, 'optimized_tree_cuda')
        self.assertEqual(seen, [(WC4_PW, 'sustained'), (WC4, 'burst'), ('optimized_tree_cuda', 'burst')])
        self.assertEqual(LT.active_tune_mode(), 'burst')


class RegistryTest(unittest.TestCase):
    def test_t07_table_and_options(self):
        self.assertEqual(B.T07_CONFIGS, EXPECTED_T07)
        for name, base in EXPECTED_T07.items():
            with self.subTest(name=name):
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name][0], 'cuda_whole_graph')
                expected = dict(B.RUNNER_OPTIONS[base])
                expected['lt_tune_mode'] = 'sustained'
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)
                self.assertNotIn('lt_tune_mode', B.RUNNER_OPTIONS[base])  # the base config is unchanged
                self.assertEqual(B.RUNNER_OPTIONS[name]['gemm_impl'], 'cublaslt')
                self.assertNotIn(name, B.DEFAULT_CUDA_CONFIGS)
                self.assertEqual(B.concurrent_parts(name), 0)
                self.assertEqual(B.config_layout(name), 'late')
                self.assertEqual(B.single_request_twin(name), name)
                self.assertEqual(T.check_layout(name), 'late')
                self.assertIn(name, T.sweep_choices())
                self.assertEqual(P.config_kind(name), 'cuda_whole_graph')
        self.assertEqual(B.RUNNER_OPTIONS[WC4_PW]['wide_chunk_roots'], 4)
        self.assertTrue(B.uses_graph_encoder(ENC_WC4_PW))
        self.assertFalse(B.uses_graph_encoder(WC4_PW))
        self.assertEqual(B.RUNNER_OPTIONS[ENC_WC4_PW]['attn_impl'], 'triton_split')
        self.assertTrue(B.RUNNER_OPTIONS[ENC_WC4_PW]['lt_nocopy'])
        # No other config sets a tune mode.
        for name, options in B.RUNNER_OPTIONS.items():
            if name not in EXPECTED_T07:
                self.assertNotIn('lt_tune_mode', options, name)


    def test_get_runner_builds_sustained_runners(self):
        model = fake_cuda_model()
        for name, base in EXPECTED_T07.items():
            with self.subTest(name=name):
                with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
                    runner = B.get_batch_runner(model, name, 8)
                    base_runner = B.get_batch_runner(model, base, 8)
                    single = B.get_runner(model, name, 1)
                self.assertIsInstance(runner, WholeSearchCUDAGraph)
                self.assertEqual(runner.lt_tune_mode, 'sustained')
                self.assertEqual(single.lt_tune_mode, 'sustained')
                self.assertEqual(base_runner.lt_tune_mode, 'burst')
                self.assertEqual(runner.batch_size, 8)
                self.assertEqual(runner.layout, 'late')
                self.assertEqual(runner.wide_chunk_roots, base_runner.wide_chunk_roots)
                self.assertEqual(runner.graph_encoder, base_runner.graph_encoder)
                self.assertEqual(runner.attn_impl, base_runner.attn_impl)
                self.assertEqual(runner.lt_nocopy, base_runner.lt_nocopy)


# --------------------------------------------------------------------------------------------------
# GPU (CUDA and LEWM_CANDIDATE_TESTS=1)
# --------------------------------------------------------------------------------------------------

# Real-model GEMMs of the batched runners: to_qkv of a 4-root depth-4 merged group (1680 rows, no bias), the MLP
# up-projection at R = 8 without chunking (3360 rows) and to_out of a 4-root group (K = 1024).
GPU_SHAPES = (
    LT.GemmShape(1680, 3072, 192, False),
    LT.GemmShape(3360, 2048, 192, True),
    LT.GemmShape(1680, 192, 1024, True),
)


@unittest.skipUnless(GPU_TESTS, 'needs CUDA and LEWM_CANDIDATE_TESTS=1')
class TuneModeCudaTest(unittest.TestCase):
    """T07 on CUDA: both tune modes on three real shapes, and the _wc4_pw runner at R = 8 vs _wc4."""

    @classmethod
    def setUpClass(cls):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cls.model = M.load_model('cuda')
        LT.ensure_workspace()
        LT.clear_choices()

    @classmethod
    def tearDownClass(cls):
        LT.clear_choices()

    def check_choice(self, shape, index, device):
        """The chosen algorithm (or F.linear) against F.linear on a fresh problem, with lt_autotune's tolerance."""
        if index == LT.TORCH_DEFAULT:
            return 0.0
        x, w, bias = LT.random_problem(shape, device, seed=71)
        reference = F.linear(x, w, bias)
        tolerance = LT.TOLERANCE * max(1.0, float(reference.abs().max()))
        out = LT.lt_linear(x, w, bias, index)
        torch.cuda.synchronize(device)
        diff = float((out - reference).abs().max())
        self.assertLessEqual(diff, tolerance, f'{shape} algorithm {index}')
        return diff

    @torch.inference_mode()
    def test_three_shapes_in_both_modes(self):
        device = torch.device('cuda', torch.cuda.current_device())
        heater = LT.Heater(device)
        for shape in GPU_SHAPES:
            with self.subTest(shape=shape):
                # from_table=False: this test times both modes even when a choice table is active (T08).
                burst = LT.lt_autotune(shape, device=device, tune_mode='burst', from_table=False)
                sustained = LT.lt_autotune(shape, device=device, tune_mode='sustained', heater=heater,
                                           from_table=False)
                info = sustained['sustained']
                clock = info['sm_clock_mhz']
                power = info['power_w']
                clock_text = 'n/a' if clock is None else f'{clock:.0f} MHz'
                power_text = 'n/a' if power is None else f'{power:.1f} W'
                print(f"\n[t07] {LT.shape_name(shape._asdict())}: {burst['candidate_count']} candidates", flush=True)
                print(f"  burst:     F.linear {burst['default_us']:.2f} us, chosen {burst['chosen_index']} "
                      f"{burst['chosen_us']:.2f} us (speedup {burst['speedup']:.3f})", flush=True)
                print(f"  sustained: F.linear {sustained['default_us']:.2f} us, chosen {sustained['chosen_index']} "
                      f"{sustained['chosen_us']:.2f} us (speedup {sustained['speedup']:.3f}); its burst pass chose "
                      f"{sustained['burst_chosen_index']}; SM clock {clock_text}, power {power_text}, "
                      f"{info['seconds']:.1f} s", flush=True)
                self.assertEqual(burst['tune_mode'], 'burst')
                self.assertEqual(sustained['tune_mode'], 'sustained')
                self.assertEqual(LT.choice_for(device, shape, 'burst'), burst['chosen_index'])
                self.assertEqual(LT.choice_for(device, shape, 'sustained'), sustained['chosen_index'])
                burst_diff = self.check_choice(shape, burst['chosen_index'], device)
                sustained_diff = self.check_choice(shape, sustained['chosen_index'], device)
                print(f'  max abs diff vs F.linear: burst {burst_diff:.3e}, sustained {sustained_diff:.3e}',
                      flush=True)
                # Every timed candidate: 7 rounds, the calls-per-graph rule, the median of the rounds.
                self.assertEqual(len(sustained['default_round_us']), LT.SUSTAINED_ROUNDS)
                for row in sustained['candidates']:
                    if row.get('median_us') is None:
                        continue
                    self.assertTrue(row['ok'])
                    self.assertEqual(len(row['sustained_round_us']), LT.SUSTAINED_ROUNDS)
                    self.assertEqual(row['sustained_calls'], LT.calls_per_graph(row['burst_us']))
                    self.assertGreaterEqual(row['sustained_calls'], LT.GRAPH_CALLS)
                    rounds = sorted(row['sustained_round_us'])
                    self.assertAlmostEqual(row['median_us'], rounds[len(rounds) // 2])
        print(f'[t07] heater: {heater.replays} replays, {heater.seconds:.1f} s', flush=True)

    def test_wc4_pw_runner_at_r8(self):
        model = self.model
        device = next(model.parameters()).device
        r = 8
        _, pixels, goals, seeds = B.batch_inputs(12, 47, r)
        with (torch._dynamo.config.patch(recompile_limit=B.BATCH_SWEEP_RECOMPILE_LIMIT),
              mock.patch.dict(B._RUNNER_CACHE, {})):
            burst_runner = B.get_batch_runner(model, WC4, r)
            burst_out = burst_runner.request(pixels, goals, seeds)
            pw_runner = B.get_batch_runner(model, WC4_PW, r)
            pw_out = pw_runner.request(pixels, goals, seeds)
            # The burst runner's graph is unchanged by the second build.
            burst_again = burst_runner.request(pixels, goals, seeds)
        burst_report = burst_runner.lt_report
        pw_report = pw_runner.lt_report
        self.assertEqual(burst_report['tune_mode'], 'burst')
        self.assertEqual(pw_report['tune_mode'], 'sustained')
        differ = 0
        for name, item in pw_report['chosen'].items():
            burst_item = burst_report['chosen'].get(name)
            burst_index = None if burst_item is None else burst_item['index']
            if burst_index != item['index']:
                differ += 1
            print(f"[t07] {name}: burst runner {burst_index}, sustained runner {item['index']} "
                  f"(its burst pass {item.get('burst_index')}), {item['chosen_us']:.2f} us, "
                  f"clock {item.get('sm_clock_mhz')}, power {item.get('power_w')}", flush=True)
        print(f"[t07] {differ} of {len(pw_report['chosen'])} shapes chose differently; per round: burst "
              f"{burst_report['weighted']['chosen_us']:.1f} us, sustained {pw_report['weighted']['chosen_us']:.1f} us "
              f"(each timed in its own mode)", flush=True)
        # Both runners' choices live side by side: the sustained build did not overwrite the burst choices.
        for row_name, item in burst_report['chosen'].items():
            shape = shape_of(row_name)
            self.assertEqual(LT.choice_for(device, shape, 'burst'), item['index'], row_name)
        for row_name, item in pw_report['chosen'].items():
            shape = shape_of(row_name)
            self.assertEqual(LT.choice_for(device, shape, 'sustained'), item['index'], row_name)
        for key in CP.OUTPUT_KEYS:
            self.assertTrue(torch.equal(burst_out[key], burst_again[key]), key)
        diff = float((pw_out['actions'] - burst_out['actions']).abs().max())
        cost_diff = float((pw_out['cost'] - burst_out['cost']).abs().max())
        print(f'[t07] R={r}: {WC4_PW} vs {WC4} all roots: actions max abs diff {diff:.3e}, cost {cost_diff:.3e}',
              flush=True)
        self.assertEqual(tuple(pw_out['actions'].shape), (r, M.HORIZON, M.ACTION_DIM))
        self.assertLessEqual(diff, 1e-5)


def shape_of(row_name):
    """GemmShape of a summarize_report name like 'M1680_N3072_K192_nobias' (or '..._bias_gelu')."""
    parts = row_name.split('_')
    m = int(parts[0][1:])
    n = int(parts[1][1:])
    k = int(parts[2][1:])
    has_bias = parts[3] == 'bias'
    gelu = len(parts) > 4 and parts[4] == 'gelu'
    return LT.GemmShape(m, n, k, has_bias, gelu)


if __name__ == '__main__':
    unittest.main()
