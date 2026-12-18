"""T24 tests: a persisting-L2 budget that applies only up to a batch size (l2_persist0_max_r) on T19. CPU only.

T23's _p27 is 1.05x at R = 1 but 0.96x at R = 8. '_p27r1' = T19 + l2_persist0=27 + l2_persist0_max_r=1, and
'_p18r4' = T19 + l2_persist0=18 + l2_persist0_max_r=4. The L2 extension is test_t23_merge's fake.
  - the T24 configs, and the budget of each (config, R) for R = 1-16;
  - a runner built above its max R has no budget; at R = 1 it packs, sets and releases the budget;
  - throughput.py, evaluate.py, the batch sweep and profile_request.py pass the request's R, so interleaved configs
    set and reset the limit per request.

Run: cd lewm && python -m unittest test_t24_rbudget -v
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
import l2_policy as L2P
import lt_gemm as LT
import model as M
import narrow_gemm as NG
import profile_request as P
import throughput as T
from cuda_planner import WholeSearchCUDAGraph
from test_eval_batched import run_main, synthetic_data
from test_t19_merge import Stop, fake_cuda_model, fake_summary, fake_tune_report
from test_t23_merge import DEVICE, MIB, NORMAL_LIMIT, FakeL2Extension, L2Log, ModeFakes, ModeRunner, ModeWorld, fake_l2

T19 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa'
P27R1 = T19 + '_p27r1'
P18R4 = T19 + '_p18r4'
P27 = T19 + '_p27'   # T23: the same budget at every R
# config name -> (base config, extra options, dropped options)
EXPECTED_T24 = {
    P27R1: (T19, dict(l2_persist0=27, l2_persist0_max_r=1), ()),
    P18R4: (T19, dict(l2_persist0=18, l2_persist0_max_r=4), ()),
}
BATCH_SIZES = (1, 2, 4, 8, 16)
# config -> its budget in MiB at R = 1, 2, 4, 8, 16
EXPECTED_BUDGETS = {
    P27R1: (27, 0, 0, 0, 0),
    P18R4: (18, 18, 18, 0, 0),
    P27: (27, 27, 27, 27, 27),
    T19: (0, 0, 0, 0, 0),
}
CUT = ('cublaslt', 'cutlass')


def expected_mode(name, r):
    """(mode, limit) the device must be in for a request of config `name` at batch size r."""
    budget = L2P.config_budget_at(name, B.RUNNER_OPTIONS, r)
    if budget > 0:
        return L2P.budget_mode(budget), budget * MIB
    return L2P.MODE_NORMAL, NORMAL_LIMIT


class RLog(L2Log):
    """test_t23_merge's L2Log + one event list: ('switch', config, R) from the spied apply_l2_policy and
    ('request', config, R) from every planner request, in the order they happened."""

    def __init__(self, fake):
        super().__init__(fake)
        self.events = []

    def note(self, name, r):
        super().note(name, r)
        self.events.append(('request', name, r))

    def switch(self, name, r):
        self.events.append(('switch', name, r))


@contextlib.contextmanager
def spied_switch(log):
    """benchmark.apply_l2_policy wrapped: each call is noted in `log` (with the R it got), then the real switch runs."""
    real_apply = B.apply_l2_policy

    def spy(name, device, batch_size=None):
        log.switch(name, batch_size)
        return real_apply(name, device, batch_size)

    with mock.patch.object(B, 'apply_l2_policy', side_effect=spy):
        yield


class RModeRunner(ModeRunner):
    """test_t23_merge's ModeRunner, with the budget the real runner has at this R (0 above l2_persist0_max_r)."""

    def __init__(self, name, r, log):
        super().__init__(name, r, log)
        self.l2_persist0 = L2P.config_budget_at(name, B.RUNNER_OPTIONS, r)
        self.l2_report = None
        if self.l2_persist0 > 0:
            self.l2_report = dict(budget_mb=self.l2_persist0, batch_size=r)


class RModeWorld(ModeWorld):
    """test_t23_merge's ModeWorld with RModeRunners (batched ones and the R = 1 ones of benchmark.run)."""

    def get_batch_runner(self, model, name, r):
        key = (name, r)
        if key not in self.batched:
            self.batched[key] = RModeRunner(name, r, self.log)
        return self.batched[key]

    def get_runner(self, model, name, batch_size=1):
        key = (name, batch_size)
        if key not in self.single:
            self.single[key] = RModeRunner(name, batch_size, self.log)
        return self.single[key]


class RLogChecks:
    """Assertions shared by the caller tests (mixed into their TestCase)."""

    def check_log(self, log):
        """Every request saw the mode and limit of its (config, R); every mode switch reset the persisting lines.
        Returns the number of mode switches."""
        self.assertTrue(log.entries)
        previous = None
        switches = 0
        for name, r, mode, limit, resets in log.entries:
            want_mode, want_limit = expected_mode(name, r)
            with self.subTest(name=name, r=r):
                self.assertEqual(mode, want_mode)
                self.assertEqual(limit, want_limit)
            if previous is not None and previous[2] != mode:
                switches += 1
                self.assertGreater(resets, previous[4], f'no persisting-line reset between {previous[0]} and {name}')
            previous = (name, r, mode, limit, resets)
        return switches

    def check_switch_before_request(self, log):
        """The switch always got an int R, and every request ran after a switch for its own config and R."""
        last = None
        requests = 0
        for kind, name, r in log.events:
            if kind == 'switch':
                self.assertIsInstance(r, int, f'{name}: the switch got no batch size')
                last = (name, r)
                continue
            requests += 1
            self.assertEqual(last, (name, r), f'request {name} at R={r} after the switch {last}')
        self.assertGreater(requests, 0)

    def modes_of(self, log, name, r):
        """The set of modes the requests of (name, r) saw."""
        modes = set()
        for entry in log.entries:
            if entry[0] == name and entry[1] == r:
                modes.add(entry[2])
        return modes


# --------------------------------------------------------------------------------------------------
# Registry and runner options
# --------------------------------------------------------------------------------------------------

class T24ConfigTest(unittest.TestCase):
    def test_table(self):
        self.assertEqual(B.T24_BASE, T19)
        self.assertEqual(B.T23_BASE, T19)
        self.assertEqual(B.T24_CONFIGS, EXPECTED_T24)
        for name, (base, extra, dropped) in EXPECTED_T24.items():
            with self.subTest(name=name):
                self.assertEqual(dropped, ())
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                self.assertEqual(B.RUNNER_OPTIONS[name], dict(B.RUNNER_OPTIONS[base], **extra))
                self.assertNotIn(name, B.T23_CONFIGS)

    def test_budgets_are_t23s(self):
        """The budgets are T23's (the L39 option values); only the batch-size limit is new."""
        self.assertEqual(B.RUNNER_OPTIONS[P27R1], dict(B.RUNNER_OPTIONS[P27], l2_persist0_max_r=1))
        self.assertEqual(B.RUNNER_OPTIONS[P18R4], dict(B.RUNNER_OPTIONS[T19 + '_p18'], l2_persist0_max_r=4))

    def test_options_written_out(self):
        t19 = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True, wide_chunk_roots=4, wide_chunk_min_depth=3, gemm_backends=CUT, graph_encoder=True,
                   d0_shortcut=True, flat_mod_gather=True, kv_slots=True, splitk_fuse='lt', narrow_gemm='simt',
                   fuse_partials=True, side_norm=True, d2_three_part=True, narrow_rows=192, encoder_fast=True,
                   merged_stream=True, narrow_async=True, window_ahead=True)
        self.assertEqual(B.RUNNER_OPTIONS[T19], t19)  # the base is unchanged
        self.assertEqual(B.RUNNER_OPTIONS[P27R1], dict(t19, l2_persist0=27, l2_persist0_max_r=1))
        self.assertEqual(B.RUNNER_OPTIONS[P18R4], dict(t19, l2_persist0=18, l2_persist0_max_r=4))
        for name in EXPECTED_T24:
            options = B.RUNNER_OPTIONS[name]
            self.assertNotIn('choice_overrides', options)
            self.assertNotIn('l2_persist0_window', options)
            self.assertNotIn('l2_persist', options)
            self.assertNotIn('private_streams', options)

    def test_only_t24_sets_a_max_r(self):
        """Every other config has l2_persist0_max_r 0, so its switch does not depend on R (today's behaviour). The T26
        configs (T24 + l2_discard) and the T27 configs (T24 + chunking from depth 4) keep their T24 base's limit, and so
        do the T28, T29, T30 and T31 configs (on T27's _cd4: their base's base is the T24 config)."""
        on_t24 = dict(B.T26_CONFIGS)
        on_t24.update(B.T27_CONFIGS)
        for name, (base, extra, dropped) in B.T28_CONFIGS.items():
            on_t24[name] = (B.T27_CONFIGS[base][0], extra, dropped)
        for name, (base, extra, dropped) in B.T29_CONFIGS.items():
            on_t24[name] = (B.T27_CONFIGS[base][0], extra, dropped)
        for name, (base, extra, dropped) in B.T30_CONFIGS.items():
            on_t24[name] = (B.T27_CONFIGS[base][0], extra, dropped)
        for name, (base, extra, dropped) in B.T31_CONFIGS.items():
            on_t24[name] = (B.T27_CONFIGS[base][0], extra, dropped)
        for name, options in B.RUNNER_OPTIONS.items():
            if name in EXPECTED_T24:
                self.assertGreater(L2P.config_max_r(name, B.RUNNER_OPTIONS), 0)
                continue
            if name in on_t24:
                base = on_t24[name][0]
                self.assertIn(base, EXPECTED_T24)
                self.assertEqual(L2P.config_max_r(name, B.RUNNER_OPTIONS), L2P.config_max_r(base, B.RUNNER_OPTIONS))
                continue
            self.assertNotIn('l2_persist0_max_r', options, name)
            self.assertEqual(L2P.config_max_r(name, B.RUNNER_OPTIONS), 0)


    def test_names_are_accepted_everywhere(self):
        names = list(EXPECTED_T24)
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

    def test_option_checks(self):
        CP.check_l2_persist0_options(27, False, False, 0, 1)
        CP.check_l2_persist0_options(0, False, False, 0, 0)
        bad_values = (-1, '1', 1.0, True)
        for bad in bad_values:
            with self.subTest(max_r=bad):
                with self.assertRaises(ValueError):
                    CP.check_l2_persist0_options(27, False, False, 0, bad)
        with self.assertRaises(ValueError):   # a batch-size limit needs a budget
            CP.check_l2_persist0_options(0, False, False, 0, 4)
        with self.assertRaises(ValueError):
            WholeSearchCUDAGraph(None, layout='late', batch_size=1, **dict(B.RUNNER_OPTIONS[T19], l2_persist0_max_r=1))
        # The other budget rules stay, at every R (also above the max, where the budget is off).
        for r in (1, 8):
            for bad in (dict(l2_persist=True), dict(private_streams=True)):
                with self.subTest(r=r, bad=bad):
                    with self.assertRaises(ValueError):
                        WholeSearchCUDAGraph(None, layout='late', batch_size=r, **dict(B.RUNNER_OPTIONS[P27R1], **bad))


# --------------------------------------------------------------------------------------------------
# The budget of (config, R) and the switch
# --------------------------------------------------------------------------------------------------

class T24BudgetTest(unittest.TestCase):
    def test_budget_per_batch_size(self):
        for name, budgets in EXPECTED_BUDGETS.items():
            for r, budget in zip(BATCH_SIZES, budgets):
                with self.subTest(name=name, r=r):
                    self.assertEqual(L2P.config_budget_at(name, B.RUNNER_OPTIONS, r), budget)
                    # benchmark.l2_record and the runner use the same rule.
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **B.RUNNER_OPTIONS[name])
                    self.assertEqual(runner.l2_persist0, budget)
        # The config's own value does not depend on R.
        self.assertEqual(L2P.config_budget(P27R1, B.RUNNER_OPTIONS), 27)
        self.assertEqual(L2P.config_budget(P18R4, B.RUNNER_OPTIONS), 18)

    def test_helpers(self):
        self.assertTrue(L2P.budget_applies(0, 16))
        self.assertTrue(L2P.budget_applies(4, 4))
        self.assertFalse(L2P.budget_applies(4, 5))
        self.assertEqual(L2P.budget_at(27, 0, 32), 27)
        self.assertEqual(L2P.budget_at(27, 1, 1), 27)
        self.assertEqual(L2P.budget_at(27, 1, 2), 0)
        L2P.check_max_r(0, 0)
        L2P.check_max_r(1, 27)
        for bad in ((-1, 27), ('1', 27), (True, 27), (2, 0)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    L2P.check_max_r(*bad)

    def test_r_is_needed_only_with_a_max_r(self):
        """Without R a config with l2_persist0_max_r raises (a caller must not get the budget by mistake); the other
        configs work without R, as before."""
        for name in (P27R1, P18R4):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    L2P.config_budget_at(name, B.RUNNER_OPTIONS, None)
                with fake_l2(FakeL2Extension()):
                    with self.assertRaises(ValueError):
                        B.apply_l2_policy(name, DEVICE)
        self.assertEqual(L2P.config_budget_at(P27, B.RUNNER_OPTIONS, None), 27)
        self.assertEqual(L2P.config_budget_at(T19, B.RUNNER_OPTIONS, None), 0)
        for bad in (0, -1, 1.0, '1'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    L2P.config_budget_at(P27R1, B.RUNNER_OPTIONS, bad)

    def test_switch_follows_r(self):
        """apply_l2_policy(name, device, R): _p27r1 at R = 1 enters its budget, at R = 8 it gets the limit from
        before with the lines reset (like T19); _p18r4 keeps its budget up to R = 4."""
        fake = FakeL2Extension()
        with fake_l2(fake):
            self.assertFalse(B.apply_l2_policy(T19, DEVICE, 8))   # nothing to do: already normal
            self.assertEqual(fake.calls, [])
            self.assertTrue(B.apply_l2_policy(P27R1, DEVICE, 1))
            self.assertEqual(L2P.current_mode(DEVICE), 'budget_27')
            self.assertEqual(fake.limit, 27 * MIB)
            fake.calls.clear()
            self.assertTrue(B.apply_l2_policy(P27R1, DEVICE, 8))
            self.assertEqual(L2P.current_mode(DEVICE), L2P.MODE_NORMAL)
            self.assertEqual(fake.calls, [('reset_persisting_lines',), ('set_persisting_limit', 0, NORMAL_LIMIT)])
            fake.calls.clear()
            self.assertFalse(B.apply_l2_policy(T19, DEVICE, 8))   # same mode as _p27r1 at R = 8
            self.assertFalse(B.apply_l2_policy(P27R1, DEVICE, 2))
            self.assertEqual(fake.calls, [])
            for r in (1, 2, 4):
                B.apply_l2_policy(P18R4, DEVICE, r)
                self.assertEqual(L2P.current_mode(DEVICE), 'budget_18')
                self.assertEqual(fake.limit, 18 * MIB)
            B.apply_l2_policy(P18R4, DEVICE, 8)
            self.assertEqual(L2P.current_mode(DEVICE), L2P.MODE_NORMAL)
            self.assertEqual(fake.limit, NORMAL_LIMIT)
            # T23's _p27 keeps its budget at every R.
            B.apply_l2_policy(P27, DEVICE, 16)
            self.assertEqual(L2P.current_mode(DEVICE), 'budget_27')
        # Not on CUDA: nothing happens (as for every config).
        self.assertFalse(B.apply_l2_policy(P27R1, 'cpu', 1))

    def test_l2_record_reads_the_r1_runner(self):
        model = fake_cuda_model()
        runner = types.SimpleNamespace(l2_report={'budget_mb': 27})
        cache = {(id(model), P27R1, 1): runner, (id(model), P18R4, 1): runner}
        with mock.patch.dict(B._RUNNER_CACHE, cache):
            record = B.l2_record(model, [T19, P27R1, P18R4])
        self.assertEqual(record, {P27R1: {'budget_mb': 27}, P18R4: {'budget_mb': 27}})


# --------------------------------------------------------------------------------------------------
# The runner at R = 1 and R = 8
# --------------------------------------------------------------------------------------------------

class T24RunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def test_constructor(self):
        single = WholeSearchCUDAGraph(None, layout='late', batch_size=1, **B.RUNNER_OPTIONS[P27R1])
        self.assertEqual(single.l2_persist0, 27)
        self.assertEqual(single.l2_persist0_option, 27)
        self.assertEqual(single.l2_persist0_max_r, 1)
        self.assertEqual(single.depth0_window_mb(), 27)
        batched = WholeSearchCUDAGraph(None, layout='late', batch_size=8, **B.RUNNER_OPTIONS[P27R1])
        self.assertEqual(batched.l2_persist0, 0)
        self.assertEqual(batched.l2_persist0_window, 0)
        self.assertEqual(batched.l2_persist0_option, 27)
        self.assertEqual(batched.l2_persist0_max_r, 1)
        self.assertEqual(batched.rollout_impl, 'fast')
        # The rest of the runner is T19's at that R.
        t19 = WholeSearchCUDAGraph(None, layout='late', batch_size=8, **B.RUNNER_OPTIONS[T19])
        self.assertEqual(t19.l2_persist0, 0)
        self.assertEqual(t19.l2_persist0_option, 0)
        self.assertEqual(t19.l2_persist0_max_r, 0)
        for name in ('wide_chunk_roots', 'narrow_gemm', 'gemm_backends', 'window_ahead', 'rollout_impl'):
            self.assertEqual(getattr(batched, name), getattr(t19, name), name)

    def build_until_capture(self, name, r):
        """_build of config `name` at batch size r on CPU (tuners and torch.compile mocked) until the warm-up stream,
        i.e. after the packing, the tuning, the compile and the L2 setup. Returns (runner, caller's model, spies)."""
        model = copy.deepcopy(self.model)
        runner = WholeSearchCUDAGraph(model, layout='late', batch_size=r, **B.RUNNER_OPTIONS[name])
        runner.effective_gemm_backends = CUT  # no CUTLASS build on CPU
        real_pack = runner._pack_depth0_l2
        pack = mock.Mock(side_effect=real_pack)
        enable = mock.Mock()   # the L2 setup needs CUDA; only whether it runs matters here

        def fake_compile(fn, **kwargs):
            return fn

        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', return_value=fake_tune_report()),
              mock.patch.object(LT, 'tune_partials', return_value=fake_tune_report()),
              mock.patch.object(LT, 'summarize_partials', return_value=fake_summary()),
              mock.patch.object(NG, 'tune_narrow', return_value=fake_tune_report()),
              mock.patch.object(NG, 'summarize_narrow', return_value=fake_summary()),
              mock.patch.object(runner, '_pack_depth0_l2', pack),
              mock.patch.object(runner, '_enable_depth0_l2', enable),
              mock.patch.object(CP.torch, 'compile', side_effect=fake_compile),
              mock.patch.object(CP.torch.cuda, 'Stream', side_effect=Stop),
              contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaises(Stop):
                runner._build(torch.device('cpu'))
        return runner, model, pack, enable

    def test_build_at_r8_has_no_packed_copy_and_no_window(self):
        runner, model, pack, enable = self.build_until_capture(P27R1, 8)
        self.assertIs(runner.model, model)   # no private copy
        pack.assert_not_called()
        enable.assert_not_called()   # no persisting limit, no window
        self.assertIsNone(runner.l2_buffer)
        self.assertIsNone(runner.l2_depth0)
        self.assertIsNone(runner.l2_window)   # so the capture is the plain one (no window on any node)
        self.assertIsNone(runner.l2_report)
        self.assertFalse(runner.release_l2())

    def test_build_at_r1_packs_and_sets_the_budget(self):
        runner, model, pack, enable = self.build_until_capture(P27R1, 1)
        self.assertIsNot(runner.model, model)   # the private copy
        pack.assert_called_once_with()
        enable.assert_called_once_with(torch.device('cpu'))
        qkv = runner.model.predictor.transformer.layers[0].attn.to_qkv.weight
        self.assertEqual(qkv.data_ptr(), runner.l2_buffer.data_ptr())
        self.assertEqual(runner.l2_depth0['items'], 18)   # T23's _p27 packing: 18 of the 24 depth-0 Linears
        original = model.predictor.transformer.layers[0].attn.to_qkv.weight
        self.assertNotEqual(original.data_ptr(), runner.l2_buffer.data_ptr())

    def test_r1_window_is_t23s(self):
        """At R = 1 the packing, the limit and the window are T23's _p27 ones (the same budget)."""
        reports = {}
        for name in (P27R1, P27):
            runner = WholeSearchCUDAGraph(copy.deepcopy(self.model), layout='late', batch_size=1,
                                          **B.RUNNER_OPTIONS[name])
            runner._pack_depth0_l2()
            fake = FakeL2Extension()
            with fake_l2(fake), contextlib.redirect_stdout(io.StringIO()):
                runner._enable_depth0_l2(torch.device(DEVICE))
                self.assertEqual(L2P.current_mode(DEVICE), 'budget_27')
            self.assertEqual(fake.limit, 27 * MIB)
            window = dict(runner.l2_report['window'])
            window['offset'] = window.pop('ptr') - runner.l2_buffer.data_ptr()
            reports[name] = (runner.l2_report['depth0'], window)
        self.assertEqual(reports[P27R1], reports[P27])

    def test_launch_request_at_r8_leaves_the_limit_alone(self):
        """launch_request of an R = 8 _p27r1 runner never touches the persisting limit (like T19's); the R = 1
        runner enters its budget."""
        fake = FakeL2Extension()
        batched = WholeSearchCUDAGraph(fake_cuda_model(), layout='late', batch_size=8, **B.RUNNER_OPTIONS[P27R1])
        batched._graph = mock.Mock()
        single = WholeSearchCUDAGraph(fake_cuda_model(), layout='late', batch_size=1, **B.RUNNER_OPTIONS[P27R1])
        single._graph = mock.Mock()
        with fake_l2(fake), mock.patch.object(CP, 'encode_requests'), mock.patch.object(CP, 'fill_request_noise'):
            CP.launch_request(batched, 'pixels', 'goal', 47)
            self.assertEqual(fake.calls, [])
            self.assertEqual(L2P.current_mode(DEVICE), L2P.MODE_NORMAL)
            CP.launch_request(single, 'pixels', 'goal', 47)
            self.assertEqual(L2P.current_mode(DEVICE), 'budget_27')
            fake.calls.clear()
            CP.launch_request(batched, 'pixels', 'goal', 47)   # the caller's switch would reset it, not the runner
            self.assertEqual(fake.calls, [])
        batched._graph.replay.assert_called_with()
        single._graph.replay.assert_called_once_with()

    def test_release_at_r8_is_a_no_op(self):
        """drop_runner of the R = 8 runner leaves the device alone, even in _p27r1's own budget; the R = 1 runner
        puts the limit from before back."""
        batched = WholeSearchCUDAGraph(None, layout='late', batch_size=8, **B.RUNNER_OPTIONS[P27R1])
        single = WholeSearchCUDAGraph(copy.deepcopy(self.model), layout='late', batch_size=1,
                                      **B.RUNNER_OPTIONS[P27R1])
        single._pack_depth0_l2()
        single.l2_buffer = types.SimpleNamespace(device=torch.device(DEVICE))   # as if built on CUDA
        fake_model = fake_cuda_model()
        fake = FakeL2Extension()
        cache = {(id(fake_model), P27R1, 8): batched, (id(fake_model), P27R1, 1): single}
        with fake_l2(fake), mock.patch.dict(B._RUNNER_CACHE, cache, clear=True):
            B.apply_l2_policy(P27R1, DEVICE, 1)
            self.assertEqual(L2P.current_mode(DEVICE), 'budget_27')
            fake.calls.clear()
            self.assertFalse(batched.release_l2())
            self.assertTrue(B.drop_runner(fake_model, P27R1, 8))
            self.assertEqual(fake.calls, [])
            self.assertEqual(L2P.current_mode(DEVICE), 'budget_27')
            self.assertTrue(B.drop_runner(fake_model, P27R1, 1))
            self.assertEqual(fake.calls, [('reset_persisting_lines',), ('set_persisting_limit', 0, NORMAL_LIMIT)])
            self.assertEqual(L2P.current_mode(DEVICE), L2P.MODE_NORMAL)


# --------------------------------------------------------------------------------------------------
# The callers pass the request's R
# --------------------------------------------------------------------------------------------------

class ThroughputRTest(RLogChecks, unittest.TestCase):
    CONFIGS = [B.BATCHED_BASELINE, T19, P27R1, P18R4]

    def args(self, output, *extra):
        words = ['--device', DEVICE, '--configs'] + self.CONFIGS + ['--reference', T19, '--batch-sizes', '1', '4',
                                                                     '8', '--scenes', '12', '3', '--repeats', '3',
                                                                     '--warmups', '2', '--bootstrap-resamples', '20',
                                                                     '--output', str(output)]
        return T.parse_args(words + list(extra))

    def test_every_request_of_every_stage(self):
        """Cold start, warm-ups, timed repeats, sustained run, root-0 twins and the single truth at R = 1, 4, 8."""
        fake = FakeL2Extension()
        log = RLog(fake)
        world = RModeWorld(log)
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(Path(tmp) / 'tp.json', '--check-roots-single', '--single-truth', T19,
                             '--sustained-seconds', '0.002')
            with fake_l2(fake), world.patched(), spied_switch(log):
                points = []
                plan_cache = {}
                for r in args.batch_sizes:
                    points.append(T.measure_batch_size(fake_cuda_model(), r, args, {}, plan_cache))
        switches = self.check_log(log)
        self.assertGreater(switches, 10)
        self.check_switch_before_request(log)
        # _p27r1: its budget at R = 1 only; _p18r4: up to R = 4.
        self.assertEqual(self.modes_of(log, P27R1, 1), {'budget_27'})
        self.assertEqual(self.modes_of(log, P27R1, 4), {L2P.MODE_NORMAL})
        self.assertEqual(self.modes_of(log, P27R1, 8), {L2P.MODE_NORMAL})
        self.assertEqual(self.modes_of(log, P18R4, 4), {'budget_18'})
        self.assertEqual(self.modes_of(log, P18R4, 8), {L2P.MODE_NORMAL})
        # The root-0 twins ran through benchmark.run at R = 1 (the budget), next to the batched R = 8 requests.
        self.assertIn((P27R1, 1), world.single)
        self.assertIn((P18R4, 1), world.single)
        # Only the runners with a budget at their R report one.
        recorded = {}
        for point in points:
            recorded[point['batch_size']] = sorted(point.get('l2', {}))
        self.assertEqual(recorded, {1: sorted([P27R1, P18R4]), 4: [P18R4], 8: []})

    def test_probe_passes_r(self):
        fake = FakeL2Extension()
        log = RLog(fake)
        world = RModeWorld(log)
        with fake_l2(fake), world.patched(), spied_switch(log), mock.patch.object(B, 'drop_runner'):
            for name, r in ((P27R1, 1), (P27R1, 8), (T19, 8), (P18R4, 4), (P18R4, 8), (P27R1, 1)):
                record = T.probe_one(fake_cuda_model(), name, r, 12, 47, DEVICE)
                self.assertTrue(record['ok'], record)
        self.assertEqual(len(log.entries), 6)
        self.check_log(log)
        self.check_switch_before_request(log)

    def test_sustained_run_passes_r(self):
        fake = FakeL2Extension()
        log = RLog(fake)
        world = RModeWorld(log)
        with tempfile.TemporaryDirectory() as tmp, fake_l2(fake), world.patched(), spied_switch(log):
            for name, r in ((P27R1, 1), (P27R1, 8), (P27R1, 1), (T19, 1)):
                runner = world.get_batch_runner(None, name, r)
                inputs = B.batch_inputs(12, 47, r)[1:]
                record = T.run_sustained(runner, name, r, inputs, 0.002, DEVICE, Path(tmp) / f'{name}_{r}.csv')
                self.assertGreaterEqual(record['batched_requests'], 1)
        self.check_log(log)
        self.check_switch_before_request(log)


class BatchSweepRTest(RLogChecks, unittest.TestCase):
    def test_batch_sweep_passes_r(self):
        """benchmark.measure_batch_sweep_points: cold start (+ the R = 1 twin), warm-ups and timed requests."""
        fake = FakeL2Extension()
        log = RLog(fake)
        world = RModeWorld(log)
        with fake_l2(fake), world.patched(), spied_switch(log):
            result = B.measure_batch_sweep_points(fake_cuda_model(), 12, 47, [B.BATCHED_BASELINE, T19, P27R1],
                                                  [1, 8], DEVICE, repeats=3, warmups=1, resamples=20)
        self.assertEqual(result['failed'], {})
        self.check_log(log)
        self.check_switch_before_request(log)
        self.assertEqual(self.modes_of(log, P27R1, 1), {'budget_27'})
        self.assertEqual(self.modes_of(log, P27R1, 8), {L2P.MODE_NORMAL})


class REvaluateFakes(ModeFakes):
    """test_t23_merge's ModeFakes; the spied switch notes into the same log."""

    def __enter__(self):
        super().__enter__()
        self.stack.enter_context(spied_switch(self.log))
        return self


class EvaluateRTest(RLogChecks, unittest.TestCase):
    ARGS = ['--device', 'cuda', '--set', 'dev', '--max-rows', '3', '--bootstrap-resamples', '50']

    def run_eval(self, extra):
        fake = FakeL2Extension()
        log = RLog(fake)
        fakes = REvaluateFakes(log)
        with fake_l2(fake), fakes:
            report = run_main(self.ARGS + extra)
        return log, fakes, report

    def test_single_r1_then_batched_r8(self):
        """The single _p27r1 requests (R = 1) run in its budget; its batched replans at R = 8 find the limit from
        before with the lines reset, right after the last single _p27r1 request."""
        log, fakes, report = self.run_eval(['--policies', T19, P27R1, '--batch-size', '8', '--batch-policies',
                                            P27R1, T19])
        switches = self.check_log(log)
        self.assertGreater(switches, 4)
        self.check_switch_before_request(log)
        self.assertEqual(self.modes_of(log, P27R1, 1), {'budget_27'})
        self.assertEqual(self.modes_of(log, P27R1, 8), {L2P.MODE_NORMAL})
        self.assertEqual(fakes.runner_builds, [(P27R1, 8), (T19, 8)])
        first_batched = None
        for index, entry in enumerate(log.entries):
            if entry[0] == P27R1 and entry[1] == 8:
                first_batched = index
                break
        before = log.entries[first_batched - 1]
        self.assertEqual(before[:3], (P27R1, 1, 'budget_27'))
        after = log.entries[first_batched]
        self.assertEqual(after[2:4], (L2P.MODE_NORMAL, NORMAL_LIMIT))
        self.assertGreater(after[4], before[4])   # the lines were reset
        self.assertIn(P27R1 + '@R8', report['gates'])

    def test_batched_r2(self):
        """At R = 2 _p18r4 keeps its budget and _p27r1 has none."""
        log, fakes, report = self.run_eval(['--policies', T19, '--batch-size', '2', '--batch-policies', P18R4, P27R1,
                                            T19])
        self.check_log(log)
        self.check_switch_before_request(log)
        self.assertEqual(self.modes_of(log, P18R4, 2), {'budget_18'})
        self.assertEqual(self.modes_of(log, P27R1, 2), {L2P.MODE_NORMAL})

    def test_batched_group_passes_the_group_size(self):
        fake = FakeL2Extension()
        log = RLog(fake)
        fakes = REvaluateFakes(log)
        data = synthetic_data()
        scale, offset = E.load_normalization()
        with fake_l2(fake), fakes:
            for config, r in ((P27R1, 1), (P27R1, 2), (P18R4, 2), (P27R1, 1), (T19, 2)):
                group = [(0, 42), (3, 43)][:r]
                runner = fakes.get_batch_runner(fakes.model, config, r)
                E.batched_group(data, group, config, fakes.model, runner, scale, offset)
        self.assertEqual(len(log.entries), 5 * 2)
        self.check_log(log)
        self.check_switch_before_request(log)


class ProfileRequestRTest(unittest.TestCase):
    def test_batched_helpers_pass_r(self):
        inputs = ('pixels', 'goals', [47, 48, 49, 50, 51, 52, 53, 54])
        runner = mock.Mock()
        with (mock.patch.object(B, 'get_batch_runner', return_value=runner) as get,
              mock.patch.object(B, 'apply_l2_policy') as policy,
              mock.patch.object(B, 'sync')):
            P.batched_cold_start(None, P27R1, inputs, DEVICE)
            P.normal_batched_request(None, P27R1, inputs, DEVICE)
        self.assertEqual(policy.call_args_list, [mock.call(P27R1, DEVICE, 8), mock.call(P27R1, DEVICE, 8)])
        self.assertEqual(get.call_args_list, [mock.call(None, P27R1, 8), mock.call(None, P27R1, 8)])

    def test_single_request_passes_r1(self):
        with (mock.patch.object(P, 'model_device', return_value=torch.device('cpu')),
              mock.patch.object(B, 'apply_l2_policy') as policy,
              mock.patch.object(B, 'get_runner', return_value='runner'),
              mock.patch.object(P, 'whole_graph_request', return_value='out')):
            self.assertEqual(P.instrumented_request(None, P27R1, ('pixels', 'goal'), 47, None, []), 'out')
        policy.assert_called_once_with(P27R1, 'cpu', 1)

    def test_every_switch_call_passes_r(self):
        """No call of the switch in throughput.py / evaluate.py / profile_request.py / benchmark.py is left without
        the batch size (a two-argument call would raise for a T24 config)."""
        calls = 0
        for module in (T, E, P, B):
            source = Path(module.__file__).read_text()
            for line in source.split('\n'):
                code = line.split('#')[0]
                if 'apply_l2_policy(' not in code or code.strip().startswith('def '):
                    continue
                arguments = code.split('apply_l2_policy(', 1)[1]
                arguments = arguments[:arguments.rfind(')')]
                calls += 1
                with self.subTest(module=module.__name__, line=line.strip()):
                    self.assertEqual(arguments.count(','), 2, line)
        self.assertGreaterEqual(calls, 18)   # benchmark 5, throughput 4, evaluate 1, profile_request 8

    def test_stages_mode_uses_the_budget_of_its_r(self):
        source = Path(P.__file__).read_text()
        self.assertIn("l2_persist0_max_r = int(options.get('l2_persist0_max_r', 0))", source)
        self.assertIn('l2_persist0 = L2P.budget_at(l2_persist0, l2_persist0_max_r, r)', source)


if __name__ == '__main__':
    unittest.main()
