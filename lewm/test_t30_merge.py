"""T30 tests: the I60 latency option on T27 (configs only, CPU).

I60 ('_rt4_pv') is the '_rt4' choice override file plus I48's value-ordered L2 window ('_pv'). Only '_pv' applies:
  - '..._p27r1_cd4_pv' = T27 + l2_persist0_order='value'.
'_rt4' names exhaustive table index #109, but T27 uses the heuristic search (indices 0-63), so choice_overrides
refuses it and no '_rt4_pv' config exists.
The tests check the registry, why '_rt4' is refused, that the budget, window and order act only at R = 1, that
rollouts at R = 1 and 8 equal T27 bitwise, and profile_request's stage arguments.

Run: cd lewm && python -m unittest test_t30_merge -v
"""
import evaluate as E  # first: evaluate imports the simulator adapter before torch

import copy
import json
from pathlib import Path
import unittest
from unittest import mock

import torch

import benchmark as B
import choice_overrides as CO
import fast_rollout as FR
import l2_policy as L2P
import l2_resident as L2R
import lt_gemm as LT
import model as M
import profile_request as P
import throughput as T
from cuda_planner import WholeSearchCUDAGraph
from test_t19_merge import tree_inputs
from test_t23_merge import DEVICE, MIB, NORMAL_LIMIT, FakeL2Extension, fake_l2
from test_t28_depth_groups import rollout_options

T19 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa'
T24 = T19 + '_p27r1'
T27 = T24 + '_cd4'
PV = T27 + '_pv'
RT4_PV = T27 + '_rt4_pv'   # not registered (see the module docstring)
# config name -> (base config, extra options, dropped options)
EXPECTED_T30 = {
    PV: (T27, dict(l2_persist0_order='value'), ()),
}
CUT = ('cublaslt', 'cutlass')
CPU = torch.device('cpu')
T27_OPTIONS = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True, wide_chunk_roots=4, wide_chunk_min_depth=4, gemm_backends=CUT, graph_encoder=True,
                   d0_shortcut=True, flat_mod_gather=True, kv_slots=True, splitk_fuse='lt', narrow_gemm='simt',
                   fuse_partials=True, side_norm=True, d2_three_part=True, narrow_rows=192, encoder_fast=True,
                   merged_stream=True, narrow_async=True, window_ahead=True, l2_persist0=27, l2_persist0_max_r=1)
RT4_PATH = Path(__file__).resolve().parent / 'assets' / 'choice_overrides_rt4.json'
HEURISTIC_MAX = 64   # csrc/lt_linear.cpp MAX_CANDIDATES: the heuristic list has indices 0-63
I48_ITEMS = 18       # I48's value packing of 27 MiB: 18 Linears (test_lewm.L2Persist0ValueTest)
I48_WINDOW_27 = 27_535_104


def t30_rollout_options(name):
    """The rollout_fast keyword arguments of a config (the runner-only options, the window order included, removed)."""
    options = rollout_options(name)
    options.pop('l2_persist0_order', None)
    return options


def heuristic_list(count):
    """Fake heuristic descriptions with table indices 0 .. count-1 (any configuration)."""
    descriptions = []
    for index in range(count):
        descriptions.append(dict(index=index, algo_id=0, tile=index, stages=0, splitk=1, reduction=0, swizzle=0,
                                 custom=0))
    return descriptions


# --------------------------------------------------------------------------------------------------
# Registry and runner options
# --------------------------------------------------------------------------------------------------

class T30ConfigTest(unittest.TestCase):
    def test_table(self):
        self.assertEqual(B.T30_BASE, T27)
        self.assertEqual(B.T30_CONFIGS, EXPECTED_T30)
        for name, (base, extra, dropped) in EXPECTED_T30.items():
            with self.subTest(name=name):
                self.assertIn(base, B.T27_CONFIGS)
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                expected = dict(B.RUNNER_OPTIONS[base])
                for key in dropped:
                    del expected[key]
                expected.update(extra)
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)

    def test_options_written_out(self):
        self.assertEqual(B.RUNNER_OPTIONS[T27], T27_OPTIONS)  # the base is unchanged
        self.assertEqual(B.RUNNER_OPTIONS[PV], dict(T27_OPTIONS, l2_persist0_order='value'))
        # The extra option is the I48 entry.
        self.assertEqual(B.I48_SUFFIX_OPTIONS['_pv'], dict(l2_persist0_order='value'))

    def test_only_the_order_changes(self):
        base = B.RUNNER_OPTIONS[T27]
        options = B.RUNNER_OPTIONS[PV]
        self.assertEqual(set(options) - set(base), {'l2_persist0_order'})
        for key in base:
            self.assertEqual(options[key], base[key], key)
        self.assertNotIn('choice_overrides', options)
        self.assertNotIn('lt_search', options)   # T27 tunes with the heuristic search

    def test_no_rt4_config(self):
        """'_rt4' cannot apply to T27, so neither '_rt4_pv' nor '_rt4' is registered on T27."""
        self.assertNotIn(RT4_PV, B.CONFIGS)
        self.assertNotIn(T27 + '_rt4', B.CONFIGS)
        for name in B.T30_CONFIGS:
            self.assertNotIn('choice_overrides', B.RUNNER_OPTIONS[name])


    def test_names_are_accepted_everywhere(self):
        names = list(EXPECTED_T30)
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
        args = T.parse_args(['--output', 'out/tp.json', '--configs'] + names + ['--reference', T27])
        self.assertEqual(args.configs, names)
        args = E.parse_args(['--device', 'cuda', '--policies', T27, '--batch-size', '8', '--batch-policies'] + names
                            + ['--output', 'unused.json'])
        self.assertEqual(args.batch_policies, names)
        args = P.build_parser().parse_args(['--output-dir', 'unused', '--configs'] + names)
        self.assertEqual(args.configs, names)


class Rt4OverrideTest(unittest.TestCase):
    """Why '_rt4' is not on T27: its new lt override names the exhaustive table index #109."""

    def test_rt4_lt_entry_names_index_109(self):
        data = json.loads(RT4_PATH.read_text())
        lt_entries = []
        for entry in data['overrides']:
            if entry['family'] == 'lt':
                lt_entries.append(entry)
        self.assertEqual(len(lt_entries), 1)
        entry = lt_entries[0]
        self.assertEqual(entry['key'], dict(m=300, n=2048, k=192, has_bias=True))
        self.assertEqual(entry['choice']['backend'], 'cublaslt')
        self.assertEqual(entry['choice']['index'], 109)
        self.assertGreaterEqual(entry['choice']['index'], HEURISTIC_MAX)

    def test_heuristic_list_refuses_index_109(self):
        """In a heuristic build (T27) the search list is the heuristic's (indices 0-63): lt_index refuses #109, and
        lt_descriptions reads exactly that list outside an exhaustive search mode."""
        data = json.loads(RT4_PATH.read_text())
        choice = data['overrides'][-1]['choice']
        with self.assertRaisesRegex(CO.Refused, 'not in the search list'):
            CO.lt_index(heuristic_list(HEURISTIC_MAX), choice)
        self.assertEqual(LT.active_search(), 'heuristic')
        shape = CO.lt_shape(data['overrides'][-1]['key'])
        with mock.patch.object(LT, 'candidates', return_value=heuristic_list(HEURISTIC_MAX)) as candidates:
            descriptions = CO.lt_descriptions(shape, 'cuda:0')
        candidates.assert_called_once()
        with self.assertRaises(CO.Refused):
            CO.lt_index(descriptions, choice)


# --------------------------------------------------------------------------------------------------
# The budget, window and order act only at R = 1
# --------------------------------------------------------------------------------------------------

class BudgetAtROneTest(unittest.TestCase):
    def test_budget_and_order_of_each_r(self):
        self.assertEqual(L2P.config_max_r(PV, B.RUNNER_OPTIONS), 1)
        self.assertEqual(L2P.config_order(PV, B.RUNNER_OPTIONS), 'value')
        self.assertEqual(L2P.config_order(T27, B.RUNNER_OPTIONS), 'program')
        for r in (1, 2, 4, 8, 16, 32):
            with self.subTest(r=r):
                budget = L2P.config_budget_at(PV, B.RUNNER_OPTIONS, r)
                self.assertEqual(budget, L2P.config_budget_at(T27, B.RUNNER_OPTIONS, r))
                self.assertEqual(budget, 27 if r == 1 else 0)
        with self.assertRaises(ValueError):
            L2P.config_budget_at(PV, B.RUNNER_OPTIONS, None)   # T24: R is needed

    def test_switch(self):
        """The switch: 'budget_27v' at R = 1 (switching from T27's 'budget_27' resets the lines), the normal limit
        above R = 1 (the same mode as T27 there: nothing to do)."""
        fake = FakeL2Extension()
        with fake_l2(fake):
            self.assertTrue(B.apply_l2_policy(T27, DEVICE, 1))
            self.assertEqual(L2P.current_mode(DEVICE), 'budget_27')
            fake.calls.clear()
            self.assertTrue(B.apply_l2_policy(PV, DEVICE, 1))
            self.assertEqual(L2P.current_mode(DEVICE), 'budget_27v')
            self.assertEqual(fake.limit, 27 * MIB)
            self.assertEqual(fake.calls, [('l2_info', 0), ('reset_persisting_lines',),
                                          ('set_persisting_limit', 0, 27 * MIB)])
            fake.calls.clear()
            self.assertFalse(B.apply_l2_policy(PV, DEVICE, 1))
            self.assertEqual(fake.calls, [])
            self.assertTrue(B.apply_l2_policy(PV, DEVICE, 8))
            self.assertEqual(L2P.current_mode(DEVICE), L2P.MODE_NORMAL)
            self.assertEqual(fake.limit, NORMAL_LIMIT)
            fake.calls.clear()
            for r in (2, 8, 16, 32):
                self.assertFalse(B.apply_l2_policy(PV, DEVICE, r))
                self.assertFalse(B.apply_l2_policy(T27, DEVICE, r))
            self.assertEqual(fake.calls, [])
            with self.assertRaises(ValueError):
                B.apply_l2_policy(PV, DEVICE)   # T24: a config with a max R needs R
        self.assertFalse(B.apply_l2_policy(PV, 'cpu', 1))

    def test_runner_at_each_r(self):
        """The runner keeps the order only with its budget (R = 1); above R = 1: no budget, no window, 'program'."""
        for r in (1, 2, 4, 8, 16, 32):
            with self.subTest(r=r):
                runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **B.RUNNER_OPTIONS[PV])
                self.assertEqual(runner.l2_persist0_option, 27)
                self.assertEqual(runner.l2_persist0_max_r, 1)
                self.assertEqual(runner.l2_persist0_window, 0)
                self.assertEqual((runner.wide_chunk_roots, runner.wide_chunk_min_depth), (4, 4))
                self.assertTrue(runner.window_ahead)
                self.assertEqual(runner.rollout_impl, 'fast')
                self.assertIsNone(runner.choice_overrides)
                if r == 1:
                    self.assertEqual(runner.l2_persist0, 27)
                    self.assertEqual(runner.l2_persist0_order, 'value')
                else:
                    self.assertEqual(runner.l2_persist0, 0)
                    self.assertEqual(runner.l2_persist0_order, 'program')
                base = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **B.RUNNER_OPTIONS[T27])
                self.assertEqual(base.l2_persist0, runner.l2_persist0)
                self.assertEqual(base.l2_persist0_order, 'program')

    def test_order_needs_a_budget(self):
        options = dict(B.RUNNER_OPTIONS[PV])
        del options['l2_persist0']
        del options['l2_persist0_max_r']
        with self.assertRaisesRegex(ValueError, 'needs l2_persist0 > 0'):
            WholeSearchCUDAGraph(None, layout='late', batch_size=1, **options)


# --------------------------------------------------------------------------------------------------
# CPU rollouts
# --------------------------------------------------------------------------------------------------

class RolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def test_r1_runner_packs_by_value(self):
        """At R = 1 the runner packs its private copy in value order (I48's 18 Linears); the values are unchanged."""
        model = copy.deepcopy(self.model)
        runner = WholeSearchCUDAGraph(model, layout='late', batch_size=1, **B.RUNNER_OPTIONS[PV])
        before = {}
        for name, param in model.named_parameters():
            before[name] = param.detach().clone()
        runner._pack_depth0_l2()
        report = runner.l2_depth0
        self.assertEqual(report['order'], 'value')
        self.assertEqual(report['items'], I48_ITEMS)
        self.assertEqual(report['window_bytes'], I48_WINDOW_27)
        self.assertLessEqual(report['window_bytes'], 27 * MIB)
        for name, param in model.named_parameters():
            self.assertTrue(torch.equal(param, before[name]), name)

    @torch.inference_mode()
    def test_equal_t27(self):
        """R = 1 (T30 on the value-packed copy, T27 on the program-packed copy and on the plain model) and R = 8
        (no packing at R > 1): within 1e-5 and bitwise."""
        value_model = copy.deepcopy(self.model)
        program_model = copy.deepcopy(self.model)
        L2R.pack_depth0(value_model, 27, 'value')
        L2R.pack_depth0(program_model, 27, 'program')
        for r in (1, 8):
            z, actions = tree_inputs(r, 3000 + r)
            ref = FR.rollout_fast(self.model, z, actions, 'late', **t30_rollout_options(T27))
            refs = [ref]
            if r == 1:
                refs.append(FR.rollout_fast(program_model, z, actions, 'late', **t30_rollout_options(T27)))
                out = FR.rollout_fast(value_model, z, actions, 'late', **t30_rollout_options(PV))
            else:
                out = FR.rollout_fast(self.model, z, actions, 'late', **t30_rollout_options(PV))
            for want in refs:
                with self.subTest(r=r):
                    self.assertEqual(tuple(out.shape), (r, 300, 192))
                    self.assertTrue(torch.isfinite(out).all())
                    torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-5)
                    self.assertTrue(torch.equal(out, want))

    def test_rollout_options_are_t27s(self):
        """The window order is a runner option only: rollout_fast gets exactly T27's keyword arguments."""
        self.assertEqual(t30_rollout_options(PV), t30_rollout_options(T27))
        self.assertNotIn('l2_persist0_order', t30_rollout_options(PV))


class StagesTest(unittest.TestCase):
    def test_timed_stages_get_t27s_arguments(self):
        """profile_request's timed stages: the same make_stage_fns keyword arguments as T27 (R = 8)."""
        from test_profile_nested import timed_stage_call
        _, kwargs = timed_stage_call(PV, 8)
        _, base = timed_stage_call(T27, 8)
        self.assertEqual(kwargs, base)
        self.assertEqual((kwargs['wide_chunk_roots'], kwargs['wide_chunk_min_depth']), (4, 4))
        self.assertTrue(kwargs['window_ahead'])

    def test_stages_mode_drops_the_order_without_a_budget(self):
        source = Path(P.__file__).read_text()
        self.assertIn("l2_persist0_order = options.get('l2_persist0_order', 'program')", source)
        self.assertIn("        l2_persist0_order = 'program'   # I48: no window, so no packing order either", source)


if __name__ == '__main__':
    unittest.main()
