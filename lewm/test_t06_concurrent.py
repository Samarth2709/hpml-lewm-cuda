"""T06 tests: two independent request groups served on two CUDA streams (cuda_planner.ConcurrentRunner).

CPU: the helpers (part_ranges, request_seeds, concat_outputs, input checks); ConcurrentRunner with stand-in parts
(global root order and seeds, every part built before any launch) and with real WholeSearchCUDAGraph parts whose
graphs are faked; the private_streams option; lt_gemm.private_workspace with a fake extension; the T06 configs in
benchmark.py, profile_request.py and throughput.py.
GPU (CUDA and LEWM_CANDIDATE_TESTS=1): the _wc4_dual runner at R = 8 vs two R = 4 runners (1e-6) and vs one R = 8
runner (1e-5), two requests in a row identical, and an informational timing.

Run: cd lewm && python -m unittest test_t06_concurrent -v
GPU: cd lewm && LEWM_CANDIDATE_TESTS=1 python -m unittest test_t06_concurrent.ConcurrentRunnerCudaTest -v
"""
import contextlib
import io
import os
from pathlib import Path
import statistics
import tempfile
import time
import types
import unittest
from unittest import mock

import torch

import benchmark as B
import cuda_planner as CP
import lt_gemm as LT
import model as M
import profile_request as P
import throughput as T
from cuda_planner import ConcurrentRunner, WholeSearchCUDAGraph

BASE = 'optimized_tree_cuda_cond_merge_lt'
WC4 = 'optimized_tree_cuda_cond_merge_lt_wc4'
DUAL = 'optimized_tree_cuda_cond_merge_lt_dual'
WC4_DUAL = 'optimized_tree_cuda_cond_merge_lt_wc4_dual'
ENC_WC4_DUAL = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4_dual'
# The expected T06 table: config name -> (base config, parts).
EXPECTED_T06 = {
    DUAL: (BASE, 2),
    WC4_DUAL: (WC4, 2),
    'optimized_tree_cuda_cond_merge_lt_wc2_dual': ('optimized_tree_cuda_cond_merge_lt_wc2', 2),
    ENC_WC4_DUAL: ('optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4', 2),
}
GPU_TESTS = torch.cuda.is_available() and os.environ.get('LEWM_CANDIDATE_TESTS') == '1'


def fake_cuda_model():
    """Stands in for a model in benchmark.get_runner: only parameters() -> one 'cuda' device is used."""
    param = types.SimpleNamespace(device='cuda:0')
    return types.SimpleNamespace(parameters=lambda: iter([param]))


def numbered_images(batch_size, start=0, size=4):
    """[R, 1, 3, size, size] images; image i is filled with the value start + i."""
    values = torch.arange(start, start + batch_size, dtype=torch.float32)
    values = values.reshape(batch_size, 1, 1, 1, 1)
    return values.expand(batch_size, 1, 3, size, size).contiguous()


def first_values(images):
    """The first pixel of every image, as a list of floats."""
    return images.flatten(1)[:, 0].tolist()


class FakePart:
    """Stand-in for a WholeSearchCUDAGraph part: root i's plan is 1000 * (first pixel of root i) + its seed.

    FakePart.log (reset by the tests) records ('build', id) and ('launch', id, pixel values, goal values, seeds).
    """

    log = []

    def __init__(self, model, batch_size=1, private_streams=False, **options):
        self.model = model
        self.batch_size = batch_size
        self.private_streams = private_streams
        self.options = options
        self.built = False
        self.last = None

    def ensure_built(self):
        if not self.built:
            FakePart.log.append(('build', id(self)))
            self.built = True
        return torch.device('cpu')

    def launch(self, pixels, goal, seed):
        if not self.built:
            raise AssertionError('launch before ensure_built')
        seeds = CP.request_seeds(seed, self.batch_size)
        pixel_values = first_values(pixels)
        goal_values = first_values(goal)
        FakePart.log.append(('launch', id(self), pixel_values, goal_values, seeds))
        actions = torch.zeros(self.batch_size, M.HORIZON, M.ACTION_DIM)
        std = torch.zeros(self.batch_size, M.HORIZON, M.ACTION_DIM)
        cost = torch.zeros(self.batch_size)
        for i in range(self.batch_size):
            actions[i] = 1000.0 * pixel_values[i] + seeds[i]
            std[i] = goal_values[i]
            cost[i] = float(seeds[i])
        self.last = {'actions': actions, 'std': std, 'cost': cost}

    def outputs(self):
        result = {}
        for key, value in self.last.items():
            result[key] = value.clone()
        return result

    def request(self, pixels, goal, seed):
        self.ensure_built()
        self.launch(pixels, goal, seed)
        return self.outputs()


class FakeEncoderModel(torch.nn.Module):
    """encode(): a deterministic [N, 1, 192] embedding of each image (CPU)."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(-1.0, 1.0, 192))

    def encode(self, batch):
        pixels = batch['pixels']
        means = pixels.flatten(1).mean(dim=1)
        return {'emb': (means[:, None, None] * self.weight).float()}


class PerRootGraph:
    """replay(): a fake search where root i's outputs only read root i's z, target and noise (CPU)."""

    def __init__(self, runner):
        self.runner = runner

    def replay(self):
        runner = self.runner
        for i in range(runner.batch_size):
            noise = runner._noise[:, i]                      # [30, 300, 5, 10]
            noise_mean = noise.mean(dim=(0, 1))              # [5, 10]
            z_mean = runner._z[i].mean()
            target_mean = runner._target[i].mean()
            runner._out_mean[i].copy_(noise_mean + z_mean)
            runner._out_std[i].copy_(noise_mean.abs() + target_mean)
            runner._out_cost[i] = noise[0, 0, 0, 0] + z_mean


def fake_built(runner):
    """Give a real WholeSearchCUDAGraph (CPU, eager encode) static buffers and a PerRootGraph, so it never builds."""
    r = runner.batch_size
    runner._z = torch.zeros(r, 1, 192)
    runner._target = torch.zeros(r, 192)
    runner._noise = torch.zeros(M.ROUNDS, r, M.CANDIDATES, M.HORIZON, M.ACTION_DIM)
    runner._out_mean = torch.zeros(r, M.HORIZON, M.ACTION_DIM)
    runner._out_std = torch.zeros(r, M.HORIZON, M.ACTION_DIM)
    runner._out_cost = torch.zeros(r)
    runner._graph = PerRootGraph(runner)
    return runner


class HelperTest(unittest.TestCase):
    def test_check_parts_and_part_ranges(self):
        self.assertEqual(CP.part_ranges(8, 2), [(0, 4), (4, 8)])
        self.assertEqual(CP.part_ranges(2, 2), [(0, 1), (1, 2)])
        self.assertEqual(CP.part_ranges(6, 3), [(0, 2), (2, 4), (4, 6)])
        self.assertEqual(CP.part_ranges(4, 1), [(0, 4)])
        bad = [(2, 1), (2, 3), (4, 6), (2, 0), (0, 4), (True, 4), (2.0, 4)]
        for parts, r in bad:
            with self.subTest(parts=parts, r=r):
                with self.assertRaises(ValueError):
                    CP.check_parts(parts, r)
        with self.assertRaisesRegex(ValueError, 'multiple of parts=2'):
            CP.part_ranges(3, 2)

    def test_request_seeds(self):
        self.assertEqual(CP.request_seeds(47, 4), [47, 48, 49, 50])
        self.assertEqual(CP.request_seeds(47, 1), [47])
        self.assertEqual(CP.request_seeds([5, 3, 9], 3), [5, 3, 9])
        self.assertEqual(CP.request_seeds((5, 3), 2), [5, 3])
        self.assertEqual(CP.request_seeds(torch.tensor([7, 8]), 2), [7, 8])
        with self.assertRaisesRegex(ValueError, 'expected 4 seeds'):
            CP.request_seeds([1, 2, 3], 4)

    def test_concat_outputs_keeps_part_order(self):
        part0 = {'actions': torch.zeros(2, 5, 10), 'std': torch.zeros(2, 5, 10), 'cost': torch.tensor([0.0, 1.0])}
        part1 = {'actions': torch.ones(2, 5, 10), 'std': torch.ones(2, 5, 10), 'cost': torch.tensor([2.0, 3.0])}
        out = CP.concat_outputs([part0, part1])
        self.assertEqual(sorted(out), sorted(CP.OUTPUT_KEYS))
        self.assertEqual(tuple(out['actions'].shape), (4, 5, 10))
        self.assertEqual(out['cost'].tolist(), [0.0, 1.0, 2.0, 3.0])
        self.assertTrue(torch.equal(out['actions'][2:], torch.ones(2, 5, 10)))
        self.assertTrue(torch.equal(out['std'][:2], torch.zeros(2, 5, 10)))

    def test_check_batch_rows(self):
        CP.check_batch_rows('pixels', torch.zeros(4, 1, 3, 2, 2), 4)
        with self.assertRaisesRegex(ValueError, 'pixels must have 4 requests'):
            CP.check_batch_rows('pixels', torch.zeros(3, 1, 3, 2, 2), 4)
        with self.assertRaisesRegex(ValueError, 'goal must be a tensor'):
            CP.check_batch_rows('goal', [1, 2], 2)


class ConcurrentRunnerCpuTest(unittest.TestCase):
    def setUp(self):
        FakePart.log = []

    def test_constructor_builds_private_parts(self):
        """Real WholeSearchCUDAGraph parts (the constructor only validates): R / parts each, private_streams=True."""
        options = dict(B.RUNNER_OPTIONS[WC4])
        runner = ConcurrentRunner(None, parts=2, batch_size=8, layout='late', use_shared_window=True, **options)
        self.assertEqual(runner.parts, 2)
        self.assertEqual(runner.batch_size, 8)
        self.assertEqual(runner.part_size, 4)
        self.assertEqual(runner.ranges, [(0, 4), (4, 8)])
        self.assertIsNone(runner.streams)
        self.assertFalse(runner.built)
        self.assertEqual(len(runner.runners), 2)
        self.assertIsNot(runner.runners[0], runner.runners[1])
        for part in runner.runners:
            self.assertIsInstance(part, WholeSearchCUDAGraph)
            self.assertEqual(part.batch_size, 4)
            self.assertTrue(part.private_streams)
            self.assertIsNone(part._capture_stream)
            self.assertIsNone(part.lt_workspace)
            self.assertEqual(part.wide_chunk_roots, 4)
            self.assertEqual(part.gemm_impl, 'cublaslt')
            self.assertEqual(part.layout, 'late')
        four = ConcurrentRunner(None, parts=4, batch_size=8, layout='late', **options)
        self.assertEqual([part.batch_size for part in four.runners], [2, 2, 2, 2])

    def test_r_must_be_a_multiple_of_parts(self):
        for r in (1, 3, 5):
            with self.subTest(r=r):
                with self.assertRaisesRegex(ValueError, 'must be a multiple of parts=2'):
                    ConcurrentRunner(None, parts=2, batch_size=r, layout='late')
        with self.assertRaisesRegex(ValueError, 'parts must be an int'):
            ConcurrentRunner(None, parts=0, batch_size=4, layout='late')
        with self.assertRaisesRegex(ValueError, 'private_streams'):
            ConcurrentRunner(None, parts=2, batch_size=4, layout='late', private_streams=True)

    def make_fake(self, parts, r):
        """A ConcurrentRunner on CPU whose parts are FakePart stand-ins."""
        with mock.patch.object(CP, 'WholeSearchCUDAGraph', FakePart):
            return ConcurrentRunner(FakeEncoderModel(), parts=parts, batch_size=r, layout='late', extra='x')

    def launches(self):
        result = []
        for event in FakePart.log:
            if event[0] == 'launch':
                result.append(event)
        return result

    def test_seed_and_root_mapping(self):
        r = 8
        runner = self.make_fake(2, r)
        for part in runner.runners:
            self.assertEqual(part.batch_size, 4)
            self.assertTrue(part.private_streams)
            self.assertEqual(part.options, dict(layout='late', extra='x'))
        pixels = numbered_images(r)
        goals = numbered_images(r, start=100)
        out = runner.request(pixels, goals, 47)
        launches = self.launches()
        self.assertEqual(len(launches), 2)
        # Part k gets global roots 4k .. 4k + 3 with seeds 47 + global root index.
        self.assertEqual(launches[0][1], id(runner.runners[0]))
        self.assertEqual(launches[0][2:], ([0.0, 1.0, 2.0, 3.0], [100.0, 101.0, 102.0, 103.0], [47, 48, 49, 50]))
        self.assertEqual(launches[1][1], id(runner.runners[1]))
        self.assertEqual(launches[1][2:], ([4.0, 5.0, 6.0, 7.0], [104.0, 105.0, 106.0, 107.0], [51, 52, 53, 54]))
        # The outputs are in global root order.
        self.assertEqual(tuple(out['actions'].shape), (r, M.HORIZON, M.ACTION_DIM))
        self.assertEqual(tuple(out['std'].shape), (r, M.HORIZON, M.ACTION_DIM))
        self.assertEqual(tuple(out['cost'].shape), (r,))
        for i in range(r):
            self.assertTrue(torch.all(out['actions'][i] == 1000.0 * i + 47 + i), i)
            self.assertTrue(torch.all(out['std'][i] == 100.0 + i), i)
        self.assertEqual(out['cost'].tolist(), [float(47 + i) for i in range(r)])

    def test_sequence_seeds_and_four_parts(self):
        r = 8
        runner = self.make_fake(4, r)
        seeds = [90, 80, 70, 60, 50, 40, 30, 20]
        out = runner.request(numbered_images(r), numbered_images(r), seeds)
        launches = self.launches()
        self.assertEqual(len(launches), 4)
        for k in range(4):
            self.assertEqual(launches[k][1], id(runner.runners[k]))
            self.assertEqual(launches[k][2], [2.0 * k, 2.0 * k + 1])
            self.assertEqual(launches[k][4], seeds[2 * k:2 * k + 2])
        self.assertEqual(out['cost'].tolist(), [float(s) for s in seeds])
        with self.assertRaisesRegex(ValueError, 'expected 8 seeds'):
            runner.request(numbered_images(r), numbered_images(r), seeds[:7])
        with self.assertRaisesRegex(ValueError, 'pixels must have 8 requests'):
            runner.request(numbered_images(4), numbered_images(r), 47)

    def test_parts_are_built_once_before_any_launch(self):
        r = 4
        runner = self.make_fake(2, r)
        runner.request(numbered_images(r), numbered_images(r), 47)
        runner.request(numbered_images(r), numbered_images(r), 47)
        kinds = []
        for event in FakePart.log:
            kinds.append(event[0])
        self.assertEqual(kinds, ['build', 'build', 'launch', 'launch', 'launch', 'launch'])
        self.assertTrue(runner.built)
        self.assertIsNotNone(runner.build_ms)
        self.assertIsNone(runner.streams)  # CPU: no streams, the parts run one after another

    @torch.inference_mode()
    def test_real_parts_match_plain_runners(self):
        """Real request code (eager encode, per-root noise, outputs) with a per-root fake search graph."""
        r = 4
        model = FakeEncoderModel()
        options = dict(layout='late', use_shared_window=True, **B.RUNNER_OPTIONS[BASE])
        dual = ConcurrentRunner(model, parts=2, batch_size=r, **options)
        for part in dual.runners:
            fake_built(part)
        dual.built = True  # skip ensure_built: the parts already have their fake graphs
        pixels = torch.rand(r, 1, 3, 4, 4, generator=torch.Generator().manual_seed(1))
        goals = torch.rand(r, 1, 3, 4, 4, generator=torch.Generator().manual_seed(2))
        seeds = [47, 48, 49, 50]
        out = dual.request(pixels, goals, seeds)
        # Each half equals a plain R / 2 runner on that half's inputs and seeds (bitwise: same shapes).
        for start, stop in dual.ranges:
            plain = fake_built(WholeSearchCUDAGraph(model, batch_size=stop - start, **options))
            half = plain.request(pixels[start:stop], goals[start:stop], seeds[start:stop])
            for key in CP.OUTPUT_KEYS:
                self.assertTrue(torch.equal(out[key][start:stop], half[key]), key)
        # And one R runner with the same seeds.
        single = fake_built(WholeSearchCUDAGraph(model, batch_size=r, **options))
        whole = single.request(pixels, goals, 47)
        for key in CP.OUTPUT_KEYS:
            torch.testing.assert_close(out[key], whole[key], rtol=1e-6, atol=1e-6)
        # Root 0 of part 1 (global root 2) drew its noise from the generator of seed 49.
        gen = torch.Generator().manual_seed(49)
        first = torch.randn(M.CANDIDATES, M.HORIZON, M.ACTION_DIM, generator=gen)
        self.assertTrue(torch.equal(dual.runners[1]._noise[0, 0], first))


class WholeSearchPrivateStreamsTest(unittest.TestCase):
    @torch.inference_mode()
    def test_launch_and_outputs_equal_request(self):
        r = 2
        model = FakeEncoderModel()
        runner = fake_built(WholeSearchCUDAGraph(model, layout='late', batch_size=r))
        pixels = torch.rand(r, 1, 3, 4, 4, generator=torch.Generator().manual_seed(3))
        goals = torch.rand(r, 1, 3, 4, 4, generator=torch.Generator().manual_seed(4))
        expected = runner.request(pixels, goals, [47, 48])
        runner._out_mean.zero_()
        runner._noise.zero_()
        self.assertIsNone(runner.launch(pixels, goals, [47, 48]))
        out = runner.outputs()
        for key in CP.OUTPUT_KEYS:
            self.assertTrue(torch.equal(out[key], expected[key]), key)
        # outputs() returns copies: changing them does not touch the runner's buffers.
        out['actions'].zero_()
        self.assertTrue(torch.equal(runner.outputs()['actions'], expected['actions']))
        self.assertEqual(runner.ensure_built(), torch.device('cpu'))

    def test_option_checks(self):
        plain = WholeSearchCUDAGraph(None, layout='late')
        self.assertFalse(plain.private_streams)
        options = dict(B.RUNNER_OPTIONS[WC4])
        runner = WholeSearchCUDAGraph(None, layout='late', batch_size=8, private_streams=True, **options)
        self.assertTrue(runner.private_streams)
        self.assertIsNone(runner._capture_stream)
        self.assertIsNone(runner.lt_workspace)
        with self.assertRaisesRegex(ValueError, 'private_streams does not support l2_persist'):
            WholeSearchCUDAGraph(None, layout='late', private_streams=True, l2_persist=True,
                                 **B.RUNNER_OPTIONS[BASE])
        with self.assertRaisesRegex(ValueError, 'private_streams does not support overlap_conditioning'):
            WholeSearchCUDAGraph(None, layout='late', private_streams=True, overlap_conditioning=True,
                                 **B.RUNNER_OPTIONS[BASE])
        CP.check_private_stream_options(False, True, True)  # no-op without private_streams

    def test_gemm_workspace_context(self):
        base = dict(B.RUNNER_OPTIONS[BASE])
        not_private = WholeSearchCUDAGraph(None, layout='late', **base)
        torch_gemm = dict(base)
        torch_gemm['gemm_impl'] = 'torch'
        private_torch = WholeSearchCUDAGraph(None, layout='late', private_streams=True, **torch_gemm)
        private_lt = WholeSearchCUDAGraph(None, layout='late', private_streams=True, **base)
        fake_context = contextlib.nullcontext('ctx')
        with (mock.patch.object(LT, 'new_workspace', return_value='buffer') as new_workspace,
              mock.patch.object(LT, 'private_workspace', return_value=fake_context) as private_workspace):
            for runner in (not_private, private_torch):
                with runner._gemm_workspace('cuda:0') as value:
                    self.assertIsNone(value)
            new_workspace.assert_not_called()
            private_workspace.assert_not_called()
            with private_lt._gemm_workspace('cuda:0') as value:
                self.assertEqual(value, 'ctx')
            private_lt._gemm_workspace('cuda:0')
        # One buffer per runner, kept as an attribute and used for every capture.
        new_workspace.assert_called_once_with('cuda:0')
        self.assertEqual(private_lt.lt_workspace, 'buffer')
        self.assertEqual(private_workspace.call_args_list, [mock.call('cuda:0', 'buffer'),
                                                            mock.call('cuda:0', 'buffer')])


class FakeExtension:
    def __init__(self):
        self.calls = []

    def set_workspace(self, index, workspace):
        self.calls.append((index, workspace))


class PrivateWorkspaceCpuTest(unittest.TestCase):
    def patched(self, extension, capturing=False):
        return (mock.patch.object(LT, 'load_extension', return_value=extension),
                mock.patch.object(LT, 'ensure_workspace', return_value='default'),
                mock.patch.object(LT, 'new_workspace', return_value='private'),
                mock.patch.object(torch.cuda, 'is_current_stream_capturing', return_value=capturing))

    def test_registers_and_restores(self):
        extension = FakeExtension()
        patches = self.patched(extension)
        with patches[0], patches[1], patches[2] as new_workspace, patches[3]:
            with LT.private_workspace('cuda:0') as buffer:
                self.assertEqual(buffer, 'private')
                self.assertEqual(extension.calls, [(0, 'private')])
            self.assertEqual(extension.calls, [(0, 'private'), (0, 'default')])
            new_workspace.assert_called_once_with(0)
            # A given buffer is used as is.
            extension.calls.clear()
            with LT.private_workspace('cuda:0', workspace='mine') as buffer:
                self.assertEqual(buffer, 'mine')
            self.assertEqual(extension.calls, [(0, 'mine'), (0, 'default')])
            # The default workspace comes back after an exception too.
            extension.calls.clear()
            with self.assertRaises(KeyError):
                with LT.private_workspace('cuda:0', workspace='mine'):
                    raise KeyError('boom')
            self.assertEqual(extension.calls, [(0, 'mine'), (0, 'default')])

    def test_refuses_inside_capture(self):
        extension = FakeExtension()
        patches = self.patched(extension, capturing=True)
        with patches[0], patches[1], patches[2], patches[3]:
            with self.assertRaisesRegex(RuntimeError, 'outside CUDA graph capture'):
                with LT.private_workspace('cuda:0'):
                    pass
        self.assertEqual(extension.calls, [])


class RegistryTest(unittest.TestCase):
    def test_t06_table_and_options(self):
        self.assertEqual(B.T06_CONFIGS, EXPECTED_T06)
        for name, (base, parts) in EXPECTED_T06.items():
            with self.subTest(name=name):
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name][0], 'cuda_whole_graph')
                self.assertEqual(B.RUNNER_OPTIONS[name], B.RUNNER_OPTIONS[base])
                self.assertIsNot(B.RUNNER_OPTIONS[name], B.RUNNER_OPTIONS[base])
                self.assertNotIn('parts', B.RUNNER_OPTIONS[name])
                self.assertNotIn(name, B.DEFAULT_CUDA_CONFIGS)
                self.assertEqual(B.concurrent_parts(name), parts)
                self.assertEqual(B.concurrent_parts(base), 0)
                self.assertEqual(B.config_layout(name), 'late')
        self.assertEqual(B.RUNNER_OPTIONS[WC4_DUAL]['wide_chunk_roots'], 4)
        self.assertTrue(B.uses_graph_encoder(ENC_WC4_DUAL))
        self.assertFalse(B.uses_graph_encoder(WC4_DUAL))

    def test_single_request_twin(self):
        for name, (base, _) in EXPECTED_T06.items():
            with self.subTest(name=name):
                self.assertEqual(B.single_request_twin(name), base)
                self.assertEqual(B.single_request_twin(base), base)
                self.assertEqual(T.check_layout(name), 'late')
        self.assertEqual(B.single_request_twin(B.BATCHED_BASELINE), 'baseline_compiled')


    def test_family_helpers(self):
        choices = T.sweep_choices()
        for name in EXPECTED_T06:
            with self.subTest(name=name):
                self.assertIn(name, choices)
                self.assertEqual(P.config_kind(name), 'cuda_whole_graph')
        self.assertIn(DUAL, B.batch_sweep_configs([DUAL]))

    def test_get_runner_builds_a_concurrent_runner(self):
        model = fake_cuda_model()
        r = 8
        for name, (base, parts) in EXPECTED_T06.items():
            base_options = B.RUNNER_OPTIONS[base]
            with self.subTest(name=name):
                with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
                    runner = B.get_batch_runner(model, name, r)
                    self.assertIs(B.get_runner(model, name, r), runner)
                    self.assertIs(B._RUNNER_CACHE[(id(model), name, r)], runner)
                    self.assertTrue(B.drop_runner(model, name, r))
                    self.assertNotIn((id(model), name, r), B._RUNNER_CACHE)
                self.assertIsInstance(runner, ConcurrentRunner)
                self.assertEqual(runner.parts, parts)
                self.assertEqual(runner.batch_size, r)
                self.assertEqual(len(runner.runners), parts)
                for part in runner.runners:
                    self.assertIsInstance(part, WholeSearchCUDAGraph)
                    self.assertEqual(part.batch_size, r // parts)
                    self.assertTrue(part.private_streams)
                    self.assertEqual(part.layout, 'late')
                    self.assertTrue(part.use_shared_window)
                    self.assertFalse(part.use_cuda_attn)
                    self.assertEqual(part.graph_encoder, base_options.get('graph_encoder', False))
                    self.assertEqual(part.wide_chunk_roots, base_options.get('wide_chunk_roots', 0))
                    self.assertEqual(part.attn_impl, base_options.get('attn_impl', 'native'))
                    self.assertEqual(part.lt_nocopy, base_options.get('lt_nocopy', False))
                    self.assertEqual(part.gemm_impl, 'cublaslt')
        # The base configs still build plain runners.
        with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
            self.assertIsInstance(B.get_batch_runner(model, WC4, r), WholeSearchCUDAGraph)

    def test_get_runner_rejects_r_that_is_not_a_multiple_of_parts(self):
        model = fake_cuda_model()
        with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
            for r in (1, 3):
                with self.subTest(r=r):
                    with self.assertRaisesRegex(ValueError, f'multiple of 2; got R={r}'):
                        B.get_batch_runner(model, WC4_DUAL, r)
            self.assertEqual(B._RUNNER_CACHE, {})
            with self.assertRaisesRegex(ValueError, 'single-request plan of this config is ' + WC4):
                B.get_runner(model, WC4_DUAL, 1)
        cpu_model = torch.nn.Linear(1, 1)
        with self.assertRaisesRegex(ValueError, 'requires --device cuda'):
            B.get_runner(cpu_model, DUAL, 2)


class ProfileRequestRejectTest(unittest.TestCase):
    def run_check(self, check, *words):
        """(exited, stderr text) of check(parser, args) for the profile_request command line `words`."""
        parser = P.build_parser()
        args = parser.parse_args(['--output-dir', 'unused'] + list(words))
        stderr = io.StringIO()
        exited = False
        with contextlib.redirect_stderr(stderr):
            try:
                check(parser, args)
            except SystemExit:
                exited = True
        return exited, stderr.getvalue()

    def test_dual_configs_are_rejected(self):
        for name in EXPECTED_T06:
            with self.subTest(name=name):
                exited, text = self.run_check(P.check_concurrent_configs, '--configs', BASE, name)
                self.assertTrue(exited)
                self.assertIn('T06 concurrent-parts config', text)
        exited, text = self.run_check(P.check_concurrent_configs, '--configs', BASE, WC4)
        self.assertFalse(exited)
        self.assertEqual(text, '')
        # check_args runs the T06 check first (before any CUDA check).
        exited, text = self.run_check(P.check_args, '--configs', DUAL, '--device', 'cpu')
        self.assertTrue(exited)
        self.assertIn('profile_request.py does not support it', text)


class ThroughputDualTest(unittest.TestCase):
    """throughput.measure_batch_size with a _dual config: the real benchmark registry and runner cache, with
    FakePart runners (base config and parts) and a CPU ConcurrentRunner."""

    def setUp(self):
        FakePart.log = []

    def test_dual_config_fails_at_r1_and_is_checked_at_r2(self):
        cpu_model = FakeEncoderModel()

        def concurrent_runner(model, **kwargs):
            # benchmark.get_runner passes the CUDA stand-in model; the parts run on the CPU model.
            return ConcurrentRunner(cpu_model, **kwargs)

        model = fake_cuda_model()
        configs = [BASE, DUAL]
        with tempfile.TemporaryDirectory() as tmp:
            words = ['--configs'] + configs + ['--reference', BASE, '--baseline', BASE, '--batch-sizes', '1', '2',
                                               '--scenes', '12', '--repeats', '2', '--warmups', '1',
                                               '--bootstrap-resamples', '20', '--output', str(Path(tmp) / 'tp.json')]
            args = T.parse_args(words)
            failed = {}
            plan_cache = {}
            with (mock.patch.dict(B._RUNNER_CACHE, {}, clear=True),
                  mock.patch.object(B, 'WholeSearchCUDAGraph', FakePart),
                  mock.patch.object(CP, 'WholeSearchCUDAGraph', FakePart),
                  mock.patch.object(B, 'ConcurrentRunner', side_effect=concurrent_runner),
                  mock.patch.object(B, 'sync'),
                  mock.patch.object(B, 'apply_l2_policy'),
                  mock.patch.object(M, 'image_pair', side_effect=lambda scene: (numbered_images(1, scene),
                                                                                numbered_images(1, scene))),
                  contextlib.redirect_stdout(io.StringIO())):
                point1 = T.measure_batch_size(model, 1, args, failed, plan_cache)
                point2 = T.measure_batch_size(model, 2, args, failed, plan_cache)
                cache_after = dict(B._RUNNER_CACHE)
        # R = 1: the _dual config cannot be built (R must be even); it is recorded and skipped.
        failure = failed[DUAL]['1']
        self.assertEqual(failure['stage'], 'cold_start')
        self.assertIn('multiple of 2', failure['error'])
        self.assertEqual(list(point1['pooled']), [BASE])
        # R = 2: it runs; root 0's twin is the base config, and every root equals the base config's batch.
        self.assertNotIn('2', failed.get(DUAL, {}))
        self.assertEqual(list(point2['pooled']), configs)
        scene_checks = point2['checks'][DUAL]['per_scene']['12']
        self.assertEqual(scene_checks['req0_twin'], BASE)
        self.assertEqual(scene_checks['req0_max_abs_diff'], 0.0)
        self.assertEqual(scene_checks['roots_max_abs_diff_vs_reference'], 0.0)
        self.assertEqual(scene_checks['per_root_max_abs_diff_vs_reference'], [0.0, 0.0])
        self.assertAlmostEqual(point2['pooled'][DUAL]['ms_per_request'], point2['pooled'][DUAL]['median_ms'] / 2)
        # The twin plan of (base, scene 12, seed 47) was computed once, at R = 1, and reused at R = 2.
        self.assertIn((BASE, 12, 47), plan_cache)
        # Every runner is dropped after each R.
        self.assertEqual(cache_after, {})
        # R = 2 built only the base and dual R = 2 runners (the base twin plan came from the cache).
        self.assertEqual(point1['runners_dropped_after'], 1)
        self.assertEqual(point2['runners_dropped_after'], 2)
        # The dual runner's parts each served one root: (scene 12, seed 47) and (scene 13, seed 48).
        launches = []
        for event in FakePart.log:
            if event[0] == 'launch':
                launches.append(event)
        part_roots = set()
        for event in launches:
            if len(event[2]) == 1:
                part_roots.add((event[2][0], event[4][0]))
        self.assertIn((12.0, 47), part_roots)
        self.assertIn((13.0, 48), part_roots)


def time_requests(runner, inputs, device, repeats):
    """Median ms of `repeats` synchronized requests."""
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        runner.request(*inputs)
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


@unittest.skipUnless(GPU_TESTS, 'needs CUDA and LEWM_CANDIDATE_TESTS=1')
class ConcurrentRunnerCudaTest(unittest.TestCase):
    """T06 on CUDA: private workspaces, and the wc4_dual runner at R = 8 vs plain runners."""

    @classmethod
    def setUpClass(cls):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cls.model = M.load_model('cuda')

    def test_private_workspace_runs_lt_linear(self):
        device = torch.device('cuda', torch.cuda.current_device())
        shape = LT.GemmShape(64, 256, 192, True)
        LT.candidates(shape, device)
        x, w, bias = LT.random_problem(shape, device, 0)
        before = LT.lt_linear(x, w, bias, 0)
        with LT.private_workspace(device) as buffer:
            inside = LT.lt_linear(x, w, bias, 0)
            self.assertEqual(buffer.numel(), LT.WORKSPACE_BYTES)
            self.assertEqual(buffer.dtype, torch.uint8)
            self.assertNotEqual(buffer.data_ptr(), LT.ensure_workspace(device).data_ptr())
        after = LT.lt_linear(x, w, bias, 0)
        torch.cuda.synchronize(device)
        self.assertTrue(torch.equal(before, inside))
        self.assertTrue(torch.equal(before, after))

    def test_wc4_dual_at_r8(self):
        model = self.model
        device = next(model.parameters()).device
        r = 8
        _, pixels, goals, seeds = B.batch_inputs(12, 47, r)
        inputs = (pixels, goals, seeds)
        with (torch._dynamo.config.patch(recompile_limit=B.BATCH_SWEEP_RECOMPILE_LIMIT),
              mock.patch.dict(B._RUNNER_CACHE, {})):
            dual = B.get_batch_runner(model, WC4_DUAL, r)
            out = dual.request(*inputs)
            again = dual.request(*inputs)
            # (a) each half vs a plain R = 4 runner of the same options on that half's inputs and seeds.
            plain = B.get_batch_runner(model, WC4, 4)
            halves = []
            for start, stop in dual.ranges:
                halves.append(plain.request(pixels[start:stop], goals[start:stop], seeds[start:stop]))
            # (b) one R = 8 runner of the base config.
            single_runner = B.get_batch_runner(model, WC4, r)
            single = single_runner.request(*inputs)
            # (d) informational timing, interleaved.
            for _ in range(2):
                single_runner.request(*inputs)
                dual.request(*inputs)
            single_times = []
            dual_times = []
            for _ in range(5):
                single_times.append(time_requests(single_runner, inputs, device, 3))
                dual_times.append(time_requests(dual, inputs, device, 3))
        self.assertIsInstance(dual, ConcurrentRunner)
        self.assertEqual(tuple(out['actions'].shape), (r, M.HORIZON, M.ACTION_DIM))
        self.assertEqual(tuple(out['cost'].shape), (r,))
        for k in range(len(dual.ranges)):
            start, stop = dual.ranges[k]
            for key in CP.OUTPUT_KEYS:
                diff = float((out[key][start:stop] - halves[k][key]).abs().max())
                print(f'\nwc4_dual part {k} vs plain R=4 {key} max abs diff: {diff:.3e}', flush=True)
                torch.testing.assert_close(out[key][start:stop], halves[k][key], rtol=1e-6, atol=1e-6)
        for key in CP.OUTPUT_KEYS:
            diff = float((out[key] - single[key]).abs().max())
            print(f'wc4_dual vs single R=8 {key} max abs diff: {diff:.3e}', flush=True)
        actions_diff = float((out['actions'] - single['actions']).abs().max())
        self.assertLessEqual(actions_diff, 1e-5)
        # (c) no workspace race: the same inputs give the same plans.
        for key in CP.OUTPUT_KEYS:
            self.assertTrue(torch.equal(out[key], again[key]), key)
        # Private buffers and distinct streams.
        part0 = dual.runners[0]
        part1 = dual.runners[1]
        self.assertNotEqual(part0.lt_workspace.data_ptr(), part1.lt_workspace.data_ptr())
        handles = set()
        for stream in dual.streams + [part0._capture_stream, part1._capture_stream]:
            handles.add(stream.cuda_stream)
        self.assertEqual(len(handles), 4)
        single_ms = statistics.median(single_times)
        dual_ms = statistics.median(dual_times)
        print(f'[t06] R={r}: single {WC4} {single_ms:.1f} ms, dual {WC4_DUAL} {dual_ms:.1f} ms, '
              f'ratio single/dual {single_ms / dual_ms:.3f} (informational)', flush=True)


if __name__ == '__main__':
    unittest.main()
