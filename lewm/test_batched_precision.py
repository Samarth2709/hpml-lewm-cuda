"""Root ordering and independent seeds for the opt-in safe-BF16 serving comparison.

Run: cd lewm && python -m pytest test_batched_precision.py -q
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B
import cuda_planner as C
import model as M
import precision_track as PT
import throughput as T


class BatchedPrecisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = M.load_model('cpu')

    def runner(self, roots):
        return PT.CompiledPrecisionCUDARunner(self.model, precision='bf16', keep_head_fp32=True,
                                              max_rounds=20, batch_size=roots)

    def test_twenty_rounds_match_separate_random_streams(self):
        seeds = [19, 5, 19, 1003]
        def noise_for(seed_list):
            runner = self.runner(len(seed_list))
            runner._noise = torch.empty(20, len(seed_list), M.CANDIDATES, M.HORIZON, M.ACTION_DIM)
            C.fill_request_noise(runner, seed_list, 'cpu')
            return runner._noise
        per_root = torch.cat([noise_for([seed]) for seed in seeds], dim=1)
        self.assertTrue(torch.equal(noise_for(seeds), per_root))
        self.assertTrue(torch.equal(noise_for(seeds[::-1]).flip(1), per_root))
        with self.assertRaisesRegex(ValueError, 'expected 4 seeds'):
            C.fill_request_noise(self.runner(4), [1, 2], 'cpu')

    def test_seed_iterables_and_scalar_seeds(self):
        for seeds in (range(9, 13), np.arange(9, 13), torch.arange(9, 13), iter(range(9, 13)),
                      np.int64(9), np.array(9), torch.tensor(9), 9, '9'):
            with self.subTest(type=type(seeds)):
                self.assertEqual(C.batch_seeds(seeds, 4), [9, 10, 11, 12])
        for seeds in (np.array([9]), torch.tensor([9]), range(9, 10)):
            with self.assertRaisesRegex(ValueError, 'expected 4 seeds'):
                C.batch_seeds(seeds, 4)

    @torch.inference_mode()
    def test_permuting_distinct_image_pairs_and_seeds_permutes_the_round(self):
        runner = self.runner(2)
        first, second = M.image_pair(6), M.image_pair(12)
        pixels = torch.cat([first[0], second[0]])
        goals = torch.cat([first[1], second[1]])
        self.assertFalse(torch.equal(pixels[0], pixels[1]))
        self.assertFalse(torch.equal(goals[0], goals[1]))
        def latents(observation, goal, seeds):
            return observation, goal, seeds
        with patch.object(runner, 'request_latents', side_effect=latents):
            z, target, seeds = runner.request(pixels, goals, [73, 17])
            zr, tr, sr = runner.request(pixels.flip(0), goals.flip(0), seeds[::-1])
        self.assertEqual(sr, seeds[::-1])
        torch.testing.assert_close(zr.flip(0), z, rtol=0, atol=0)
        torch.testing.assert_close(tr.flip(0), target, rtol=0, atol=0)
        runner._noise = torch.empty(20, 2, M.CANDIDATES, M.HORIZON, M.ACTION_DIM)
        C.fill_request_noise(runner, seeds, 'cpu')
        step = runner._make_round(torch.device('cpu'))
        mean = torch.zeros(2, M.HORIZON, M.ACTION_DIM)
        std = torch.ones_like(mean)
        forward = step(z, target, mean, std, runner._noise[0])
        C.fill_request_noise(runner, sr, 'cpu')
        reverse = step(zr, tr, mean, std, runner._noise[0])
        for original, permuted in zip(forward, reverse):
            torch.testing.assert_close(original, permuted.flip(0), rtol=0, atol=0)
        self.assertFalse(torch.equal(forward[0][0], forward[0][1]))

    def test_serving_policy_matches_parent(self):
        self.assertEqual(B.single_request_twin(B.PRECISION_SERVING_SERIAL), 'fast_search_bf16_safe')
        self.assertEqual(B.single_request_twin(B.PRECISION_SERVING_BATCHED), 'fast_search_bf16_safe')
        self.assertEqual(B.single_request_twin(B.PRECISION_SERVING_STREAMS), 'fast_search_bf16_safe')
        self.assertEqual(B.batch_sweep_configs(list(B.BATCH_ONLY_CONFIGS)), list(B.BATCH_ONLY_CONFIGS))

    def test_combined_streams_use_single_hoisted_thirty_round_parent(self):
        model = Mock()
        model.parameters.side_effect = lambda: iter([Mock(device='cuda:0')])
        with patch.object(B, '_RUNNER_CACHE', {}):
            serial = B.get_batch_runner(model, B.HOIST_SERVING_SERIAL, 2)
            streams = B.get_batch_runner(model, B.HOIST_SERVING_STREAMS, 2)
            other = B.get_batch_runner(model, B.PRECISION_SERVING_SERIAL, 2)
        self.assertIsNot(other.runner, serial.runner)
        self.assertFalse(other.runner.hoist_merge)
        self.assertEqual(other.runner.max_rounds, 20)
        self.assertIs(streams.source, serial.runner)
        self.assertEqual(B.single_request_twin(B.HOIST_SERVING_STREAMS), B.HOIST_SERVING_POLICY)
        self.assertEqual(T.check_layout(B.HOIST_SERVING_STREAMS), 'late')
        self.assertTrue(serial.require_compile)
        self.assertFalse(serial.runner.require_compile)
        for part in [serial.runner, *streams.runners]:
            self.assertTrue(part.hoist_merge)
            self.assertTrue(part.keep_head_fp32)
            self.assertEqual(part.max_rounds, 30)
            self.assertEqual(part.batch_size, 1)

    def test_serial_control_reuses_canonical_runner_in_both_build_orders(self):
        model = Mock()
        model.parameters.side_effect = lambda: iter([Mock(device='cuda:0')])
        for parent, serial_name in ((B.HOIST_SERVING_POLICY, B.HOIST_SERVING_SERIAL),
                                    (B.PRECISION_SERVING_POLICY, B.PRECISION_SERVING_SERIAL)):
            for canonical_first in (False, True):
                with self.subTest(parent=parent, canonical_first=canonical_first), patch.object(B, '_RUNNER_CACHE', {}), \
                     patch.object(PT.CompiledPrecisionCUDARunner, 'request', autospec=True) as call, \
                     patch.object(B, 'apply_l2_policy'):
                    if canonical_first:
                        B.run(model, (None, None), 42, parent)
                    serial = B.get_batch_runner(model, serial_name, 2)
                    B.run(model, (None, None), 43, parent)
                    self.assertIs(call.call_args.args[0], serial.runner)
                    self.assertIs(serial.runner, B._RUNNER_CACHE[(id(model), parent, 1)])
                    self.assertFalse(serial.runner.require_compile)
                    self.assertTrue(serial.require_compile)
                    self.assertEqual(B.get_batch_runner(model, serial_name, 4).runner, serial.runner)

    def test_experimental_serial_control_rejects_canonical_eager_fallback(self):
        pixels = torch.zeros(2, 1, 3, 224, 224)
        source = self.runner(1)
        plan = {'actions': torch.zeros(1, 5, 10), 'std': torch.zeros(1, 5, 10), 'cost': torch.zeros(1)}
        serial = B.SerialPrecisionRequests(source, 2, require_compile=True)
        with patch.object(source, 'request', return_value=plan):
            with self.assertRaisesRegex(RuntimeError, 'canonical R1 round to compile'):
                serial.request(pixels, pixels, [42, 43])
            self.assertFalse(source.require_compile)
            source.used_compile = True
            self.assertEqual(serial.request(pixels, pixels, [42, 43])['actions'].shape[0], 2)

    def test_stream_parts_share_only_the_source_round(self):
        source = self.runner(1)
        source._graph = object()
        source._compiled_round = object()
        source.used_compile = True
        source._z = torch.zeros(1, 1, 192)
        source._target = torch.zeros(1, 192)
        with self.assertRaisesRegex(ValueError, 'exactly two'):
            B.ConcurrentPrecisionRequests(source, 4)
        runner = B.ConcurrentPrecisionRequests(source, 2)
        self.assertIsNot(runner.runners[0], runner.runners[1])
        for part in runner.runners:
            part._capture_stream = object()
            with patch.object(part, '_build') as build:
                part.ensure_built()
            build.assert_called_once_with(source._z, source._target, compiled_round=source._compiled_round,
                                          capture_stream=part._capture_stream)
        self.assertIsNot(runner.runners[0]._capture_stream, runner.runners[1]._capture_stream)

    def test_stream_launches_precede_either_host_read(self):
        runner = B.ConcurrentPrecisionRequests(self.runner(1), 2)
        calls = []
        def record_launch(part, pixels, goals, seed):
            calls.append(('launch', part, int(pixels.flatten()[0]), int(goals.flatten()[0]), seed[0]))
        def read(part):
            calls.append(('read', part))
            return {field: torch.tensor([part]) for field in ('actions', 'std', 'cost')}
        for i, part in enumerate(runner.runners):
            part.ensure_built = Mock()
            part.launch = lambda *args, part_id=i: record_launch(part_id, *args)
            part.outputs = lambda part_id=i: read(part_id)
        pixels = torch.arange(2).reshape(2, 1, 1, 1, 1).expand(2, 1, 3, 224, 224)
        out = runner.request(pixels, pixels + 5, iter([71, 17]))
        self.assertEqual(calls, [('launch', 0, 0, 5, 71), ('launch', 1, 1, 6, 17), ('read', 0), ('read', 1)])
        for value in out.values():
            self.assertEqual(value.tolist(), [0, 1])

    def test_streams_reject_correct_actions_with_changed_cost(self):
        name = B.PRECISION_SERVING_STREAMS
        args = Mock(single_truth=B.PRECISION_SERVING_POLICY, exact_tolerance=1e-5)
        output = {field: torch.zeros(2) for field in ('actions', 'std', 'cost')}
        truth = [{field: value[i:i+1].clone() for field, value in output.items()} for i in range(2)]
        truth[1]['cost'][0] = 0.01
        checks = {}
        point = {'batch_size': 2, 'checks': {name: {'per_scene': {'0': checks}}}}
        with patch.object(T, 'compute_truth_plans', return_value=(truth, None)):
            T.single_truth_root_checks(None, point, 0, {name: (output, 0)}, [], [], [name], args, {})
        self.assertFalse(checks['all_root_fields_within_tolerance'])
        self.assertEqual(checks['roots_over_tolerance_vs_single_truth'], [])
        self.assertGreater(checks['per_root_field_diffs_vs_single_truth']['cost'][1], args.exact_tolerance)

