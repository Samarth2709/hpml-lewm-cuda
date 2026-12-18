"""T03 tests: the graphed image encoder (graph_encoder=True) at batch_size R > 1.

The encoder graph's static input is [2R, 1, 3, 224, 224]: rows 0..R-1 are the R observation images, rows
R..2R-1 the R goal images. The graph writes emb[0:R] into _z and emb[R:2R][:, -1] into _target.

CPU tests (no CUDA needed): the input shape, the image shape checks, the staging layout, the output split,
the batched encode vs the per-image encode (eager, on CPU), that a graph_encoder runner can be made with
batch_size > 1, and that the batch sweep runs graph_encoder configs at R > 1.

Run: cd lewm && python -m unittest test_t03_encoder -v
GPU (CUDA and LEWM_CANDIDATE_TESTS=1): cd lewm && LEWM_CANDIDATE_TESTS=1 python -m unittest test_t03_encoder -v
"""
import contextlib
import io
import os
import types
import unittest
from unittest import mock

import torch

import benchmark as B
import model as M
from cuda_planner import (WholeSearchCUDAGraph, check_image_batch, encoder_input_shape,
                          split_encoder_output)

# The latency best (graphed encoder) and its twin with eager image encodes.
ENC_CONFIG = 'optimized_tree_cuda_cond_enc_merge_lt'
PLAIN_CONFIG = 'optimized_tree_cuda_cond_merge_lt'
TOLERANCE = 1e-5


def fake_cuda_model():
    """Stands in for a model in benchmark.get_runner: only parameters() -> one 'cuda' device is used."""
    param = types.SimpleNamespace(device='cuda:0')
    return types.SimpleNamespace(parameters=lambda: iter([param]))


def numbered_images(batch_size, start):
    """[R, 1, 3, 224, 224] images; image i is filled with the value start + i."""
    images = torch.zeros(batch_size, 1, 3, 224, 224)
    for i in range(batch_size):
        images[i].fill_(start + i)
    return images


def cpu_runner(batch_size):
    """A graph_encoder runner with a CPU static input, enough for _stage_images (no model, no build)."""
    runner = WholeSearchCUDAGraph(None, layout='late', graph_encoder=True, batch_size=batch_size)
    runner._enc_in = torch.zeros(encoder_input_shape(batch_size))
    return runner


class EncoderShapesTest(unittest.TestCase):
    """CPU: the static input shape, the image checks, the staging layout and the output split."""

    def test_encoder_input_shape(self):
        # R = 1 is the original batch of 2.
        self.assertEqual(encoder_input_shape(1), (2, 1, 3, 224, 224))
        self.assertEqual(encoder_input_shape(4), (8, 1, 3, 224, 224))

    def test_check_image_batch_accepts_the_right_shape(self):
        check_image_batch('pixels', torch.zeros(4, 1, 3, 224, 224), 4)
        check_image_batch('goal', torch.zeros(1, 1, 3, 224, 224), 1)

    def test_check_image_batch_rejects_wrong_shapes(self):
        bad_inputs = [
            torch.zeros(3, 1, 3, 224, 224),   # wrong R
            torch.zeros(4, 3, 224, 224),      # no history dimension
            torch.zeros(4, 2, 3, 224, 224),   # two history frames
            torch.zeros(4, 1, 3, 112, 112),   # wrong image size
        ]
        for images in bad_inputs:
            with self.assertRaises(ValueError) as caught:
                check_image_batch('pixels', images, 4)
            message = str(caught.exception)
            self.assertIn('pixels', message)
            self.assertIn('[4, 1, 3, 224, 224]', message)
            self.assertIn(str(list(images.shape)), message)
        with self.assertRaises(ValueError):
            check_image_batch('goal', [[0.0]], 4)

    def test_stage_images_layout(self):
        for r in (1, 2, 4):
            runner = cpu_runner(r)
            pixels = numbered_images(r, 1)
            goal = numbered_images(r, 100)
            runner._stage_images(pixels, goal)
            self.assertEqual(tuple(runner._enc_in.shape), (2 * r, 1, 3, 224, 224))
            # Rows 0..R-1: the observations; rows R..2R-1: the goals.
            self.assertTrue(torch.equal(runner._enc_in[0:r], pixels))
            self.assertTrue(torch.equal(runner._enc_in[r:2 * r], goal))

    def test_stage_images_r1_layout_is_unchanged(self):
        """R = 1: row 0 is the observation and row 1 the goal, as before T03."""
        runner = cpu_runner(1)
        pixels, goal = M.image_pair(12)
        runner._stage_images(pixels, goal)
        self.assertTrue(torch.equal(runner._enc_in[0:1], pixels))
        self.assertTrue(torch.equal(runner._enc_in[1:2], goal))

    def test_stage_images_rejects_wrong_shapes_before_copying(self):
        runner = cpu_runner(4)
        good = numbered_images(4, 1)
        with self.assertRaises(ValueError) as caught:
            runner._stage_images(numbered_images(2, 1), good)
        self.assertIn('pixels', str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            runner._stage_images(good, numbered_images(4, 1)[:, 0])
        self.assertIn('goal', str(caught.exception))
        # Nothing was copied.
        self.assertEqual(float(runner._enc_in.abs().max()), 0.0)

    def test_split_encoder_output(self):
        for r in (1, 3, 4):
            emb = torch.arange(2 * r * 192, dtype=torch.float32).reshape(2 * r, 1, 192)
            z, target = split_encoder_output(emb, r)
            self.assertEqual(tuple(z.shape), (r, 1, 192))
            self.assertEqual(tuple(target.shape), (r, 192))
            self.assertTrue(torch.equal(z, emb[0:r]))
            self.assertTrue(torch.equal(target, emb[r:2 * r, 0]))
        # R = 1: the same rows as the original emb[0:1] / emb[1:2][:, -1].
        emb = torch.randn(2, 1, 192)
        z, target = split_encoder_output(emb, 1)
        self.assertTrue(torch.equal(z, emb[0:1]))
        self.assertTrue(torch.equal(target, emb[1:2][:, -1]))


class GraphEncoderBatchOptionsTest(unittest.TestCase):
    """CPU: the batch_size 1 restriction of graph_encoder is gone (in the runner and in the batch sweep)."""

    def test_runner_with_graph_encoder_accepts_batch_size_above_1(self):
        # The constructor only validates and stores its arguments, so no model is needed.
        for r in (1, 2, 4, 8):
            runner = WholeSearchCUDAGraph(None, layout='late', graph_encoder=True, batch_size=r)
            self.assertTrue(runner.graph_encoder)
            self.assertEqual(runner.batch_size, r)
        options = B.RUNNER_OPTIONS[ENC_CONFIG]
        self.assertTrue(options['graph_encoder'])
        runner = WholeSearchCUDAGraph(None, layout='late', batch_size=4, **options)
        self.assertEqual(runner.batch_size, 4)
        self.assertEqual(runner.rollout_impl, 'fast')

    def test_get_runner_builds_graph_encoder_runner_at_r4(self):
        model = fake_cuda_model()
        with mock.patch.dict(B._RUNNER_CACHE, {}):
            runner = B.get_batch_runner(model, ENC_CONFIG, 4)
            self.assertIs(B.get_runner(model, ENC_CONFIG, 4), runner)
        self.assertIsInstance(runner, WholeSearchCUDAGraph)
        self.assertTrue(runner.graph_encoder)
        self.assertEqual(runner.batch_size, 4)

    def test_twin_configs(self):
        """PLAIN_CONFIG is ENC_CONFIG without the graphed encoder."""
        twin = dict(B.RUNNER_OPTIONS[ENC_CONFIG])
        twin.pop('graph_encoder')
        self.assertEqual(B.RUNNER_OPTIONS[PLAIN_CONFIG], twin)
        self.assertEqual(B.CONFIGS[PLAIN_CONFIG], B.CONFIGS[ENC_CONFIG])
        self.assertTrue(B.uses_graph_encoder(ENC_CONFIG))
        self.assertFalse(B.uses_graph_encoder(PLAIN_CONFIG))

    def test_batch_sweep_runs_graph_encoder_configs_at_r_above_1(self):
        built = []

        class FakeRunner:
            def __init__(self, name, r):
                self.name = name
                self.r = r
                self.calls = 0

            def request(self, pixels, goals, seeds):
                self.calls += 1
                return {'actions': torch.zeros(self.r, M.HORIZON, M.ACTION_DIM)}

        def fake_batch_runner(model, name, r):
            runner = FakeRunner(name, r)
            built.append((name, r))
            return runner

        def fake_run(model, pair, seed, name):
            return {'actions': torch.zeros(1, M.HORIZON, M.ACTION_DIM)}

        fake_pair = (torch.zeros(1, 1, 3, 224, 224), torch.zeros(1, 1, 3, 224, 224))
        configs = [B.BATCHED_BASELINE, ENC_CONFIG, PLAIN_CONFIG]
        with (mock.patch.object(B, 'get_batch_runner', side_effect=fake_batch_runner),
              mock.patch.object(B, 'run', side_effect=fake_run),
              mock.patch.object(B, 'sync'),
              mock.patch.object(B, 'apply_l2_policy'),
              mock.patch.object(M, 'image_pair', return_value=fake_pair),
              contextlib.redirect_stdout(io.StringIO())):
            sweep = B.measure_batch_sweep(object(), 12, 47, configs, [1, 2, 4], 'cuda', repeats=3, warmups=1,
                                          resamples=50)
        self.assertEqual(sweep['configs'], configs)
        self.assertEqual(sweep['failed'], {})
        for r in (1, 2, 4):
            key = str(r)
            self.assertIn((ENC_CONFIG, r), built)
            point = sweep['results'][ENC_CONFIG][key]
            self.assertNotIn('skipped', point)
            self.assertEqual(point['n'], 3)
            self.assertIn(ENC_CONFIG, sweep['speedups_vs_baseline_compiled_batched'][key])
            for order in sweep['orders'][key]:
                self.assertEqual(sorted(order), sorted(configs))


class BatchedEncodeCpuTest(unittest.TestCase):
    """CPU, eager: one encode of the 2R images split like the graph matches the per-image encodes."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def test_batched_encode_matches_per_image_encode(self):
        r = 4
        pairs, pixels, goals, _ = B.batch_inputs(12, 47, r)
        enc_in = torch.cat((pixels, goals), dim=0)
        self.assertEqual(tuple(enc_in.shape), encoder_input_shape(r))
        emb = self.model.encode({'pixels': enc_in})['emb']
        z, target = split_encoder_output(emb, r)
        worst = 0.0
        for i, pair in enumerate(pairs):
            eager_z, eager_target = B.eager_encode(self.model, pair)
            z_diff = float((z[i:i + 1] - eager_z).abs().max())
            target_diff = float((target[i:i + 1] - eager_target).abs().max())
            worst = max(worst, z_diff, target_diff)
        self.assertLessEqual(worst, TOLERANCE)
        # Different scenes give different embeddings (the rows are not all the same image).
        self.assertGreater(float((z[1] - z[0]).abs().max()), 1e-3)
        self.assertGreater(float((target[1] - target[0]).abs().max()), 1e-3)


@unittest.skipUnless(torch.cuda.is_available() and os.environ.get('LEWM_CANDIDATE_TESTS') == '1',
                     'needs CUDA and LEWM_CANDIDATE_TESTS=1')
class GraphEncoderBatchCudaTest(unittest.TestCase):
    """T03 on CUDA: the graphed encoder at R = 4 vs eager encodes, and the latency best vs its twin at R = 4.

    The runners are shared by the tests of this class (a private runner cache).
    """

    @classmethod
    def setUpClass(cls):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # This class builds 4 runners; raise Dynamo's per-code-object limit as the batch sweep does.
        cls.limit_patch = torch._dynamo.config.patch(recompile_limit=B.BATCH_SWEEP_RECOMPILE_LIMIT)
        cls.limit_patch.__enter__()
        cls.cache_patch = mock.patch.dict(B._RUNNER_CACHE, {})
        cls.cache_patch.start()
        cls.model = M.load_model('cuda')
        cls.pairs, cls.pixels, cls.goals, cls.seeds = B.batch_inputs(12, 47, 4)

    @classmethod
    def tearDownClass(cls):
        cls.cache_patch.stop()
        cls.limit_patch.__exit__(None, None, None)

    def test_encode_only_r4_matches_eager_per_image(self):
        runner = B.get_runner(self.model, ENC_CONFIG, 4)
        z, target = runner.encode_only(self.pixels, self.goals)
        self.assertEqual(tuple(runner._enc_in.shape), (8, 1, 3, 224, 224))
        self.assertEqual(tuple(z.shape), (4, 1, 192))
        self.assertEqual(tuple(target.shape), (4, 192))
        diffs = []
        for i, pair in enumerate(self.pairs):
            eager_z, eager_target = B.eager_encode(self.model, pair)
            z_diff = float((z[i:i + 1] - eager_z).abs().max())
            target_diff = float((target[i:i + 1] - eager_target).abs().max())
            diffs.append((z_diff, target_diff))
        print(f'\nR=4 graphed encode vs eager per-image (z, target) max abs: {diffs}', flush=True)
        for z_diff, target_diff in diffs:
            self.assertLessEqual(z_diff, TOLERANCE)
            self.assertLessEqual(target_diff, TOLERANCE)

    def test_r4_graph_encoder_matches_eager_encoder_twin(self):
        inputs = (self.pixels, self.goals, self.seeds)
        enc = B.get_runner(self.model, ENC_CONFIG, 4).request(*inputs)
        plain = B.get_runner(self.model, PLAIN_CONFIG, 4).request(*inputs)
        self.assertEqual(tuple(enc['actions'].shape), (4, M.HORIZON, M.ACTION_DIM))
        print(f'\nR=4 {ENC_CONFIG} vs {PLAIN_CONFIG} max abs: {B.max_diff(enc, plain)}', flush=True)
        torch.testing.assert_close(enc['actions'], plain['actions'], rtol=0, atol=TOLERANCE)
        # The roots are different requests.
        self.assertGreater(float((enc['actions'][1] - enc['actions'][0]).abs().max()), 1e-3)
        # Every root matches the single-request plan of its own scene and seed.
        for i, pair in enumerate(self.pairs):
            single = B.run(self.model, pair, self.seeds[i], ENC_CONFIG)
            diff = float((enc['actions'][i:i + 1] - single['actions']).abs().max())
            print(f'root {i} vs single-request {ENC_CONFIG}: {diff:.3e}', flush=True)
            self.assertLessEqual(diff, TOLERANCE)

    def test_r1_runner_matches_single_request_config(self):
        pair = self.pairs[0]
        seed = self.seeds[0]
        single = B.run(self.model, pair, seed, ENC_CONFIG)
        runner = B.get_runner(self.model, ENC_CONFIG, 1)
        # R = 1 keeps the original batch of 2.
        self.assertEqual(tuple(runner._enc_in.shape), (2, 1, 3, 224, 224))
        again = runner.request(*pair, [seed])
        for key in ('actions', 'std', 'cost'):
            self.assertTrue(torch.equal(single[key], again[key]), key)
        z, target = runner.encode_only(*pair)
        eager_z, eager_target = B.eager_encode(self.model, pair)
        self.assertLessEqual(float((z - eager_z).abs().max()), TOLERANCE)
        self.assertLessEqual(float((target - eager_target).abs().max()), TOLERANCE)
        twin = B.run(self.model, pair, seed, PLAIN_CONFIG)
        torch.testing.assert_close(single['actions'], twin['actions'], rtol=0, atol=TOLERANCE)


if __name__ == '__main__':
    unittest.main()
