"""Tests for the throughput measurement tools (T01).

CPU: throughput.py argument parsing, paired speedup ratios, the Markdown report, one batch size with fake runners
(a failing config and the sustained run included), the probe mode and --check-roots-single; the '_r<R>' output
names; profile_request's batched request and stage split vs the R = 1 chain of each root; analyze_profile and
kernels_per_round on synthetic files; nsys_step.sh / ncu_step.sh with fake executables.
GPU (CUDA and LEWM_CANDIDATE_TESTS=1): throughput.py end to end at R = 1 and 2, and profile_request.py
--mode components / stages --batch-size 2.

Run: cd lewm && python -m unittest test_throughput -v
GPU: cd lewm && LEWM_CANDIDATE_TESTS=1 python -m unittest test_throughput.ThroughputGpuTest -v
"""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
import benchmark as B
import lt_gemm as LT
import model as M
import optimized as O
import profile_request as P
import throughput as T

LEWM_DIR = Path(__file__).resolve().parent
REPO_ROOT = LEWM_DIR.parent
PROFILING_DIR = REPO_ROOT / 'tools' / 'profiling'
REFERENCE = 'optimized_tree_cuda_cond_merge_lt'
ENCODER_CONFIG = 'optimized_tree_cuda_cond_enc_merge_lt'  # graph_encoder: every R since T03
GPU_TESTS = torch.cuda.is_available() and os.environ.get('LEWM_CANDIDATE_TESTS') == '1'


def load_profiling_module(name):
    """Import tools/profiling/<name>.py (registered in sys.modules so kernels_per_round finds analyze_profile)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PROFILING_DIR / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse(*words):
    return T.parse_args(['--output', 'out/tp.json'] + list(words))


# --------------------------------------------------------------------------------------------------
# throughput.py: arguments, names, pooled ratios, Markdown
# --------------------------------------------------------------------------------------------------

class ThroughputArgsTest(unittest.TestCase):
    def test_defaults(self):
        args = parse()
        self.assertEqual(args.device, 'cuda')
        self.assertEqual(args.configs, [B.BATCHED_BASELINE, REFERENCE])
        self.assertEqual(args.reference, REFERENCE)
        self.assertEqual(args.baseline, B.BATCHED_BASELINE)
        self.assertEqual(args.scenes, [12])
        self.assertEqual((args.seed, args.repeats, args.warmups), (47, 15, 2))
        self.assertEqual(args.bootstrap_resamples, 10000)
        self.assertEqual(args.recompile_limit, B.BATCH_SWEEP_RECOMPILE_LIMIT)
        self.assertEqual(args.sustained_seconds, 0.0)
        self.assertTrue(args.check_roots)
        self.assertFalse(args.check_roots_single)
        self.assertEqual(args.single_truth, 'optimized_tree_cuda_cond_enc_merge_lt')
        self.assertEqual(args.exact_tolerance, 1e-5)
        self.assertIsNone(args.probe_max_r)
        self.assertEqual(args.output, Path('out/tp.json'))

    def test_options(self):
        args = parse('--configs', 'optimized_tree_cuda', REFERENCE, 'optimized_tree_cuda', '--batch-sizes', '1', '2',
                     '2', '8', '--scenes', '12', '3', '--repeats', '2', '--warmups', '1', '--no-check-roots',
                     '--sustained-seconds', '30', '--baseline', 'optimized_tree_cuda', '--recompile-limit', '128')
        self.assertEqual(args.configs, ['optimized_tree_cuda', REFERENCE])  # repeats removed, order kept
        self.assertEqual(args.batch_sizes, [1, 2, 8])
        self.assertEqual(args.scenes, [12, 3])
        self.assertFalse(args.check_roots)
        self.assertEqual(args.sustained_seconds, 30.0)
        self.assertEqual(args.baseline, 'optimized_tree_cuda')
        self.assertEqual(args.recompile_limit, 128)
        self.assertEqual(parse('--probe-max-r', '8', '16', '32').probe_max_r, [8, 16, 32])
        args = parse('--check-roots-single', '--single-truth', 'optimized_tree_cuda', '--exact-tolerance', '1e-4')
        self.assertTrue(args.check_roots_single)
        self.assertEqual(args.single_truth, 'optimized_tree_cuda')
        self.assertEqual(args.exact_tolerance, 1e-4)

    def test_choices_and_errors(self):
        choices = T.sweep_choices()
        self.assertEqual(choices[0], B.BATCHED_BASELINE)
        self.assertIn(REFERENCE, choices)
        self.assertIn(ENCODER_CONFIG, choices)
        self.assertNotIn('baseline_compiled', choices)  # not a batch-sweep config
        self.assertNotIn('optimized_tree', choices)
        bad = [['--configs', 'baseline'], ['--batch-sizes', '0'], ['--repeats', '0'], ['--warmups', '-1'],
               ['--scenes', '24'], ['--sustained-seconds', '-1'], ['--probe-max-r', '0'],
               ['--exact-tolerance', '-1'], ['--single-truth', 'not_a_config']]
        for words in bad:
            with self.subTest(words=words):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse(*words)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            T.parse_args([])  # --output is required

    def test_main_needs_cuda(self):
        if torch.cuda.is_available():
            self.skipTest('CUDA is available')
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(T.main(['--output', 'unused.json']), 2)


class OutputNamesTest(unittest.TestCase):
    def test_profile_request_names(self):
        for name in ('profile_components.json', 'nvidia_smi_components.csv', 'profile_stages.json',
                     'profile_nsys_optimized_tree_cuda.json', 'profile_ncu_optimized_tree_cuda.json'):
            self.assertEqual(P.batch_file_name(name, 1), name)  # R = 1 unchanged
        self.assertEqual(P.batch_file_name('profile_components.json', 8), 'profile_components_r8.json')
        self.assertEqual(P.batch_file_name('nvidia_smi_components.csv', 8), 'nvidia_smi_components_r8.csv')
        self.assertEqual(P.batch_file_name('profile_stages.json', 2), 'profile_stages_r2.json')
        self.assertEqual(P.batch_file_name(f'profile_nsys_{REFERENCE}.json', 16), f'profile_nsys_{REFERENCE}_r16.json')
        self.assertEqual(P.batch_file_name(f'profile_ncu_{REFERENCE}.json', 4), f'profile_ncu_{REFERENCE}_r4.json')

    def test_analyze_profile_names(self):
        A = load_profiling_module('analyze_profile')
        self.assertEqual(A.batch_tail(1), '')
        self.assertEqual(A.batch_tail(8), '_r8')
        for r in (1, 2, 8, 32):
            for name in ('profile_components.json', 'profile_stages.json', 'profile_nsys_x.json'):
                self.assertEqual(A.batch_file_name(name, r), P.batch_file_name(name, r))
        self.assertEqual(A.csv_batch_size(f'nsys_{REFERENCE}_cuda_gpu_trace.csv'), 1)
        self.assertEqual(A.csv_batch_size(f'nsys_{REFERENCE}_r8_cuda_gpu_trace.csv'), 8)
        self.assertEqual(A.csv_batch_size(f'nsys_{REFERENCE}_r16_nvtx_pushpop_trace.csv'), 16)
        self.assertEqual(A.csv_batch_size(f'ncu_{REFERENCE}_raw.csv'), 1)
        self.assertEqual(A.csv_batch_size(f'ncu_{REFERENCE}_r4_raw.csv'), 4)

    def test_throughput_names(self):
        self.assertEqual(T.markdown_path(Path('res/tp_main.json')), Path('res/tp_main.md'))
        self.assertEqual(T.sustained_csv_path(Path('res/tp_main.json'), REFERENCE, 8),
                         Path(f'res/tp_main_smi_{REFERENCE}_r8.csv'))


def synthetic_scene_samples():
    """Two scenes x 4 repeats. Each repeat has its own load level (shared by both configs: paired); 'fast' takes
    exactly half of 'base' in every repeat, 'slow' 1.25x. 'partial' only ran scene 12."""
    levels = {'12': [100.0, 180.0, 120.0, 160.0], '3': [140.0, 110.0, 200.0, 130.0]}
    samples = {}
    for scene, values in levels.items():
        samples[scene] = {'base': list(values),
                          'fast': [v / 2 for v in values],
                          'slow': [v * 1.25 for v in values]}
    samples['12']['partial'] = [10.0, 10.0, 10.0, 10.0]
    return samples


class PooledRatioTest(unittest.TestCase):
    def test_pooling_keeps_scene_order_and_pairs(self):
        samples = synthetic_scene_samples()
        scenes = ['12', '3']
        configs = ['base', 'fast', 'slow', 'partial']
        self.assertEqual(T.complete_configs(samples, scenes, configs), ['base', 'fast', 'slow'])
        pooled = T.pool_samples(samples, scenes, ['base', 'fast'])
        self.assertEqual(pooled['base'], [100.0, 180.0, 120.0, 160.0, 140.0, 110.0, 200.0, 130.0])
        self.assertEqual(pooled['fast'], [v / 2 for v in pooled['base']])  # repeat j of scene s stays paired

    def test_known_ratios(self):
        samples = synthetic_scene_samples()
        point = T.pooled_point(samples, ['12', '3'], ['base', 'fast', 'slow', 'partial'], 4, 'base', 'fast', 500)
        self.assertEqual(list(point), ['base', 'fast', 'slow'])  # 'partial' is not pooled
        fast = point['fast']
        self.assertEqual(fast['n'], 8)
        self.assertEqual(fast['scenes'], ['12', '3'])
        self.assertEqual(fast['p50_ms'], fast['median_ms'])
        self.assertAlmostEqual(fast['ms_per_request'], fast['median_ms'] / 4)
        self.assertAlmostEqual(fast['throughput_req_s'], 4 / (fast['median_ms'] / 1e3))
        # Paired samples with an exact per-repeat ratio: every bootstrap resample gives the same ratio.
        self.assertAlmostEqual(fast['vs_baseline']['ratio'], 2.0)
        self.assertAlmostEqual(fast['vs_baseline']['ci'][0], 2.0)
        self.assertAlmostEqual(fast['vs_baseline']['ci'][1], 2.0)
        self.assertAlmostEqual(point['slow']['vs_baseline']['ratio'], 0.8)  # < 1: fewer requests/s
        self.assertAlmostEqual(point['slow']['vs_reference']['ratio'], 0.4)
        self.assertAlmostEqual(point['fast']['vs_reference']['ratio'], 1.0)
        self.assertAlmostEqual(point['base']['vs_baseline']['ratio'], 1.0)
        # Ratio = req/s(this) / req/s(other) because R is the same.
        self.assertAlmostEqual(fast['vs_baseline']['ratio'],
                               fast['throughput_req_s'] / point['base']['throughput_req_s'])

    def test_unpaired_samples_widen_the_interval(self):
        """Shuffling one config's samples breaks the pairing: the CI is no longer the exact ratio."""
        samples = synthetic_scene_samples()
        samples['12']['fast'] = list(reversed(samples['12']['fast']))
        point = T.pooled_point(samples, ['12', '3'], ['base', 'fast'], 1, 'base', None, 500)
        ci = point['fast']['vs_baseline']['ci']
        self.assertLess(ci[0], ci[1])

    def test_missing_baseline_or_reference_is_null(self):
        samples = synthetic_scene_samples()
        point = T.pooled_point(samples, ['12', '3'], ['fast', 'slow'], 2, 'base', 'missing', 200)
        for name in ('fast', 'slow'):
            self.assertIsNone(point[name]['vs_baseline'])  # 'base' not among the configs
            self.assertIsNone(point[name]['vs_reference'])
        # A baseline that ran only some scenes (failed later) is not pooled either.
        point = T.pooled_point(samples, ['12', '3'], ['partial', 'fast'], 2, 'partial', None, 200)
        self.assertEqual(list(point), ['fast'])
        self.assertIsNone(point['fast']['vs_baseline'])

    def test_root_differences_and_max(self):
        a = torch.zeros(3, 5, 10)
        b = torch.zeros(3, 5, 10)
        b[1, 2, 3] = 0.5
        b[2, 0, 0] = -0.25
        self.assertEqual(T.root_differences(a, b), [0.0, 0.5, 0.25])
        self.assertIsNone(T.max_or_none([None, None]))
        self.assertEqual(T.max_or_none([None, 1.0, 3.0]), 3.0)


def synthetic_report():
    samples = synthetic_scene_samples()
    pooled = T.pooled_point(samples, ['12', '3'], ['base', 'fast'], 2, 'base', 'ref', 200)
    point = dict(
        batch_size=2,
        pooled=pooled,
        checks={'base': {'roots_max_abs_diff_vs_reference': None},
                'fast': {'roots_max_abs_diff_vs_reference': 0.0}},
        memory={'base': {'peak_allocated_mib': 1234.4}, 'fast': {'peak_allocated_mib': None}},
        sustained={'fast': dict(sustained_req_s=12.345, mean_power_w=60.0, max_power_w=70.5, mean_sm_clock_mhz=1800.0,
                                mean_gpu_util_pct=99.0, energy_j_per_request=4.8601),
                   'base': dict(error="RuntimeError('boom')")},
    )
    return dict(note=T.NOTE, ratio_note=T.RATIO_NOTE, configs=['base', 'fast', 'ref'], scenes=[12, 3],
                seed=47, repeats=4, warmups=1, baseline='base', reference='ref', points={'2': point},
                failed={'ref': {'2': dict(error="OutOfMemoryError('CUDA out of memory')", scene=3, stage='cold_start')},
                        'other': {'4': dict(error='x', scene=12, stage='timed')}})


class MarkdownTest(unittest.TestCase):
    def test_point_table(self):
        report = synthetic_report()
        md = T.markdown_report(report)
        self.assertIn('# Throughput (requests served together)', md)
        self.assertIn(T.NOTE, md)
        self.assertIn('### R = 2 (2 planning requests per batched request)', md)
        self.assertIn('| Config | Batch p50 ms | p95 ms | ms/request | req/s | vs base [95% CI] | vs ref [95% CI] | '
                      'Roots diff vs reference | Peak MiB |', md)
        fast = report['points']['2']['pooled']['fast']
        row = (f"| fast | {fast['p50_ms']:.1f} | {fast['p95_ms']:.1f} | {fast['ms_per_request']:.2f} | "
               f"{fast['throughput_req_s']:.2f} | 2.00x [2.00, 2.00] | — | 0.00e+00 | — |")
        self.assertIn(row, md)
        self.assertIn('| 1.00x [1.00, 1.00] | — | — | 1234 |', md)  # base row
        self.assertNotIn('Skipped', md)  # no config is skipped any more (T03)
        self.assertIn("Failed: `ref` at scene 3 (cold_start): OutOfMemoryError('CUDA out of memory')", md)
        self.assertNotIn('`other`', md)  # failed at another R
        self.assertIn('| fast | 12.35 | 60.0 | 70.5 | 1800 | 99.0 | 4.860 |', md)
        self.assertIn("| base | failed: RuntimeError('boom') | | | | | |", md)

    def test_single_truth_column(self):
        report = synthetic_report()
        point = report['points']['2']
        point['checks']['base'].update(roots_single_truth='truth', roots_max_abs_diff_vs_single_truth=None,
                                       roots_over_tolerance_vs_single_truth={},
                                       roots_vs_single_truth_reason="tree layout None differs from 'late'")
        point['checks']['fast'].update(roots_single_truth='truth', roots_max_abs_diff_vs_single_truth=4.2e-2,
                                       roots_over_tolerance_vs_single_truth={'12': [9, 11], '3': [1]},
                                       roots_vs_single_truth_reason=None)
        self.assertNotIn('single truth', T.markdown_report(report))  # option off: no column
        report.update(check_roots_single=True, single_truth='truth', exact_tolerance=1e-5)
        md = T.markdown_report(report)
        self.assertIn('| Roots diff vs reference | Roots diff vs single truth | Peak MiB |', md)
        self.assertIn('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|', md)
        self.assertIn('| 0.00e+00 | 4.20e-02 (3 roots over tol.) | — |', md)  # fast row
        self.assertIn('| — | n/a | 1234 |', md)  # base row: layout mismatch
        self.assertIn('single-request (R = 1) plan of `truth`', md)
        self.assertIn('1e-05', md)
        self.assertEqual(T.single_truth_cell({}), '—')
        self.assertEqual(T.single_truth_cell({'roots_max_abs_diff_vs_single_truth': 0.0,
                                              'roots_over_tolerance_vs_single_truth': {'12': []}}), '0.00e+00')

    def test_probe_markdown(self):
        report = dict(note='probe', results={'a': [dict(batch_size=8, ok=True, error=None, build_and_first_request_s=3.21,
                                                        peak_allocated_mib=1000.0, reserved_mib=1200.0),
                                                   dict(batch_size=16, ok=False, error='OOM',
                                                        build_and_first_request_s=1.0, peak_allocated_mib=None,
                                                        reserved_mib=None)]},
                      max_ok_r={'a': 8})
        md = T.probe_markdown(report)
        self.assertIn('| a | 8 | True | 3.2 | 1000 | 1200 |  |', md)
        self.assertIn('| a | 16 | False | 1.0 | — | — | OOM |', md)
        self.assertIn('- `a`: largest working R = 8', md)


# --------------------------------------------------------------------------------------------------
# throughput.py with fake runners (no GPU)
# --------------------------------------------------------------------------------------------------

class FakeRunner:
    """Batched runner stand-in: the plan of root i is (offset + scene of root i + root_noise[i]) everywhere."""

    def __init__(self, name, r, offset, fail_on_call=None, root_noise=None):
        self.name = name
        self.r = r
        self.offset = offset
        self.calls = 0
        self.fail_on_call = fail_on_call
        self.root_noise = root_noise or {}

    def request(self, pixels, goals, seeds):
        self.calls += 1
        if self.fail_on_call is not None and self.calls >= self.fail_on_call:
            raise torch.cuda.OutOfMemoryError('CUDA out of memory (fake)')
        actions = torch.zeros(self.r, M.HORIZON, M.ACTION_DIM)
        for i in range(self.r):
            actions[i] = self.offset + float(pixels[i].flatten()[0]) + self.root_noise.get(i, 0.0)
        return {'actions': actions, 'std': torch.ones_like(actions), 'cost': torch.zeros(self.r)}


def fake_image_pair(scene):
    """Images whose first pixel is the scene number (so fake plans depend on the scene)."""
    pixels = torch.full((1, 1, 3, 2, 2), float(scene))
    return pixels, pixels.clone()


class FakeWorld:
    """Patches benchmark so throughput.py runs with FakeRunners. offsets: {config: plan offset vs the reference}."""

    def __init__(self, offsets, fail=None, root_noise=None):
        self.offsets = offsets
        self.fail = fail or {}  # {(config, r): 'build' or call number that raises}
        self.root_noise = root_noise or {}  # {config: {root index: extra plan offset of that root}}
        self.created = []
        self.twin_calls = []
        self.dropped = []

    def get_batch_runner(self, model, name, r):
        mode = self.fail.get((name, r))
        if mode == 'build':
            raise torch.cuda.OutOfMemoryError('CUDA out of memory (fake build)')
        for runner in self.created:
            if runner.name == name and runner.r == r:
                return runner
        runner = FakeRunner(name, r, self.offsets[name], fail_on_call=mode if isinstance(mode, int) else None,
                            root_noise=self.root_noise.get(name))
        self.created.append(runner)
        return runner

    def run(self, model, pair, seed, name):
        if self.fail.get(('twin', name)):
            raise RuntimeError(f'fake twin failure of {name}')
        self.twin_calls.append((name, float(pair[0].flatten()[0]), seed))
        offset = self.offsets.get(name, 0.0)
        if name == 'baseline_compiled':
            offset = self.offsets[B.BATCHED_BASELINE] + 1e-3  # the twin differs slightly from root 0
        return {'actions': torch.full((1, M.HORIZON, M.ACTION_DIM), offset + float(pair[0].flatten()[0]))}

    def drop_runner(self, model, name, r):
        self.dropped.append((name, r))
        return True

    @contextlib.contextmanager
    def patched(self):
        with (mock.patch.object(B, 'get_batch_runner', side_effect=self.get_batch_runner),
              mock.patch.object(B, 'run', side_effect=self.run),
              mock.patch.object(B, 'drop_runner', side_effect=self.drop_runner),
              mock.patch.object(B, 'sync'),
              mock.patch.object(B, 'apply_l2_policy'),
              mock.patch.object(M, 'image_pair', side_effect=fake_image_pair),
              contextlib.redirect_stdout(io.StringIO())):
            yield


class FakeRunnerThroughputTest(unittest.TestCase):
    CONFIGS = [B.BATCHED_BASELINE, 'optimized_tree_cuda', REFERENCE, ENCODER_CONFIG]
    OFFSETS = {B.BATCHED_BASELINE: 0.5, 'optimized_tree_cuda': 0.0, REFERENCE: 0.0, ENCODER_CONFIG: 0.0}

    def args(self, output, *extra):
        words = ['--configs'] + self.CONFIGS + ['--batch-sizes', '1', '2', '--scenes', '12', '3', '--repeats', '3',
                                                 '--warmups', '1', '--bootstrap-resamples', '50', '--output', str(output)]
        return T.parse_args(words + list(extra))

    def test_root_permutation_records_tolerance_failures(self):
        world = FakeWorld(self.OFFSETS, root_noise={REFERENCE: {0: 0.125}})
        with tempfile.TemporaryDirectory() as tmp, world.patched():
            args = self.args(Path(tmp) / 'permutation.json', '--check-permutation')
            point = T.measure_batch_size(object(), 2, args, {}, {})
        bad = point['checks'][REFERENCE]['per_scene']['12']
        self.assertEqual(bad['permuted_root_max_abs_diff']['actions'], 0.125)
        self.assertFalse(bad['permuted_root_within_tolerance'])
        good = point['checks'][ENCODER_CONFIG]['per_scene']['12']
        self.assertTrue(good['permuted_root_within_tolerance'])
        self.assertEqual(good['permuted_root_tolerance'], args.exact_tolerance)

    def test_one_batch_size(self):
        world = FakeWorld(self.OFFSETS, fail={('optimized_tree_cuda', 2): 4})  # fails on its 4th call at R = 2
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(Path(tmp) / 'tp.json')
            failed = {}
            twin_cache = {}
            with world.patched():
                point1 = T.measure_batch_size(object(), 1, args, failed, twin_cache)
                point2 = T.measure_batch_size(object(), 2, args, failed, twin_cache)
        json.dumps(point1)
        json.dumps(point2)
        # R = 1: all four configs, two scenes, 3 paired repeats each in a new shuffled order.
        self.assertEqual(list(point1['pooled']), self.CONFIGS)
        self.assertEqual(sorted(point1['orders']), ['12', '3'])
        for orders in point1['orders'].values():
            self.assertEqual(len(orders), 3)
            for order in orders:
                self.assertEqual(sorted(order), sorted(self.CONFIGS))
        for scene in ('12', '3'):
            for name in self.CONFIGS:
                rec = point1['per_scene'][scene][name]
                self.assertEqual(len(rec['samples_ms']), 3)
                self.assertIn('cold_start_ms', rec)
                self.assertAlmostEqual(rec['throughput_req_s'], 1 / (rec['median_ms'] / 1e3))
        self.assertEqual(point1['pooled'][REFERENCE]['n'], 6)
        self.assertAlmostEqual(point1['pooled'][REFERENCE]['vs_reference']['ratio'], 1.0)
        self.assertAlmostEqual(point1['pooled'][B.BATCHED_BASELINE]['vs_baseline']['ratio'], 1.0)
        # Checks: the reference has 0 root difference, the batched baseline its offset; root-0 twins.
        self.assertEqual(point1['checks'][REFERENCE]['roots_max_abs_diff_vs_reference'], 0.0)
        self.assertAlmostEqual(point1['checks'][B.BATCHED_BASELINE]['roots_max_abs_diff_vs_reference'], 0.5)
        self.assertAlmostEqual(point1['checks'][B.BATCHED_BASELINE]['req0_max_abs_diff'], 1e-3, places=6)
        self.assertEqual(point1['checks']['optimized_tree_cuda']['req0_max_abs_diff'], 0.0)
        scene_checks = point1['checks'][B.BATCHED_BASELINE]['per_scene']['3']
        self.assertEqual(scene_checks['req0_twin'], 'baseline_compiled')
        self.assertEqual(len(scene_checks['per_root_max_abs_diff_vs_reference']), 1)
        self.assertIn('peak_allocated_mib', point1['memory'][REFERENCE])
        # R = 2: the graph encoder runs too (T03), optimized_tree_cuda fails in its first timed repeat (OOM).
        self.assertNotIn('skipped', point2)
        self.assertEqual(list(point2['pooled']), [B.BATCHED_BASELINE, REFERENCE, ENCODER_CONFIG])
        failure = failed['optimized_tree_cuda']['2']
        self.assertEqual((failure['scene'], failure['stage'], failure['oom']), (12, 'timed', True))
        self.assertIn('out of memory', failure['error'])
        self.assertIn(('optimized_tree_cuda', 2), world.dropped)
        self.assertNotIn('optimized_tree_cuda', point2['per_scene']['12'])
        self.assertNotIn('optimized_tree_cuda', point2['per_scene']['3'])
        for order in point2['orders']['3']:
            self.assertEqual(sorted(order), sorted([B.BATCHED_BASELINE, REFERENCE, ENCODER_CONFIG]))
        per_root = point2['checks'][B.BATCHED_BASELINE]['per_scene']['12']['per_root_max_abs_diff_vs_reference']
        self.assertEqual(len(per_root), 2)
        self.assertAlmostEqual(per_root[1], 0.5)
        self.assertAlmostEqual(point2['pooled'][REFERENCE]['ms_per_request'],
                               point2['pooled'][REFERENCE]['median_ms'] / 2)
        # Root 0 always uses (scene, seed): each twin plan is computed once and reused for R = 2.
        twins = sorted(set(world.twin_calls))
        self.assertEqual(len(twins), len(world.twin_calls))
        self.assertIn(('baseline_compiled', 12.0, 47), twins)
        self.assertNotIn(B.BATCHED_BASELINE, [call[0] for call in world.twin_calls])
        # Every R > 1 runner: cold start x 2 scenes + 1 warm-up x 2 scenes + 3 repeats x 2 scenes.
        reference_runner = [run for run in world.created if run.name == REFERENCE and run.r == 2][0]
        self.assertEqual(reference_runner.calls, 2 + 2 + 6)
        # --check-roots-single is off by default: no single-truth fields, no truth plans.
        self.assertNotIn('roots_single_truth', point2['checks'][REFERENCE])
        self.assertNotIn('roots_single_truth', point2['checks'][REFERENCE]['per_scene']['12'])

    def test_cold_start_failure_and_no_check_roots(self):
        world = FakeWorld(self.OFFSETS, fail={(REFERENCE, 1): 'build'})
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(Path(tmp) / 'tp.json', '--no-check-roots')
            failed = {}
            with world.patched():
                point = T.measure_batch_size(object(), 1, args, failed, {})
        self.assertEqual(failed[REFERENCE]['1']['stage'], 'cold_start')
        self.assertNotIn(REFERENCE, point['pooled'])
        for name, rec in point['pooled'].items():
            self.assertIsNone(rec['vs_reference'])  # the reference failed
            self.assertIsNotNone(rec['vs_baseline'])
        self.assertIsNone(point['checks']['optimized_tree_cuda']['roots_max_abs_diff_vs_reference'])

    def test_twin_failure_is_recorded_not_fatal(self):
        world = FakeWorld(self.OFFSETS, fail={('twin', 'baseline_compiled'): True, ('twin', REFERENCE): True})
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(Path(tmp) / 'tp.json')
            failed = {}
            with world.patched():
                point = T.measure_batch_size(object(), 1, args, failed, {})
        self.assertEqual(failed, {})
        self.assertEqual(list(point['pooled']), self.CONFIGS)  # still timed
        for name in (B.BATCHED_BASELINE, REFERENCE):
            scene_checks = point['checks'][name]['per_scene']['12']
            self.assertIsNone(scene_checks['req0_max_abs_diff'])
            self.assertIn('fake twin failure', scene_checks['req0_error'])
            self.assertIsNone(point['checks'][name]['req0_max_abs_diff'])
        self.assertIn(('baseline_compiled', 1), world.dropped)  # a separate batch-1 runner
        self.assertNotIn((REFERENCE, 1), world.dropped)  # its own twin at R = 1: kept

    def test_run_benchmark_writes_json_and_markdown(self):
        world = FakeWorld(self.OFFSETS)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'tp.json'
            args = self.args(output, '--sustained-seconds', '0.05')
            with world.patched(), mock.patch.object(B, 'environment_record', return_value={'device': 'cuda'}):
                report = T.run_benchmark(object(), args)
            saved = json.loads(output.read_text())
            md = T.markdown_path(output).read_text()
            csv_name = f'tp_smi_{REFERENCE}_r2.csv'
        self.assertEqual(saved['kind'], 'throughput')
        self.assertEqual(saved['note'], T.NOTE)
        self.assertEqual(saved['batch_sizes'], [1, 2])
        self.assertEqual(saved['reference'], REFERENCE)
        self.assertEqual(saved['baseline'], B.BATCHED_BASELINE)
        self.assertEqual(sorted(saved['points']), ['1', '2'])
        for key in ('per_scene', 'pooled', 'orders', 'memory', 'checks', 'sustained'):
            self.assertIn(key, saved['points']['2'])
        self.assertEqual(saved['failed'], {})
        self.assertEqual(report['points']['2']['pooled'].keys(), saved['points']['2']['pooled'].keys())
        sustained = saved['points']['2']['sustained'][REFERENCE]
        self.assertGreater(sustained['batched_requests'], 0)
        self.assertEqual(sustained['planning_requests'], 2 * sustained['batched_requests'])
        self.assertAlmostEqual(sustained['sustained_req_s'], sustained['planning_requests'] / sustained['duration_s'])
        self.assertTrue(sustained['csv'].endswith(csv_name))
        self.assertIn('### R = 1', md)
        self.assertIn('### R = 2', md)
        self.assertIn('Sustained back-to-back run (R = 2)', md)

    def test_probe_mode(self):
        world = FakeWorld(self.OFFSETS, fail={(REFERENCE, 4): 'build'})
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'probe.json'
            args = T.parse_args(['--configs', REFERENCE, ENCODER_CONFIG, '--probe-max-r', '8', '1', '4', '2',
                                 '--output', str(output)])
            with world.patched(), mock.patch.object(B, 'environment_record', return_value={'device': 'cuda'}):
                T.run_probe(object(), args)
            saved = json.loads(output.read_text())
            self.assertTrue(T.markdown_path(output).exists())
        self.assertEqual(saved['kind'], 'probe_max_r')
        self.assertEqual(saved['batch_sizes'], [1, 2, 4, 8])
        reference = saved['results'][REFERENCE]
        self.assertEqual([rec['batch_size'] for rec in reference], [1, 2, 4])  # stops after the first failure
        self.assertEqual([rec['ok'] for rec in reference], [True, True, False])
        self.assertTrue(reference[2]['oom'])
        self.assertEqual(saved['max_ok_r'][REFERENCE], 2)
        # graph_encoder configs are probed at every R like the other configs (T03).
        encoder = saved['results'][ENCODER_CONFIG]
        self.assertEqual([rec['batch_size'] for rec in encoder], [1, 2, 4, 8])
        self.assertEqual([rec['ok'] for rec in encoder], [True, True, True, True])
        for rec in encoder:
            self.assertNotIn('skipped', rec)
        self.assertEqual(saved['max_ok_r'][ENCODER_CONFIG], 8)
        self.assertIn((ENCODER_CONFIG, 8), world.dropped)
        # Every probed runner is dropped after its request.
        self.assertIn((REFERENCE, 4), world.dropped)
        self.assertIn((REFERENCE, 1), world.dropped)

    def test_graph_encoder_config_is_timed_at_r2(self):
        """T03: a graph_encoder config is cold-started, checked and timed at R = 2 like the other configs."""
        world = FakeWorld(self.OFFSETS)
        with tempfile.TemporaryDirectory() as tmp:
            args = T.parse_args(['--configs', REFERENCE, ENCODER_CONFIG, '--batch-sizes', '2', '--scenes', '12',
                                 '--repeats', '2', '--warmups', '1', '--bootstrap-resamples', '50',
                                 '--output', str(Path(tmp) / 'tp.json')])
            failed = {}
            with world.patched():
                point = T.measure_batch_size(object(), 2, args, failed, {})
        self.assertEqual(failed, {})
        self.assertNotIn('skipped', point)
        self.assertEqual(list(point['pooled']), [REFERENCE, ENCODER_CONFIG])
        encoder = point['pooled'][ENCODER_CONFIG]
        self.assertEqual(encoder['n'], 2)
        self.assertAlmostEqual(encoder['ms_per_request'], encoder['median_ms'] / 2)
        self.assertIsNotNone(encoder['vs_reference'])
        # The checks ran: root 0 vs its own single-request plan, every root vs the reference.
        checks = point['checks'][ENCODER_CONFIG]
        self.assertEqual(checks['req0_max_abs_diff'], 0.0)
        self.assertEqual(checks['roots_max_abs_diff_vs_reference'], 0.0)
        self.assertEqual(checks['per_scene']['12']['req0_twin'], ENCODER_CONFIG)
        self.assertIn('peak_allocated_mib', point['memory'][ENCODER_CONFIG])
        # Its R = 2 runner served the cold start, the warm-up and the 2 timed repeats.
        runner = [run for run in world.created if run.name == ENCODER_CONFIG and run.r == 2][0]
        self.assertEqual(runner.calls, 1 + 1 + 2)


class SingleTruthCheckTest(unittest.TestCase):
    """--check-roots-single: every root vs the cached single-request plan of --single-truth (fake runners)."""
    TRUTH = 'optimized_tree_cuda_cond_enc_merge_lt'  # the default --single-truth ('late' layout)
    TREE3 = 'optimized_tree3_cuda_cond_enc_merge'    # 'late3' layout: not search-equivalent to the truth
    OFFSETS = {B.BATCHED_BASELINE: 0.5, 'optimized_tree_cuda': 0.0, REFERENCE: 0.0, TREE3: 0.0, TRUTH: 0.0}
    # optimized_tree_cuda: root 0 slightly off (under 1e-5), roots 1 and 3 flipped (over 1e-5).
    NOISE = {'optimized_tree_cuda': {0: 5e-6, 1: 2e-2, 3: 4e-2}}

    def args(self, output, configs, *extra):
        words = (['--configs'] + configs + ['--batch-sizes', '1', '2', '4', '--scenes', '12', '3', '--repeats', '2',
                  '--warmups', '1', '--bootstrap-resamples', '50', '--check-roots-single', '--output', str(output)])
        return T.parse_args(words + list(extra))

    def run_points(self, world, configs, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(Path(tmp) / 'tp.json', configs, *extra)
            failed = {}
            plan_cache = {}
            points = {}
            with world.patched():
                for r in args.batch_sizes:
                    points[r] = T.measure_batch_size(object(), r, args, failed, plan_cache)
        for point in points.values():
            json.dumps(point)
        return points, failed

    def truth_calls(self, world):
        return [call for call in world.twin_calls if call[0] == self.TRUTH]

    def test_roots_vs_cached_single_truth(self):
        configs = [B.BATCHED_BASELINE, 'optimized_tree_cuda', REFERENCE, self.TREE3]
        world = FakeWorld(self.OFFSETS, root_noise=self.NOISE)
        points, failed = self.run_points(world, configs)
        self.assertEqual(failed, {})
        # R = 1: not checked (root 0 already has its req0 twin check).
        for name in configs:
            self.assertNotIn('roots_single_truth', points[1]['checks'][name])
            self.assertNotIn('roots_single_truth', points[1]['checks'][name]['per_scene']['12'])
        # The truth ran once per (scene, seed) of every root of R = 2 and 4, shared by every config and R.
        calls = self.truth_calls(world)
        expected = set()
        for base in (12, 3):
            for i in range(4):
                expected.add((self.TRUTH, float((base + i) % 24), 47 + i))
        self.assertEqual(len(calls), len(expected))
        self.assertEqual(set(calls), expected)
        # The truth is no config's twin: its batch-1 runner is freed after each scene's truth plans.
        self.assertIn((self.TRUTH, 1), world.dropped)
        # R = 4, scene 12: roots 1 and 3 of optimized_tree_cuda are over tolerance, root 0 is not.
        checks = points[4]['checks']['optimized_tree_cuda']
        scene_checks = checks['per_scene']['12']
        self.assertEqual(scene_checks['roots_single_truth'], self.TRUTH)
        per_root = scene_checks['per_root_max_abs_diff_vs_single_truth']
        self.assertEqual(len(per_root), 4)
        self.assertGreater(per_root[0], 0.0)
        self.assertLess(per_root[0], 1e-5)
        self.assertAlmostEqual(per_root[1], 2e-2, places=5)
        self.assertEqual(per_root[2], 0.0)
        self.assertAlmostEqual(per_root[3], 4e-2, places=5)
        self.assertAlmostEqual(scene_checks['roots_max_abs_diff_vs_single_truth'], 4e-2, places=5)
        self.assertEqual(scene_checks['roots_over_tolerance_vs_single_truth'], [1, 3])
        self.assertIsNone(scene_checks['roots_vs_single_truth_reason'])
        # Config level: max over the scenes, the over-tolerance roots per scene.
        self.assertEqual(checks['roots_single_truth'], self.TRUTH)
        self.assertAlmostEqual(checks['roots_max_abs_diff_vs_single_truth'], 4e-2, places=5)
        self.assertEqual(checks['roots_over_tolerance_vs_single_truth'], {'12': [1, 3], '3': [1, 3]})
        self.assertIsNone(checks['roots_vs_single_truth_reason'])
        self.assertEqual(points[2]['checks']['optimized_tree_cuda']['roots_over_tolerance_vs_single_truth'],
                         {'12': [1], '3': [1]})
        # The reference matches the truth on every root.
        reference = points[4]['checks'][REFERENCE]
        self.assertEqual(reference['per_scene']['3']['per_root_max_abs_diff_vs_single_truth'], [0.0] * 4)
        self.assertEqual(reference['roots_max_abs_diff_vs_single_truth'], 0.0)
        self.assertEqual(reference['roots_over_tolerance_vs_single_truth'], {'12': [], '3': []})
        # Layout mismatch (batched baseline: no tree; tree3: 'late3'): null with a reason.
        for name, layout in ((B.BATCHED_BASELINE, 'None'), (self.TREE3, "'late3'")):
            rec = points[4]['checks'][name]
            scene_checks = rec['per_scene']['12']
            self.assertEqual(scene_checks['roots_single_truth'], self.TRUTH)
            self.assertIsNone(scene_checks['per_root_max_abs_diff_vs_single_truth'])
            self.assertIsNone(scene_checks['roots_max_abs_diff_vs_single_truth'])
            self.assertIsNone(scene_checks['roots_over_tolerance_vs_single_truth'])
            self.assertIn(f'tree layout {layout} differs', scene_checks['roots_vs_single_truth_reason'])
            self.assertIsNone(rec['roots_max_abs_diff_vs_single_truth'])
            self.assertEqual(rec['roots_over_tolerance_vs_single_truth'], {})
            self.assertIn('layout', rec['roots_vs_single_truth_reason'])
        # The truth plans are not timed: every R = 4 runner served 2 cold starts + 2 warm-ups + 4 repeats.
        runner = [run for run in world.created if run.name == REFERENCE and run.r == 4][0]
        self.assertEqual(runner.calls, 2 + 2 + 4)

    def test_truth_in_configs_shares_the_twin_plans(self):
        """The truth as a measured config: its req0 twin plans are the truth plans of root 0 (no recompute),
        and its batch-1 runner is kept for the next scene's req0 check."""
        configs = [REFERENCE, self.TRUTH]
        world = FakeWorld(self.OFFSETS)
        points, failed = self.run_points(world, configs)
        self.assertEqual(failed, {})
        calls = self.truth_calls(world)
        self.assertEqual(len(calls), len(set(calls)))  # each (scene, seed) once, req0 twin included
        self.assertEqual(len(calls), 8)
        self.assertNotIn((self.TRUTH, 1), world.dropped)
        for name in configs:
            self.assertEqual(points[4]['checks'][name]['roots_max_abs_diff_vs_single_truth'], 0.0)

    def test_truth_failure_is_recorded_not_fatal(self):
        configs = [B.BATCHED_BASELINE, REFERENCE]
        world = FakeWorld(self.OFFSETS, fail={('twin', self.TRUTH): True})
        points, failed = self.run_points(world, configs)
        self.assertEqual(failed, {})
        self.assertEqual(list(points[2]['pooled']), configs)  # still timed
        rec = points[2]['checks'][REFERENCE]
        self.assertIsNone(rec['per_scene']['12']['per_root_max_abs_diff_vs_single_truth'])
        self.assertIn('single truth failed', rec['per_scene']['12']['roots_vs_single_truth_reason'])
        self.assertIn('fake twin failure', rec['roots_vs_single_truth_reason'])
        self.assertIsNone(rec['roots_max_abs_diff_vs_single_truth'])
        self.assertIn('layout', points[2]['checks'][B.BATCHED_BASELINE]['roots_vs_single_truth_reason'])
        self.assertIn((self.TRUTH, 1), world.dropped)

    def test_run_benchmark_table_has_the_column(self):
        configs = [B.BATCHED_BASELINE, 'optimized_tree_cuda', REFERENCE]
        world = FakeWorld(self.OFFSETS, root_noise=self.NOISE)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'tp.json'
            args = self.args(output, configs)
            with world.patched(), mock.patch.object(B, 'environment_record', return_value={'device': 'cuda'}):
                T.run_benchmark(object(), args)
            saved = json.loads(output.read_text())
            md = T.markdown_path(output).read_text()
        self.assertTrue(saved['check_roots_single'])
        self.assertEqual(saved['single_truth'], self.TRUTH)
        self.assertEqual(saved['exact_tolerance'], 1e-5)
        self.assertEqual(saved['points']['4']['checks']['optimized_tree_cuda']['roots_over_tolerance_vs_single_truth'],
                         {'12': [1, 3], '3': [1, 3]})
        self.assertIn('| Roots diff vs reference | Roots diff vs single truth | Peak MiB |', md)
        self.assertIn('(4 roots over tol.)', md)  # R = 4: roots 1 and 3 in both scenes
        self.assertIn('| n/a |', md)               # the batched baseline (no tree layout)


class DropRunnerTest(unittest.TestCase):
    def test_drop_runner_helpers(self):
        model_a = object()
        model_b = object()
        cache = {(id(model_a), 'x', 1): 'ra1', (id(model_a), 'x', 2): 'ra2', (id(model_b), 'x', 1): 'rb1'}
        with mock.patch.dict(B._RUNNER_CACHE, cache, clear=True):
            self.assertTrue(B.drop_runner(model_a, 'x', 2))
            self.assertFalse(B.drop_runner(model_a, 'x', 2))
            self.assertEqual(B.drop_model_runners(model_a), 1)
            self.assertEqual(list(B._RUNNER_CACHE.values()), ['rb1'])


# --------------------------------------------------------------------------------------------------
# profile_request.py: --batch-size checks and the instrumented batched request copies (fake runners)
# --------------------------------------------------------------------------------------------------

class BatchArgsTest(unittest.TestCase):
    def check(self, *words):
        parser = P.build_parser()
        args = parser.parse_args(['--output-dir', 'unused'] + list(words))
        with contextlib.redirect_stderr(io.StringIO()):
            P.check_batch_args(parser, args)
        return args

    def test_batch_size_rules(self):
        self.assertEqual(self.check().batch_size, 1)
        self.assertEqual(self.check('--configs', REFERENCE, '--batch-size', '8', '--mode', 'stages').batch_size, 8)
        self.check('--configs', REFERENCE, B.BATCHED_BASELINE, '--batch-size', '2')  # components (default)
        bad = [
            ['--batch-size', '0'],
            ['--configs', B.BATCHED_BASELINE],                                         # needs R > 1
            ['--configs', B.BATCHED_BASELINE, '--batch-size', '2', '--mode', 'nsys'],  # components only
            ['--configs', 'baseline_compiled', '--batch-size', '2'],                   # not a whole-graph config
        ]
        for words in bad:
            with self.subTest(words=words):
                with self.assertRaises(SystemExit):
                    self.check(*words)
        self.assertEqual(P.config_kind(B.BATCHED_BASELINE), P.BATCHED_BASELINE_KIND)
        self.assertEqual(P.stage_names_for(B.BATCHED_BASELINE), P.SOLVE_STAGES)
        self.assertEqual(P.stage_names_for(REFERENCE), P.WHOLE_GRAPH_STAGES)
        self.assertEqual(P.stage_names_for(ENCODER_CONFIG), P.GRAPH_ENCODER_STAGES)

    def test_graph_encoder_configs_allowed_at_r_above_1(self):
        """T03: graph_encoder configs pass the --batch-size check at R > 1 in every mode."""
        for mode in P.MODES:
            with self.subTest(mode=mode):
                args = self.check('--configs', ENCODER_CONFIG, '--batch-size', '2', '--mode', mode)
                self.assertEqual(args.batch_size, 2)
        args = self.check('--configs', ENCODER_CONFIG, REFERENCE, B.BATCHED_BASELINE, '--batch-size', '4')
        self.assertEqual(args.configs, [ENCODER_CONFIG, REFERENCE, B.BATCHED_BASELINE])


class FakeEncoderModel(torch.nn.Module):
    """encode(): a deterministic [N, 1, 192] embedding of each image (CPU)."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(-1.0, 1.0, 192))

    def encode(self, batch):
        pixels = batch['pixels']
        means = pixels.flatten(1).mean(dim=1)
        return {'emb': (means[:, None, None] * self.weight).float()}


class FakeSearchGraph:
    """replay(): a fake search that reads the runner's static inputs (z, target, noise)."""

    def __init__(self, runner):
        self.runner = runner

    def replay(self):
        runner = self.runner
        noise_mean = runner._noise.mean(dim=(0, 2))  # [R, 5, 10]
        runner._out_mean.copy_(noise_mean + runner._z[:, :, :10].mean())
        runner._out_std.copy_(noise_mean.abs() + runner._target[:, :10].mean())
        runner._out_cost.copy_(runner._noise.flatten(1).std(dim=1)[:runner.batch_size])


def fake_whole_graph_runner(r):
    runner = types.SimpleNamespace(batch_size=r, graph_encoder=False, l2_persist=False, model=FakeEncoderModel())
    runner._z = torch.zeros(r, 1, 192)
    runner._target = torch.zeros(r, 192)
    runner._noise = torch.zeros(M.ROUNDS, r, M.CANDIDATES, M.HORIZON, M.ACTION_DIM)
    runner._out_mean = torch.zeros(r, M.HORIZON, M.ACTION_DIM)
    runner._out_std = torch.zeros(r, M.HORIZON, M.ACTION_DIM)
    runner._out_cost = torch.zeros(r)
    runner._graph = FakeSearchGraph(runner)
    return runner


class CountingEncoderModel(FakeEncoderModel):
    """FakeEncoderModel that records the batch size of every encode call."""

    def __init__(self):
        super().__init__()
        self.encode_batches = []

    def encode(self, batch):
        self.encode_batches.append(batch['pixels'].shape[0])
        return super().encode(batch)


def fake_graph_encoder_runner(r):
    """fake_whole_graph_runner with graph_encoder=True (T03).

    _stage_images is the real WholeSearchCUDAGraph._stage_images (CPU static input [2R, 1, 3, 224, 224]).
    _replay_encoder stands in for the encoder graph: one encode of the 2R images, split into _z / _target
    with the real split_encoder_output. runner.calls counts both.
    """
    from cuda_planner import WholeSearchCUDAGraph, encoder_input_shape, split_encoder_output
    runner = fake_whole_graph_runner(r)
    runner.graph_encoder = True
    runner.model = CountingEncoderModel()
    runner._enc_in = torch.zeros(encoder_input_shape(r))
    runner.calls = []

    def stage_images(pixels, goal):
        runner.calls.append('stage_images')
        WholeSearchCUDAGraph._stage_images(runner, pixels, goal)

    def replay_encoder():
        runner.calls.append('replay_encoder')
        emb = runner.model.encode({'pixels': runner._enc_in})['emb']
        z, target = split_encoder_output(emb, r)
        runner._z.copy_(z)
        runner._target.copy_(target)

    runner._stage_images = stage_images
    runner._replay_encoder = replay_encoder
    return runner


class FakeCostGraph:
    """Per-round replay of the batched baseline: cost = squared distance of each candidate to a fixed point."""

    def __init__(self, runner):
        self.runner = runner

    def replay(self):
        runner = self.runner
        shift = runner._z[:, 0, :10].mean(dim=1)[:, None, None, None]
        runner._out.copy_((runner._actions - 0.1 - shift).square().sum(dim=(2, 3)))


class InstrumentedBatchedRequestTest(unittest.TestCase):
    @torch.inference_mode()
    def test_whole_graph_copy_matches_runner_request(self):
        """whole_graph_request_batched fills the noise and static inputs exactly like WholeSearchCUDAGraph.request."""
        from cuda_planner import WholeSearchCUDAGraph
        r = 3
        pixels = torch.rand(r, 1, 3, 4, 4, generator=torch.Generator().manual_seed(1))
        goals = torch.rand(r, 1, 3, 4, 4, generator=torch.Generator().manual_seed(2))
        seeds = [47, 48, 49]
        runner = fake_whole_graph_runner(r)
        expected = WholeSearchCUDAGraph.request(runner, pixels, goals, seeds)
        expected_noise = runner._noise.clone()
        expected_z = runner._z.clone()
        runner._noise.zero_()
        runner._z.zero_()
        timer = P.StageTimer('cpu')
        out = P.whole_graph_request_batched(runner, pixels, goals, seeds, timer)
        self.assertTrue(torch.equal(runner._noise, expected_noise))
        self.assertTrue(torch.equal(runner._z, expected_z))
        for key in ('actions', 'std', 'cost'):
            self.assertTrue(torch.equal(out[key], expected[key]), key)
        self.assertEqual(sorted(timer.results()), sorted(P.WHOLE_GRAPH_STAGES))
        # Root i's noise is the generator of seed 47 + i, one [300, 5, 10] draw per round.
        gen = torch.Generator().manual_seed(48)
        first = torch.randn(M.CANDIDATES, M.HORIZON, M.ACTION_DIM, generator=gen)
        self.assertTrue(torch.equal(runner._noise[0, 1], first))
        with self.assertRaises(ValueError):
            P.whole_graph_request_batched(fake_whole_graph_runner(1), pixels[:1], goals[:1], [47], timer)

    @torch.inference_mode()
    def test_graph_encoder_copy_uses_staging_and_encoder_replay(self):
        """T03: a graph_encoder runner at R = 2 is timed as h2d = _stage_images, encode_both = _replay_encoder."""
        from cuda_planner import WholeSearchCUDAGraph
        r = 2
        pixels = torch.rand(r, 1, 3, 224, 224, generator=torch.Generator().manual_seed(5))
        goals = torch.rand(r, 1, 3, 224, 224, generator=torch.Generator().manual_seed(6))
        seeds = [47, 48]
        runner = fake_graph_encoder_runner(r)
        expected = WholeSearchCUDAGraph.request(runner, pixels, goals, seeds)
        expected_z = runner._z.clone()
        expected_target = runner._target.clone()
        expected_noise = runner._noise.clone()
        self.assertEqual(runner.calls, ['stage_images', 'replay_encoder'])
        runner.calls.clear()
        runner.model.encode_batches.clear()
        runner._z.zero_()
        runner._target.zero_()
        runner._noise.zero_()
        runner._enc_in.zero_()
        timer = P.StageTimer('cpu')
        out = P.whole_graph_request_batched(runner, pixels, goals, seeds, timer)
        # The staging and the encoder replay ran once each, in order; no eager per-half encode.
        self.assertEqual(runner.calls, ['stage_images', 'replay_encoder'])
        self.assertEqual(runner.model.encode_batches, [2 * r])
        self.assertTrue(torch.equal(runner._enc_in[0:r], pixels))
        self.assertTrue(torch.equal(runner._enc_in[r:2 * r], goals))
        self.assertTrue(torch.equal(runner._z, expected_z))
        self.assertTrue(torch.equal(runner._target, expected_target))
        self.assertTrue(torch.equal(runner._noise, expected_noise))
        for key in ('actions', 'std', 'cost'):
            self.assertTrue(torch.equal(out[key], expected[key]), key)
        self.assertEqual(sorted(timer.results()), sorted(P.GRAPH_ENCODER_STAGES))
        self.assertNotIn('encode_obs', timer.results())

    @torch.inference_mode()
    def test_instrumented_batched_request_dispatches_graph_encoder_config(self):
        """instrumented_batched_request sends a graph_encoder config's R = 2 runner to the batched copy."""
        r = 2
        runner = fake_graph_encoder_runner(r)
        pixels = torch.rand(r, 1, 3, 224, 224, generator=torch.Generator().manual_seed(8))
        goals = torch.rand(r, 1, 3, 224, 224, generator=torch.Generator().manual_seed(9))
        timer = P.StageTimer('cpu')
        with mock.patch.object(B, 'get_batch_runner', return_value=runner) as get_runner:
            P.instrumented_batched_request(object(), ENCODER_CONFIG, (pixels, goals, [47, 48]), timer, [])
        self.assertEqual(get_runner.call_args.args[1:], (ENCODER_CONFIG, r))
        self.assertEqual(runner.calls, ['stage_images', 'replay_encoder'])
        self.assertEqual(sorted(timer.results()), sorted(P.stage_names_for(ENCODER_CONFIG)))

    @torch.inference_mode()
    def test_batched_baseline_copy_matches_runner_request(self):
        r = 2
        model = FakeEncoderModel()
        runner = B.BatchedCompiledGraphBaseline(model, batch_size=r)
        runner._z = torch.zeros(r, 1, 192)
        runner._target = torch.zeros(r, 192)
        runner._actions = torch.zeros(r, M.CANDIDATES, M.HORIZON, M.ACTION_DIM)
        runner._out = torch.zeros(r, M.CANDIDATES)
        runner._graph = FakeCostGraph(runner)
        pixels = torch.rand(r, 1, 3, 4, 4, generator=torch.Generator().manual_seed(3))
        goals = torch.rand(r, 1, 3, 4, 4, generator=torch.Generator().manual_seed(4))
        with mock.patch.object(M, 'ROUNDS', 4):
            expected = runner.request(pixels, goals, 47)
            timer = P.StageTimer('cpu')
            with mock.patch('torch.cuda.Event') as event:
                replay_events = []
                out = P.batched_baseline_request(runner, pixels, goals, [47, 48], timer, replay_events)
        for key in ('actions', 'std', 'cost'):
            self.assertTrue(torch.equal(out[key], expected[key]), key)
        self.assertEqual(len(replay_events), 4)  # one CUDA event pair per round
        self.assertEqual(event.call_count, 8)
        self.assertEqual(sorted(timer.results()), sorted(P.SOLVE_STAGES))


# --------------------------------------------------------------------------------------------------
# profile_request.py: the stage split at R = 2 (CPU)
# --------------------------------------------------------------------------------------------------

def round_reference(model, layout, plan, z, target, mean, std, eps):
    """cuda_planner's cem_round written out with O.rollout, for R = z.shape[0] roots."""
    r = z.shape[0]
    candidates = eps * std.unsqueeze(1) + mean.unsqueeze(1)
    candidates = torch.cat((mean.unsqueeze(1), candidates[:, 1:]), dim=1)
    if layout != 'independent':
        candidates = plan.materialize(candidates)
    pred = O.rollout(model, z, candidates, layout, raw_ops=True, plan=plan)
    costs = (pred - target[:, None]).square().sum(-1)
    vals, idx = torch.topk(costs, k=M.ELITES, dim=1, largest=False)
    batch = torch.arange(r).unsqueeze(1).expand(-1, M.ELITES)
    elites = candidates[batch, idx]
    return elites.mean(dim=1), elites.std(dim=1), vals


class BatchedStagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')
        gen = torch.Generator().manual_seed(7)
        cls.z = torch.randn(2, 1, 192, generator=gen)
        cls.target = torch.randn(2, 192, generator=gen)
        cls.mean = 0.1 * torch.randn(2, 5, 10, generator=gen)
        cls.std = torch.rand(2, 5, 10, generator=gen) + 0.5
        cls.eps = torch.randn(2, 300, 5, 10, generator=gen)

    def chain(self, fns, sl=slice(None)):
        with LT.recording():  # cuBLASLt GEMMs run as F.linear on CPU
            return P.run_stage_chain(fns, self.z[sl], self.target[sl], self.mean[sl], self.std[sl], self.eps[sl])

    @torch.inference_mode()
    def test_r2_chain_matches_rollout_and_single_roots(self):
        cpu = torch.device('cpu')
        variants = [
            ('independent', dict()),
            ('late', dict()),
            # The options of the reference config optimized_tree_cuda_cond_merge_lt.
            ('late', dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt')),
        ]
        for layout, options in variants:
            with self.subTest(layout=layout, options=options):
                fns2, plan2 = P.make_stage_fns(self.model, layout, False, True, cpu, batch_size=2, **options)
                fns1, _ = P.make_stage_fns(self.model, layout, False, True, cpu, batch_size=1, **options)
                self.assertEqual(plan2.batch_size, 2)
                out2 = self.chain(fns2)
                expected = round_reference(self.model, layout, plan2, self.z, self.target, self.mean, self.std,
                                           self.eps)
                for got, want in zip(out2, expected):
                    self.assertEqual(tuple(got.shape)[0], 2)
                    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
                for i in range(2):
                    out1 = self.chain(fns1, slice(i, i + 1))
                    for got, want in zip(out2, out1):
                        torch.testing.assert_close(got[i:i + 1], want, rtol=1e-5, atol=1e-5)

    @torch.inference_mode()
    def test_r2_rows_and_flops_double(self):
        cpu = torch.device('cpu')
        fns2, plan2 = P.make_stage_fns(self.model, 'late', False, True, cpu, hoist_conditioning=True, batch_size=2)
        fns1, plan1 = P.make_stage_fns(self.model, 'late', False, True, cpu, hoist_conditioning=True, batch_size=1)
        rows1 = P.stage_rows(plan1)
        rows2 = P.stage_rows(plan2)
        self.assertEqual(rows1['sample'], 300)
        self.assertEqual(rows1['conditioning'], 480)
        for stage, rows in rows1.items():
            self.assertEqual(rows2[stage], 2 * rows, stage)
        inputs2 = dict(z=self.z, target=self.target, mean=self.mean, std=self.std, eps=self.eps)
        inputs1 = {key: value[0:1] for key, value in inputs2.items()}
        flops2, _ = P.count_stage_flops(self.model, fns2, inputs2, plan2)
        flops1, _ = P.count_stage_flops(self.model, fns1, inputs1, plan1)
        for stage, value in flops1.items():
            self.assertEqual(flops2[stage], 2 * value, stage)

    @torch.inference_mode()
    def test_batch_round_inputs(self):
        cpu = torch.device('cpu')
        pairs, pixels, goals, seeds = B.batch_inputs(12, 47, 2)
        inputs = P.batch_round_inputs(self.model, pixels, goals, seeds, cpu)
        self.assertEqual(tuple(inputs['z'].shape), (2, 1, 192))
        self.assertEqual(tuple(inputs['target'].shape), (2, 192))
        self.assertEqual(tuple(inputs['eps'].shape), (2, 300, 5, 10))
        self.assertTrue(torch.equal(inputs['mean'], torch.zeros(2, 5, 10)))
        self.assertTrue(torch.equal(inputs['std'], torch.ones(2, 5, 10)))
        for i in range(2):
            single = P.round_inputs(self.model, pairs[i], seeds[i], cpu)
            self.assertTrue(torch.equal(inputs['eps'][i:i + 1], single['eps']))  # the same Philox numbers
            # The batched encode is the runner's (not bitwise the per-image encode on every backend).
            torch.testing.assert_close(inputs['z'][i:i + 1], single['z'], rtol=0, atol=1e-4)
            torch.testing.assert_close(inputs['target'][i:i + 1], single['target'], rtol=0, atol=1e-4)

    def test_profile_round_stages_uses_the_batched_runner(self):
        """R > 1: the runner of that R through runner.request, batched round inputs, stage fns at R."""
        calls = []

        class Stop(Exception):
            pass

        def fake_make_stage_fns(*args, **kwargs):
            calls.append(kwargs)
            if len(calls) == 2:
                raise Stop()
            return {}, None

        requests = []
        runner = types.SimpleNamespace(_graph=object(), lt_report=None,
                                       request=lambda *a: requests.append(a))
        args = types.SimpleNamespace(scene=12, seed=47, repeats=1, bootstrap_resamples=10, batch_size=4)
        with (mock.patch.object(P, 'model_device', return_value=torch.device('cpu')),
              mock.patch.object(M, 'image_pair', side_effect=fake_image_pair),
              mock.patch.object(B, 'run') as run_spy,
              mock.patch.object(B, 'get_runner', return_value=runner) as get_runner,
              mock.patch.object(B, 'apply_l2_policy'),
              mock.patch.object(P, 'batch_round_inputs', return_value={}) as batch_inputs,
              mock.patch.object(P, 'round_inputs') as single_inputs,
              mock.patch.object(P, 'make_stage_fns', side_effect=fake_make_stage_fns)):
            with self.assertRaises(Stop):
                P.profile_round_stages(args, None, REFERENCE)
        run_spy.assert_not_called()
        single_inputs.assert_not_called()
        self.assertEqual(get_runner.call_args.kwargs, {'batch_size': 4})
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0][2], [47, 48, 49, 50])
        self.assertEqual(batch_inputs.call_args.args[3], [47, 48, 49, 50])
        self.assertEqual([kwargs['batch_size'] for kwargs in calls], [4, 4])


class StageCheckTest(unittest.TestCase):
    """profile_request.stage_check: mean/std absolute, vals relative to max(1, max |fused vals|)."""

    def outputs(self, mean_shift=0.0, std_shift=0.0, vals_shift=0.0, vals_scale=500.0):
        # float64 so the shifts are exact enough to test the rule.
        mean = torch.zeros(2, 5, 10, dtype=torch.float64)
        std = torch.ones(2, 5, 10, dtype=torch.float64)
        vals = vals_scale * torch.linspace(0.5, 1.0, 60, dtype=torch.float64).reshape(2, 30)
        return mean + mean_shift, std + std_shift, vals + vals_shift

    def check(self, staged, vals_scale=500.0):
        fused = self.outputs(vals_scale=vals_scale)
        return P.stage_check(staged, fused, fused, fused)

    def test_fp32_noise_on_large_vals_passes(self):
        # As on the L4: mean/std agree to ~1e-7, vals (~500) differ by 1e-4 absolute = 2e-7 relative.
        check = self.check(self.outputs(mean_shift=1e-7, std_shift=1e-7, vals_shift=1e-4))
        self.assertTrue(check['staged_chain_within_tolerance'], check)
        self.assertAlmostEqual(check['staged_chain_vs_full_round_fused_max_abs']['vals'], 1e-4, places=9)
        self.assertAlmostEqual(check['staged_chain_vs_full_round_fused_vals_max_rel'], 1e-4 / 500, places=12)
        self.assertEqual(check['tolerance'], 1e-5)
        self.assertIn('tolerance_rule', check)
        # The other variants are recorded too (here equal to the fused round).
        self.assertEqual(check['staged_one_graph_vs_full_round_fused_vals_max_rel'], 0.0)
        self.assertEqual(check['eager_stages_vs_full_round_fused_max_abs']['mean'], 0.0)

    def test_mean_or_std_stay_absolute(self):
        for shift in ('mean_shift', 'std_shift'):
            with self.subTest(shift=shift):
                check = self.check(self.outputs(**{shift: 1e-4}))
                self.assertFalse(check['staged_chain_within_tolerance'], check)

    def test_large_relative_vals_difference_fails(self):
        # 0.05 on ~500 is 1e-4 relative.
        check = self.check(self.outputs(vals_shift=0.05))
        self.assertFalse(check['staged_chain_within_tolerance'], check)

    def test_small_vals_are_compared_absolutely(self):
        # max |vals| < 1: the scale is 1, so 2e-5 fails and 5e-6 passes.
        check = self.check(self.outputs(vals_shift=2e-5, vals_scale=0.5), vals_scale=0.5)
        self.assertAlmostEqual(check['staged_chain_vs_full_round_fused_vals_max_rel'], 2e-5, places=12)
        self.assertFalse(check['staged_chain_within_tolerance'], check)
        check = self.check(self.outputs(vals_shift=5e-6, vals_scale=0.5), vals_scale=0.5)
        self.assertTrue(check['staged_chain_within_tolerance'], check)


# --------------------------------------------------------------------------------------------------
# analyze_profile.py / kernels_per_round.py on '_r<R>' files, and the nsys / ncu profiling steps
# --------------------------------------------------------------------------------------------------

def write_nsys_files(results, name, requests, per_round, request_tail=''):
    """nsys_<name>_cuda_gpu_trace.csv and nsys_<name>_nvtx_pushpop_trace.csv: `requests` requests, each an h2d
    copy, a search_replay range with 30 * per_round kernels of 100 ns, and a d2h copy."""
    trace = ['Start (ns),Duration (ns),Name']
    nvtx = ['Start (ns),End (ns),Name']
    t = 0
    for request in range(requests):
        request_start = t
        trace.append(f'{t + 10},100,[CUDA memcpy Host-to-Device]')
        t += 200
        replay_start = t
        for _ in range(30):
            for k in range(per_round):
                trace.append(f'{t + 10},100,triton_poi_fused_round_{k}')
                t += 120
        t += 10
        nvtx.append(f'{replay_start},{t},:search_replay')
        trace.append(f'{t + 10},100,[CUDA memcpy Device-to-Host]')
        t += 200
        nvtx.append(f'{request_start},{t},:request_{request}_cfg{request_tail}')
        t += 1000
    (results / f'nsys_{name}_cuda_gpu_trace.csv').write_text('\n'.join(trace) + '\n')
    (results / f'nsys_{name}_nvtx_pushpop_trace.csv').write_text('\n'.join(nvtx) + '\n')


def components_record(gpu_total):
    stage = lambda gpu, pct: dict(gpu_median_ms=gpu, host_median_ms=gpu + 0.1, host_minus_gpu_median_ms=0.1,
                                  pct_of_total=pct)
    return dict(mode='components', configs=dict(cfg=dict(
        cold_start_ms=100.0, stage_order=['h2d', 'search_replay', 'total'],
        stages=dict(h2d=stage(0.1 * gpu_total, 10.0), search_replay=stage(0.9 * gpu_total, 90.0),
                    total=stage(gpu_total, 100.0)))))


def stages_record(median):
    return dict(mode='stages', configs=dict(cfg=dict(
        stage_order=['sample', 'depth4'],
        stages=dict(sample=dict(median_ms=median, gflop=0.0, rows=600), depth4=dict(median_ms=3 * median, gflop=1.0,
                                                                                     rows=600)),
        sum_of_stage_medians_ms=4 * median, full_round_fused=dict(median_ms=3.5 * median))))


class AnalyzeBatchedTest(unittest.TestCase):
    def test_r1_and_r2_files_in_one_directory(self):
        A = load_profiling_module('analyze_profile')
        K = load_profiling_module('kernels_per_round')
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            write_nsys_files(results, 'cfg', 2, 4)
            write_nsys_files(results, 'cfg_r2', 3, 5, request_tail='_r2')
            (results / 'profile_components.json').write_text(json.dumps(components_record(10.0)))
            (results / 'profile_components_r2.json').write_text(json.dumps(components_record(16.0)))
            (results / 'profile_stages_r2.json').write_text(json.dumps(stages_record(0.5)))
            self.assertEqual(K.kernels_per_round(results, 'cfg', 30), (4, 120))
            self.assertEqual(K.kernels_per_round(results, 'cfg', 30, batch_size=2), (5, 150))
            report1 = A.analyze(results)
            report2 = A.analyze(results, batch_size=2)
            md1 = (results / 'bottleneck_table.md').read_text()
            md2 = (results / 'bottleneck_table_r2.md').read_text()
            saved2 = json.loads((results / 'bottleneck_table_r2.json').read_text())
        # R = 1 ignores the '_r2' files.
        self.assertNotIn('batch_size', report1)
        self.assertEqual(list(report1['nsys']), ['cfg'])
        self.assertEqual(report1['nsys']['cfg']['requests'], 2)
        self.assertEqual(report1['inputs'], ['profile_components.json', 'nsys_cfg_cuda_gpu_trace.csv',
                                             'nsys_cfg_nvtx_pushpop_trace.csv'])
        self.assertNotIn('ms_per_planning_request', report1['nsys']['cfg']['categories']['pointwise'])
        self.assertNotIn('planning request', md1)
        self.assertIn('## B3 request stages (components mode)', md1)
        # R = 2 reads only the '_r2' files and labels per batched / per planning request.
        self.assertEqual(saved2['batch_size'], 2)
        self.assertEqual(report2['inputs'], ['profile_components_r2.json', 'profile_stages_r2.json',
                                             'nsys_cfg_r2_cuda_gpu_trace.csv', 'nsys_cfg_r2_nvtx_pushpop_trace.csv'])
        nsys = report2['nsys']['cfg']
        self.assertEqual((nsys['requests'], nsys['planning_requests'], nsys['request_source']),
                         (3, 6, 'nvtx request ranges'))
        pointwise = nsys['categories']['pointwise']
        self.assertEqual(pointwise['count_per_request'], 150)
        self.assertAlmostEqual(pointwise['ms_per_request'], 0.015)
        self.assertAlmostEqual(pointwise['ms_per_planning_request'], 0.0075)
        self.assertAlmostEqual(report2['top_kernels']['cfg'][0]['ms_per_planning_request'],
                               report2['top_kernels']['cfg'][0]['ms_per_request'] / 2)
        rows = {row['stage']: row for row in report2['components']['cfg']['rows']}
        self.assertAlmostEqual(rows['total']['gpu_median_ms_per_planning_request'], 8.0)
        stage_rows = {row['stage']: row for row in report2['stages']['cfg']['rows']}
        self.assertAlmostEqual(stage_rows['depth4']['median_ms_per_planning_request'], 0.75)
        self.assertAlmostEqual(report2['stages']['cfg']['full_round_fused_ms_per_planning_request'], 0.875)
        self.assertIn('# Bottleneck table (batch size R = 2)', md2)
        self.assertIn('## Batched request stages (components mode, R = 2)', md2)
        self.assertIn('| Stage | GPU median ms / batched request | GPU ms / planning request |', md2)
        self.assertIn('| total | 16.000 | 8.000 |', md2)
        self.assertIn('### cfg (3 batched requests of R = 2, from nvtx request ranges;', md2)
        self.assertIn('GPU ms/planning request', md2)
        self.assertIn('ms/planning req', md2)
        self.assertIn('## One CEM round of R = 2 roots split into stages (stages mode)', md2)
        self.assertIn('Production fused round per planning request (/ R = 2): 0.8750 ms.', md2)

    def test_cli_batch_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            write_nsys_files(results, 'cfg_r4', 1, 2, request_tail='_r4')
            run = subprocess.run([sys.executable, str(PROFILING_DIR / 'analyze_profile.py'), str(results),
                                  '--batch-size', '4'], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertTrue((results / 'bottleneck_table_r4.md').exists())
            self.assertFalse((results / 'bottleneck_table.md').exists())
            run = subprocess.run([sys.executable, str(PROFILING_DIR / 'kernels_per_round.py'), str(results), 'cfg',
                                  '--batch-size', '4'], capture_output=True, text=True,
                                 env=dict(os.environ, PYTHONPATH=str(PROFILING_DIR)))
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(run.stdout.strip(), '2')


class ProfilingStepScriptsTest(unittest.TestCase):
    """nsys_step.sh / ncu_step.sh with fake nsys / ncu / python / sudo executables (no GPU)."""

    def fake_bin(self, folder):
        bin_dir = folder / 'bin'
        bin_dir.mkdir()
        log = folder / 'calls.log'
        scripts = {
            # A sudo that always refuses, so ncu_step.sh never runs anything as root.
            'sudo': '#!/usr/bin/env bash\nexit 1\n',
            # nsys profile: log the call. nsys stats: write <output>_<report>.csv.
            'fake_nsys': ('#!/usr/bin/env bash\n'
                          f'echo "nsys $*" >> "{log}"\n'
                          'if [ "$1" = "stats" ]; then\n'
                          '  report=""; output=""\n'
                          '  while [ "$#" -gt 0 ]; do\n'
                          '    if [ "$1" = "--report" ]; then report="$2"; fi\n'
                          '    if [ "$1" = "--output" ]; then output="$2"; fi\n'
                          '    shift\n'
                          '  done\n'
                          '  echo "a,b" > "${output}_${report}.csv"\n'
                          'fi\n'),
            # ncu: --import prints a CSV; otherwise log the call and write the report.
            'fake_ncu': ('#!/usr/bin/env bash\n'
                         'if [ "$1" = "--import" ]; then echo "ID,Kernel Name"; exit 0; fi\n'
                         f'echo "ncu $*" >> "{log}"\n'
                         'report=""\n'
                         'while [ "$#" -gt 0 ]; do if [ "$1" = "-o" ]; then report="$2"; fi; shift; done\n'
                         'touch "$report.ncu-rep"\n'),
            # python: kernels_per_round.py prints 7; any other script is only logged.
            'fake_py': ('#!/usr/bin/env bash\n'
                        f'echo "py $*" >> "{log}"\n'
                        'case "$1" in *kernels_per_round.py) echo 7 ;; esac\n'),
        }
        for name, text in scripts.items():
            path = bin_dir / name
            path.write_text(text)
            path.chmod(0o755)
        return bin_dir, log

    def run_step(self, folder, script, *words):
        bin_dir, log = self.fake_bin(folder)
        out = folder / 'out'
        out.mkdir()
        env = dict(os.environ, PATH=f'{bin_dir}{os.pathsep}{os.environ["PATH"]}', NSYS=str(bin_dir / 'fake_nsys'),
                   NCU=str(bin_dir / 'fake_ncu'), PY=str(bin_dir / 'fake_py'), REPO=str(REPO_ROOT), OUT=str(out))
        run = subprocess.run(['bash', str(PROFILING_DIR / script)] + list(words), env=env, capture_output=True,
                             text=True, cwd=LEWM_DIR)
        return run, out, log.read_text() if log.exists() else ''

    def test_nsys_step_names(self):
        for batch_words, name, batch_args in (([], 'cfg', ''), (['4'], 'cfg_r4', ' --batch-size 4')):
            with self.subTest(batch=batch_words), tempfile.TemporaryDirectory() as tmp:
                run, out, log = self.run_step(Path(tmp), 'nsys_step.sh', 'cfg', '2', *batch_words)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                profile = [line for line in log.splitlines() if line.startswith('nsys profile')][0]
                self.assertIn(f'-o {out}/nsys_{name} ', profile)
                self.assertTrue(profile.endswith(f'--nsys-requests 2 --output-dir {out}{batch_args}'), profile)
                for report in ('cuda_gpu_trace', 'nvtx_pushpop_trace', 'cuda_gpu_kern_sum'):
                    self.assertTrue((out / f'nsys_{name}_{report}.csv').exists(), report)
        with tempfile.TemporaryDirectory() as tmp:
            run, _, _ = self.run_step(Path(tmp), 'nsys_step.sh', 'cfg', '2', 'x')
            self.assertEqual(run.returncode, 2)

    def test_ncu_step_names(self):
        for batch_words, name, batch_args in (([], 'cfg', ''), (['8'], 'cfg_r8', ' --batch-size 8')):
            with self.subTest(batch=batch_words), tempfile.TemporaryDirectory() as tmp:
                run, out, log = self.run_step(Path(tmp), 'ncu_step.sh', 'cfg', *batch_words)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                lines = log.splitlines()
                count = [line for line in lines if 'kernels_per_round.py' in line][0]
                self.assertTrue(count.endswith(f'kernels_per_round.py {out} cfg{batch_args}'), count)
                ncu = [line for line in lines if line.startswith('ncu ')][0]
                self.assertIn(f'-o {out}/ncu_{name} ', ncu)
                self.assertIn('--launch-skip 7 --launch-count 7', ncu)
                self.assertTrue(ncu.endswith(f'--ncu-round 1 --output-dir {out}{batch_args}'), ncu)
                self.assertTrue((out / f'ncu_{name}.ncu-rep').exists())
                self.assertTrue((out / f'ncu_{name}_raw.csv').exists())


# --------------------------------------------------------------------------------------------------
# GPU end to end (CUDA and LEWM_CANDIDATE_TESTS=1)
# --------------------------------------------------------------------------------------------------

@unittest.skipUnless(GPU_TESTS, 'needs CUDA and LEWM_CANDIDATE_TESTS=1')
class ThroughputGpuTest(unittest.TestCase):
    def run_script(self, words, timeout=3600):
        run = subprocess.run([sys.executable] + words, cwd=LEWM_DIR, capture_output=True, text=True, timeout=timeout)
        self.assertEqual(run.returncode, 0, run.stdout[-4000:] + run.stderr[-4000:])
        return run

    def test_throughput_end_to_end_r1_r2(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'tp.json'
            self.run_script(['throughput.py', '--configs', REFERENCE, 'optimized_tree_cuda', '--batch-sizes', '1', '2',
                             '--repeats', '2', '--warmups', '1', '--bootstrap-resamples', '200',
                             '--output', str(output)])
            saved = json.loads(output.read_text())
            md = T.markdown_path(output).read_text()
        self.assertEqual(saved['kind'], 'throughput')
        self.assertEqual(saved['failed'], {})
        for key in ('1', '2'):
            point = saved['points'][key]
            self.assertEqual(sorted(point['pooled']), sorted([REFERENCE, 'optimized_tree_cuda']))
            for name, rec in point['pooled'].items():
                self.assertEqual(rec['n'], 2)
                self.assertIsNone(rec['vs_baseline'])  # baseline_compiled_batched was not measured
                self.assertIsNotNone(rec['vs_reference'])
                self.assertGreater(point['memory'][name]['peak_allocated_mib'], 0)
                self.assertLess(point['checks'][name]['req0_max_abs_diff'], 1e-4)
            self.assertAlmostEqual(point['pooled'][REFERENCE]['vs_reference']['ratio'], 1.0)
            self.assertEqual(point['checks'][REFERENCE]['roots_max_abs_diff_vs_reference'], 0.0)
            per_root = point['checks']['optimized_tree_cuda']['per_scene']['12']['per_root_max_abs_diff_vs_reference']
            self.assertEqual(len(per_root), int(key))
        self.assertIn('### R = 2', md)

    def test_profile_request_components_and_stages_r2(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.run_script(['profile_request.py', '--mode', 'components', '--batch-size', '2', '--configs', REFERENCE,
                             '--repeats', '3', '--warmups', '1', '--bootstrap-resamples', '100',
                             '--output-dir', str(out)])
            self.run_script(['profile_request.py', '--mode', 'stages', '--batch-size', '2', '--configs', REFERENCE,
                             '--repeats', '5', '--bootstrap-resamples', '100', '--output-dir', str(out)])
            components = json.loads((out / 'profile_components_r2.json').read_text())
            stages = json.loads((out / 'profile_stages_r2.json').read_text())
            self.assertTrue((out / 'nvidia_smi_components_r2.csv').exists() or components['device_state']['skipped'])
            self.assertFalse((out / 'profile_components.json').exists())
        self.assertEqual(components['batch_size'], 2)
        rec = components['configs'][REFERENCE]
        self.assertEqual(rec['stage_order'], P.WHOLE_GRAPH_STAGES)
        for value in rec['plan_check_max_abs_diff'].values():
            self.assertEqual(value, 0.0)
        total = rec['stages']['total']
        self.assertAlmostEqual(total['gpu_median_ms_per_planning_request'], total['gpu_median_ms'] / 2)
        self.assertEqual(stages['batch_size'], 2)
        stage_rec = stages['configs'][REFERENCE]
        self.assertNotIn('error', stage_rec)
        self.assertEqual(stage_rec['batch_size'], 2)
        self.assertEqual(stage_rec['stages']['sample']['rows'], 600)
        self.assertTrue(stage_rec['check']['staged_chain_within_tolerance'], stage_rec['check'])


if __name__ == '__main__':
    unittest.main()
