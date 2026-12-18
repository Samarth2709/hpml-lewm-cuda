"""T08 tests: reproducible cuBLASLt algorithm choices (lt_gemm's saved choice table).

CPU: the file helpers (key format, save / load, atomic save, bad files, merge rules, version checks, the
merge-choices command); tuning with fake GPU primitives: a table hit times nothing but still runs the numerical
check, new shapes are added, stale or failing entries are tuned again, the tune mode is part of the key, and
$LEWM_LT_CHOICES / $LEWM_LT_CHOICES_OUT pass the table between processes; tools/aws/run_queue.sh (bash -n and its
choice-table block).
GPU (CUDA and LEWM_CANDIDATE_TESTS=1): two real shapes tuned into a temporary table, then tuned again from the
table with the same indices and no timing.

Run: cd lewm && python -m unittest test_t08_choice_table -v
GPU: cd lewm && LEWM_CANDIDATE_TESTS=1 python -m unittest test_t08_choice_table.ChoiceTableCudaTest -v
"""
import contextlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

import lt_gemm as LT
from test_t07_tune_mode import FakeGpu, isolate_choice_table

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_QUEUE = REPO_ROOT / 'tools' / 'aws' / 'run_queue.sh'
BLOCK_START = '# ---- cuBLASLt choice table (T08) ----'
BLOCK_END = '# ---- end cuBLASLt choice table ----'
GPU_TESTS = torch.cuda.is_available() and os.environ.get('LEWM_CANDIDATE_TESTS') == '1'

SHAPE = LT.GemmShape(64, 32, 16, True)
SHAPE2 = LT.GemmShape(32, 16, 64, False)
GELU_SHAPE = LT.GemmShape(64, 32, 16, True, True)
CUBLASLT_VERSION = 120000
DRIVER = '550.54.15'
DEVICE_NAME = 'fake L4'
# The versions record of the fake process (fake_process below).
VERSIONS = dict(cublaslt_version=CUBLASLT_VERSION, cuda_runtime=torch.version.cuda, driver=DRIVER,
                device_name=DEVICE_NAME, torch=torch.__version__)


def fake_extension():
    return types.SimpleNamespace(compute_type='CUBLAS_COMPUTE_32F', cublaslt_version=CUBLASLT_VERSION,
                                 aligned_copies=lambda: 0)


@contextlib.contextmanager
def fake_process():
    """The process side of tuning without CUDA: the extension, the GPU name, the driver, no capture."""
    patches = [mock.patch.object(LT, 'load_extension', return_value=fake_extension()),
               mock.patch.object(LT, 'driver_version', return_value=DRIVER),
               mock.patch.object(torch.cuda, 'get_device_name', return_value=DEVICE_NAME),
               mock.patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False)]
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        yield


def stored(index, tile=None, chosen_us=7.0, default_us=10.0, source='committed.json'):
    """A table entry as FakeGpu's candidates() describes candidate `index` (tile: another description)."""
    candidate = None
    if index != LT.TORCH_DEFAULT:
        if tile is None:
            tile = f'tile{index}'
        candidate = dict(index=index, tile=tile)
    return dict(index=index, candidate=candidate, chosen_us=chosen_us, default_us=default_us, source=source)


def table_of(choices, versions=None):
    table = LT.new_choice_table(VERSIONS if versions is None else versions)
    table['choices'].update(choices)
    return table


def key(shape, mode='burst'):
    return LT.choice_key(shape, mode)


def exact_gate(allowed=(0, 1, 2)):
    """A gelu_gate result that passed and found `allowed` exact for GELU_SHAPE."""
    name = LT.shape_name(GELU_SHAPE._asdict())
    return dict(exact=True, reason=None, exact_candidates={name: list(allowed)}, probe_max_abs=1e-7,
                max_abs=1e-7, max_rel=1e-6)


def refused_gate():
    return dict(exact=False, reason='probe max abs error 1e-3 > 1e-05', exact_candidates={})


def temporary_files(directory):
    """Names in `directory` that look like save_choice_table's temporary files."""
    names = []
    for name in os.listdir(directory):
        if name.endswith('.tmp'):
            names.append(name)
    return names


# --------------------------------------------------------------------------------------------------
# File helpers
# --------------------------------------------------------------------------------------------------

class ChoiceTableFileTest(unittest.TestCase):
    def test_choice_key_format(self):
        self.assertEqual(LT.choice_key(LT.GemmShape(3360, 3072, 192, False), 'burst'), 'burst|3360x3072x192|bias=0|gelu=0')
        self.assertEqual(LT.choice_key(LT.GemmShape(30, 2048, 192, True, True), 'sustained'),
                         'sustained|30x2048x192|bias=1|gelu=1')
        self.assertEqual(LT.choice_key((30, 192, 1024, True), 'burst'), 'burst|30x192x1024|bias=1|gelu=0')
        with self.assertRaisesRegex(ValueError, 'tune_mode must be one of'):
            LT.choice_key(SHAPE, 'hot')

    def test_save_and_load_round_trip(self):
        table = table_of({key(SHAPE): stored(1), key(SHAPE2, 'sustained'): stored(LT.TORCH_DEFAULT)})
        table['choices'][key(SHAPE)]['candidate']['waves'] = 0.3333333432674408  # a float32 value
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sub' / 'choices.json'
            self.assertEqual(LT.save_choice_table(table, path), str(path))
            loaded = LT.load_choice_table(path)
            self.assertEqual(loaded, table)
            text = path.read_text()
            self.assertTrue(text.endswith('}\n'))
            self.assertLess(text.index('burst|'), text.index('sustained|'))  # sorted keys
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o644)
            self.assertEqual(temporary_files(path.parent), [])

    def test_save_is_atomic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'choices.json'
            LT.save_choice_table(table_of({key(SHAPE): stored(1)}), path)
            before = path.read_text()
            broken = table_of({key(SHAPE2): stored(0)})
            broken['choices'][key(SHAPE2)]['chosen_us'] = object()  # json.dump fails half-way through the file
            with self.assertRaises(TypeError):
                LT.save_choice_table(broken, path)
            self.assertEqual(path.read_text(), before)
            self.assertEqual(temporary_files(directory), [])

    def test_load_rejects_bad_tables(self):
        bad_tables = [
            ([1, 2], 'not a format-1 choice table'),
            (dict(format=2, versions={}, choices={}), 'not a format-1 choice table'),
            (dict(format=1, versions={}), 'needs a "versions" and a "choices" object'),
            (dict(format=1, versions={}, choices={'k': 3}), 'is not an object'),
            (dict(format=1, versions={}, choices={'k': dict(index=0)}), "has no 'candidate'"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.json'
            for table, message in bad_tables:
                with self.subTest(message=message):
                    path.write_text(json.dumps(table))
                    with self.assertRaisesRegex(ValueError, message):
                        LT.load_choice_table(path)

    def test_merge_existing_entries_win_unless_refresh(self):
        base = table_of({key(SHAPE): stored(1), key(SHAPE2): stored(0)})
        new = table_of({key(SHAPE): stored(2), key(GELU_SHAPE): stored(LT.TORCH_DEFAULT)})
        merged = LT.merge_choice_tables(base, new)
        self.assertEqual(merged['choices'][key(SHAPE)]['index'], 1)
        self.assertEqual(merged['choices'][key(SHAPE2)]['index'], 0)
        self.assertEqual(merged['choices'][key(GELU_SHAPE)]['index'], LT.TORCH_DEFAULT)
        refreshed = LT.merge_choice_tables(base, new, refresh=True)
        self.assertEqual(refreshed['choices'][key(SHAPE)]['index'], 2)
        self.assertEqual(refreshed['choices'][key(SHAPE2)]['index'], 0)
        # The inputs are not changed, and the result does not share their entries.
        self.assertEqual(base['choices'][key(SHAPE)]['index'], 1)
        merged['choices'][key(SHAPE)]['candidate']['tile'] = 'changed'
        self.assertEqual(base['choices'][key(SHAPE)]['candidate']['tile'], 'tile1')

    def test_merge_needs_matching_versions(self):
        other = dict(VERSIONS, cublaslt_version=110000)
        with self.assertRaisesRegex(ValueError, 'different versions: cublaslt_version: 120000 -> 110000'):
            LT.merge_choice_tables(table_of({}), table_of({}, other))
        # The driver is optional: a table without it merges, and takes the other table's driver.
        no_driver = dict(VERSIONS, driver=None)
        merged = LT.merge_choice_tables(table_of({}, no_driver), table_of({key(SHAPE): stored(1)}))
        self.assertEqual(merged['versions']['driver'], DRIVER)
        self.assertEqual(list(merged['choices']), [key(SHAPE)])

    def test_versions_differences(self):
        self.assertEqual(LT.versions_differences(VERSIONS, dict(VERSIONS)), [])
        changed = dict(VERSIONS, device_name='NVIDIA A10G', torch='0.0.0')
        expected = ["device_name: 'fake L4' -> 'NVIDIA A10G'", f"torch: {torch.__version__!r} -> '0.0.0'"]
        self.assertEqual(LT.versions_differences(VERSIONS, changed), expected)
        # The driver is compared only when both sides know it.
        self.assertEqual(LT.versions_differences(VERSIONS, dict(VERSIONS, driver=None)), [])
        self.assertEqual(LT.versions_differences(VERSIONS, dict(VERSIONS, driver='560.1')),
                         ["driver: '550.54.15' -> '560.1'"])
        # Any other missing version is a difference.
        missing = dict(VERSIONS)
        del missing['cublaslt_version']
        self.assertEqual(LT.versions_differences(VERSIONS, missing), ['cublaslt_version: 120000 -> None'])

    def test_current_versions(self):
        with fake_process():
            self.assertEqual(LT.current_versions('cuda:0'), VERSIONS)
        self.assertEqual(LT.VERSION_KEYS, ('cublaslt_version', 'cuda_runtime', 'driver', 'device_name', 'torch'))

    def test_driver_version(self):
        line = ('NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  550.54.15  Release Build  '
                '(dvs-builder@U16)  Tue Mar  5 22:23:56 UTC 2024\n')
        with (mock.patch.dict(sys.modules, {'pynvml': None}),
              mock.patch('builtins.open', mock.mock_open(read_data=line))):
            self.assertEqual(LT.driver_version(), '550.54.15')
        with (mock.patch.dict(sys.modules, {'pynvml': None}),
              mock.patch('builtins.open', side_effect=OSError('no such file'))):
            self.assertIsNone(LT.driver_version())
        nvml = types.SimpleNamespace(nvmlInit=lambda: None, nvmlSystemGetDriverVersion=lambda: b'535.104.05')
        with mock.patch.dict(sys.modules, {'pynvml': nvml}):
            self.assertEqual(LT.driver_version(), '535.104.05')

    def test_merge_command_line(self):
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / 'assets' / 'lt_choices_l4.json'
            new = Path(directory) / 'run' / 'lt_choices_l4.json'
            LT.save_choice_table(table_of({key(SHAPE): stored(2), key(SHAPE2): stored(0)}), new)
            out = io.StringIO()
            # A missing existing table: the new one is copied.
            with contextlib.redirect_stdout(out):
                self.assertEqual(LT.main(['merge-choices', str(existing), str(new)]), 0)
            self.assertEqual(LT.load_choice_table(existing), LT.load_choice_table(new))
            self.assertIn('2 choices (2 added, 0 replaced)', out.getvalue())

            LT.save_choice_table(table_of({key(SHAPE): stored(1), key(GELU_SHAPE): stored(0)}), existing)
            merged_path = Path(directory) / 'merged.json'
            with contextlib.redirect_stdout(io.StringIO()):
                LT.main(['merge-choices', str(existing), str(new), '--out', str(merged_path)])
            merged = LT.load_choice_table(merged_path)
            self.assertEqual(merged['choices'][key(SHAPE)]['index'], 1)  # existing wins
            self.assertEqual(len(merged['choices']), 3)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                LT.main(['merge-choices', str(existing), str(new), '--refresh'])
            refreshed = LT.load_choice_table(existing)
            self.assertEqual(refreshed['choices'][key(SHAPE)]['index'], 2)
            self.assertIn('3 choices (1 added, 1 replaced)', out.getvalue())


# --------------------------------------------------------------------------------------------------
# Tuning with the table (fake GPU primitives)
# --------------------------------------------------------------------------------------------------

class ChoiceTableTuningTest(unittest.TestCase):
    def setUp(self):
        isolate_choice_table(self)
        LT.clear_choices()
        self.addCleanup(LT.clear_choices)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.report_count = 0

    def report_path(self):
        self.report_count += 1
        return self.directory / f'report_{self.report_count}.json'

    def write_table(self, choices, versions=None, name='committed.json'):
        path = self.directory / name
        LT.save_choice_table(table_of(choices, versions), path)
        return path

    def tune(self, shapes, gpu=None, mode='burst', gelu_gate=None):
        """tune_shapes in the fake process; returns (report, gpu, printed text)."""
        if gpu is None:
            gpu = FakeGpu()
        printed = io.StringIO()
        gate_patch = contextlib.nullcontext()
        if gelu_gate is not None:
            gate_patch = mock.patch.object(LT, 'gelu_gate', return_value=gelu_gate)
        with fake_process(), gpu.active(), gate_patch, contextlib.redirect_stdout(printed):
            report = LT.tune_shapes(shapes, device='cuda:0', tune_mode=mode, report_path=self.report_path())
        return report, gpu, printed.getvalue()

    def new_process(self):
        """What a new process starts with: an empty in-memory cache and a table read again from its files."""
        LT.clear_choices()
        LT.reset_choice_table()

    def test_table_hit_needs_no_timing(self):
        path = self.write_table({key(SHAPE): stored(1, chosen_us=7.5, default_us=9.0)})
        LT.use_choice_table(path)
        report, gpu, printed = self.tune([SHAPE, SHAPE])
        self.assertEqual(gpu.timed, [])
        self.assertEqual(gpu.log, [])
        self.assertEqual(gpu.last, 1)  # the numerical check ran candidate 1
        row = report['shapes'][0]
        self.assertEqual(row['choice_source'], 'table')
        self.assertEqual((row['chosen_index'], row['chosen_us'], row['default_us']), (1, 7.5, 9.0))
        self.assertEqual(row['speedup'], 9.0 / 7.5)
        self.assertEqual(row['calls'], 2)
        self.assertEqual(row['candidate_count'], 4)
        self.assertEqual(row['candidates'], [])
        self.assertEqual(row['table_source'], 'committed.json')
        self.assertLessEqual(row['max_abs_diff'], row['tolerance'])
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'burst'), 1)
        self.assertEqual(report['choice_table'], dict(active=True, paths=[str(path)], written=None, from_table=1,
                                                      tuned=0, retuned=0))
        self.assertIn('1 shapes from the table, 0 tuned', printed)
        json.dumps(report)
        # A second call reuses the cached entry: no check, no timing.
        gpu = FakeGpu()
        again, gpu, _ = self.tune([SHAPE], gpu)
        self.assertIsNone(gpu.last)
        self.assertEqual(again['shapes'][0]['choice_source'], 'table')

    def test_new_shapes_are_tuned_and_added(self):
        path = self.write_table({key(SHAPE): stored(1)})
        out_path = self.directory / 'out' / 'lt_choices_l4.json'
        LT.use_choice_table(path)
        with mock.patch.dict(os.environ, {LT.CHOICES_OUT_ENV: str(out_path)}):
            report, gpu, _ = self.tune([SHAPE, SHAPE2])
        self.assertEqual(gpu.timed, [LT.TORCH_DEFAULT, 0, 1, 2])  # SHAPE2 only
        sources = [row['choice_source'] for row in report['shapes']]
        self.assertEqual(sources, ['table', 'tuned'])
        self.assertEqual(report['shapes'][1]['chosen_index'], 0)
        self.assertNotIn('table_mismatch', report['shapes'][1])
        self.assertEqual(report['choice_table']['written'], str(out_path))
        written = LT.load_choice_table(out_path)
        self.assertEqual(written['versions'], VERSIONS)
        self.assertEqual(written['choices'][key(SHAPE)], stored(1))
        added = written['choices'][key(SHAPE2)]
        self.assertEqual(added, dict(index=0, candidate=dict(index=0, tile='tile0'), chosen_us=9.0, default_us=10.0,
                                     source=report['path']))
        # The committed table is only read.
        self.assertEqual(LT.load_choice_table(path), table_of({key(SHAPE): stored(1)}))

    def test_versions_mismatch_is_ignored_with_a_warning(self):
        path = self.write_table({key(SHAPE): stored(1)}, dict(VERSIONS, cublaslt_version=110000))
        out_path = self.directory / 'out.json'
        LT.use_choice_table(path)
        with mock.patch.dict(os.environ, {LT.CHOICES_OUT_ENV: str(out_path)}):
            report, gpu, printed = self.tune([SHAPE])
        self.assertIn(f'WARNING: choice table {path} ignored', printed)
        self.assertIn('cublaslt_version: 110000 -> 120000', printed)
        self.assertEqual(gpu.timed, [LT.TORCH_DEFAULT, 0, 1, 2])
        self.assertEqual(report['shapes'][0]['choice_source'], 'tuned')
        self.assertEqual(report['shapes'][0]['chosen_index'], 0)
        written = LT.load_choice_table(out_path)
        self.assertEqual(written['versions'], VERSIONS)
        self.assertEqual(written['choices'][key(SHAPE)]['index'], 0)
        # Another driver is a version mismatch too; an unknown driver is not.
        for driver, ignored in (('560.1', True), (None, False)):
            with self.subTest(driver=driver):
                self.new_process()
                path = self.write_table({key(SHAPE): stored(1)}, dict(VERSIONS, driver=driver), name='d.json')
                LT.use_choice_table(path)
                report, gpu, printed = self.tune([SHAPE])
                self.assertEqual('ignored' in printed, ignored)
                self.assertEqual(report['shapes'][0]['choice_source'], 'tuned' if ignored else 'table')

    def check_retuned(self, stored_entry, reason_text, expected_timed=(LT.TORCH_DEFAULT, 0, 1, 2)):
        path = self.write_table({key(SHAPE): stored_entry, key(SHAPE2): stored(2)})
        out_path = self.directory / 'out.json'
        LT.use_choice_table(path)
        with mock.patch.dict(os.environ, {LT.CHOICES_OUT_ENV: str(out_path)}):
            report, gpu, printed = self.tune([SHAPE, SHAPE2])
        self.assertEqual(gpu.timed, list(expected_timed))  # SHAPE only; SHAPE2 is a hit
        row = report['shapes'][0]
        self.assertEqual(row['choice_source'], 'tuned')
        self.assertIn(reason_text, row['table_mismatch'])
        self.assertIn(f'{key(SHAPE)} is tuned again', printed)
        self.assertEqual(row['chosen_index'], 0)
        self.assertEqual(report['choice_table']['retuned'], 1)
        self.assertEqual(report['shapes'][1]['choice_source'], 'table')
        written = LT.load_choice_table(out_path)
        self.assertEqual(written['choices'][key(SHAPE)]['index'], 0)  # replaced
        self.assertEqual(written['choices'][key(SHAPE)]['candidate'], dict(index=0, tile='tile0'))
        self.assertEqual(written['choices'][key(SHAPE2)], stored(2))

    def test_description_mismatch_retunes(self):
        self.check_retuned(stored(1, tile='a different tile'), 'candidate 1 changed')

    def test_failed_numerical_check_retunes(self):
        self.check_retuned(stored(3), 'candidate 3 fails the check')  # FakeGpu's candidate 3 is wrong

    def test_index_out_of_range_retunes(self):
        self.check_retuned(stored(7), 'stored index 7 is not among the 4 current candidates')

    def test_failing_candidate_retunes(self):
        gpu = FakeGpu()
        real_lt_linear = gpu.lt_linear

        def failing(x, w, bias, algo, epilogue=LT.EPILOGUE_AUTO):
            if algo == 1 and not gpu.timed:
                raise RuntimeError('lt_linear: cublasLtMatmul failed with cuBLAS status 15\nmore')
            return real_lt_linear(x, w, bias, algo, epilogue)

        gpu.lt_linear = failing
        path = self.write_table({key(SHAPE): stored(1)})
        LT.use_choice_table(path)
        report, gpu, _ = self.tune([SHAPE], gpu)
        self.assertEqual(report['shapes'][0]['table_mismatch'],
                         'candidate 1 failed: lt_linear: cublasLtMatmul failed with cuBLAS status 15')

    def test_torch_default_choice_is_used(self):
        path = self.write_table({key(SHAPE): stored(LT.TORCH_DEFAULT, chosen_us=10.0, default_us=10.0)})
        LT.use_choice_table(path)
        report, gpu, _ = self.tune([SHAPE])
        self.assertEqual(gpu.timed, [])
        self.assertIsNone(gpu.last)  # nothing to check: F.linear
        row = report['shapes'][0]
        self.assertEqual((row['choice_source'], row['chosen_index'], row['speedup']), ('table', LT.TORCH_DEFAULT, 1.0))
        self.assertEqual(LT.choice_for('cuda:0', SHAPE), LT.TORCH_DEFAULT)

    def test_mode_is_part_of_the_key(self):
        path = self.write_table({key(SHAPE, 'burst'): stored(2)})
        out_path = self.directory / 'out.json'
        LT.use_choice_table(path)
        with mock.patch.dict(os.environ, {LT.CHOICES_OUT_ENV: str(out_path)}):
            sustained, gpu, _ = self.tune([SHAPE], mode='sustained')
            # Not in the table for 'sustained': burst timing, then the heater and the sustained rounds.
            self.assertEqual(gpu.timed, [LT.TORCH_DEFAULT, 0, 1, 2])
            self.assertEqual(len(gpu.events('heater')), 1)
            self.assertEqual(sustained['shapes'][0]['choice_source'], 'tuned')
            self.assertEqual(sustained['shapes'][0]['chosen_index'], 1)
            burst, gpu, _ = self.tune([SHAPE], mode='burst')
            self.assertEqual(gpu.timed, [])
            self.assertEqual(burst['shapes'][0]['chosen_index'], 2)
        # The T07 per-mode cache and the table agree.
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'burst'), 2)
        self.assertEqual(LT.choice_for('cuda:0', SHAPE, 'sustained'), 1)
        written = LT.load_choice_table(out_path)
        self.assertEqual(written['choices'][key(SHAPE, 'burst')]['index'], 2)
        self.assertEqual(written['choices'][key(SHAPE, 'sustained')]['index'], 1)

        # A new process in 'sustained' mode: a table hit builds no heater and times nothing.
        self.new_process()
        LT.use_choice_table(out_path)
        again, gpu, _ = self.tune([SHAPE], mode='sustained')
        self.assertEqual((gpu.timed, gpu.log), ([], []))
        self.assertEqual(again['sustained']['heater_seconds'], 0.0)
        self.assertEqual(again['shapes'][0]['chosen_index'], 1)

    def test_gelu_shape_from_the_table(self):
        path = self.write_table({key(SHAPE): stored(1), key(GELU_SHAPE): stored(2, chosen_us=5.0)})
        LT.use_choice_table(path)
        report, gpu, _ = self.tune([GELU_SHAPE], gelu_gate=exact_gate())
        self.assertEqual(gpu.timed, [])
        self.assertEqual(gpu.epilogues[2], LT.EPILOGUE_GELU_BIAS)  # the check used the GELU epilogue
        row = report['shapes'][0]
        self.assertEqual(row['choice_source'], 'table')
        self.assertEqual((row['chosen_index'], row['bias_choice'], row['refused']), (2, 1, False))
        self.assertEqual((row['gelu'], row['epilogue']), (True, 'gelu_bias'))
        self.assertEqual(LT.choice_for('cuda:0', GELU_SHAPE), 2)
        self.assertEqual(LT.choice_for('cuda:0', SHAPE), 1)  # the twin came from the table too

    def test_gelu_index_the_gate_does_not_allow_retunes(self):
        path = self.write_table({key(SHAPE): stored(1), key(GELU_SHAPE): stored(2)})
        LT.use_choice_table(path)
        report, gpu, _ = self.tune([GELU_SHAPE], gelu_gate=exact_gate(allowed=(0, 1)))
        row = report['shapes'][0]
        self.assertEqual(row['choice_source'], 'tuned')
        self.assertIn('not exact on the GELU gate inputs', row['table_mismatch'])
        self.assertEqual(gpu.timed, [LT.TORCH_DEFAULT, 0, 1])  # the GELU default path, then candidates 0 and 1
        self.assertEqual(LT.active_choice_table()['choices'][key(GELU_SHAPE)]['index'], row['chosen_index'])

    def test_gelu_refused_gate_retunes_a_fused_choice(self):
        path = self.write_table({key(SHAPE): stored(1), key(GELU_SHAPE): stored(2)})
        LT.use_choice_table(path)
        report, gpu, _ = self.tune([GELU_SHAPE], gelu_gate=refused_gate())
        row = report['shapes'][0]
        self.assertIn('refused by the gate', row['table_mismatch'])
        self.assertEqual(gpu.timed, [LT.TORCH_DEFAULT])  # the unfused path only
        self.assertEqual((row['chosen_index'], row['refused'], row['candidate_count']), (LT.TORCH_DEFAULT, True, 0))
        entry = LT.active_choice_table()['choices'][key(GELU_SHAPE)]
        self.assertEqual((entry['index'], entry['candidate']), (LT.TORCH_DEFAULT, None))
        # A stored TORCH_DEFAULT is a hit even when the gate refuses (the same refused entry as gelu_autotune's).
        self.new_process()
        LT.use_choice_table(path)
        LT.save_choice_table(table_of({key(SHAPE): stored(1), key(GELU_SHAPE): stored(LT.TORCH_DEFAULT)}), path)
        report, gpu, _ = self.tune([GELU_SHAPE], gelu_gate=refused_gate())
        row = report['shapes'][0]
        self.assertEqual(gpu.timed, [])
        self.assertEqual((row['choice_source'], row['refused'], row['candidate_count']), ('table', True, 0))
        self.assertIn('refused by the gate', row['refusal'])

    def test_direct_lt_autotune(self):
        path = self.write_table({key(SHAPE): stored(1)})
        LT.use_choice_table(path)
        gpu = FakeGpu()
        with fake_process(), gpu.active(), contextlib.redirect_stdout(io.StringIO()):
            hit = LT.lt_autotune(SHAPE, device='cuda:0')
            self.assertEqual((hit['choice_source'], hit['chosen_index'], gpu.timed), ('table', 1, []))
            # from_table=False times every candidate and does not replace the stored choice.
            LT.clear_choices()
            timed = LT.lt_autotune(SHAPE, device='cuda:0', from_table=False)
            fresh = LT.lt_autotune(SHAPE2, device='cuda:0')
        self.assertEqual(gpu.timed, [LT.TORCH_DEFAULT, 0, 1, 2] * 2)
        self.assertEqual((timed['choice_source'], timed['chosen_index']), ('tuned', 0))
        self.assertEqual(LT.choice_for('cuda:0', SHAPE), 0)
        table = LT.active_choice_table()
        self.assertEqual(table['choices'][key(SHAPE)], stored(1))
        self.assertEqual(table['choices'][key(SHAPE2)]['source'], 'direct lt_autotune / gelu_autotune call')
        self.assertEqual(fresh['choice_source'], 'tuned')

    def test_environment_tables(self):
        committed = self.write_table({key(SHAPE): stored(1)})
        out_path = self.directory / 'run' / 'lt_choices_l4.json'
        environment = {LT.CHOICES_ENV: str(committed), LT.CHOICES_OUT_ENV: str(out_path)}
        with mock.patch.dict(os.environ, environment):
            # Step 1 of a launch: the committed table; SHAPE2 is tuned; the merged table goes to $OUT.
            report, gpu, printed = self.tune([SHAPE, SHAPE2])
            self.assertIn(f'choice table {committed}: 1 choices', printed)
            self.assertEqual([row['choice_source'] for row in report['shapes']], ['table', 'tuned'])
            self.assertEqual(report['choice_table']['paths'], [str(committed)])
            written = LT.load_choice_table(out_path)
            self.assertEqual(sorted(written['choices']), sorted([key(SHAPE), key(SHAPE2)]))

            # Another process adds a choice to the file meanwhile: the next save of this process keeps it.
            extra = key(LT.GemmShape(8, 8, 8, False))
            other = LT.load_choice_table(out_path)
            other['choices'][extra] = stored(0)
            LT.save_choice_table(other, out_path)
            self.tune([SHAPE])
            self.assertIn(extra, LT.load_choice_table(out_path)['choices'])

            # Step 2 (a new process): it reads the committed table and step 1's table; SHAPE2 is not re-tuned.
            self.new_process()
            report, gpu, _ = self.tune([SHAPE2, GELU_SHAPE], gelu_gate=exact_gate())
            self.assertEqual(report['choice_table']['paths'], [str(committed), str(out_path)])
            self.assertEqual(report['shapes'][0]['choice_source'], 'table')
            self.assertEqual(report['shapes'][1]['choice_source'], 'tuned')
            self.assertEqual(gpu.timed, [LT.TORCH_DEFAULT, 0, 1, 2])  # the GELU shape only
            written = LT.load_choice_table(out_path)
            self.assertEqual(sorted(written['choices']), sorted([key(SHAPE), key(SHAPE2), extra, key(GELU_SHAPE)]))
            self.assertEqual(written['choices'][key(SHAPE2)]['source'], str(self.directory / 'report_1.json'))
        self.assertEqual(LT.load_choice_table(committed), table_of({key(SHAPE): stored(1)}))  # never written

    def test_only_the_out_variable_starts_an_empty_table(self):
        out_path = self.directory / 'lt_choices_l4.json'
        with mock.patch.dict(os.environ, {LT.CHOICES_OUT_ENV: str(out_path)}):
            report, gpu, printed = self.tune([SHAPE])
            self.assertEqual(report['choice_table']['paths'], [])
            self.assertEqual(report['shapes'][0]['choice_source'], 'tuned')
            self.assertEqual(LT.load_choice_table(out_path)['choices'][key(SHAPE)]['index'], 0)
            self.new_process()
            report, gpu, _ = self.tune([SHAPE])
            self.assertEqual((report['shapes'][0]['choice_source'], gpu.timed), ('table', []))
        # A missing $LEWM_LT_CHOICES file starts empty too (with a message).
        self.new_process()
        missing = self.directory / 'missing.json'
        with mock.patch.dict(os.environ, {LT.CHOICES_ENV: str(missing)}):
            report, gpu, printed = self.tune([SHAPE])
        self.assertIn(f'choice table {missing} does not exist', printed)
        self.assertEqual(report['shapes'][0]['choice_source'], 'tuned')
        self.assertFalse(missing.exists())

    def test_no_table_by_default(self):
        report, gpu, printed = self.tune([SHAPE])
        self.assertEqual(report['choice_table'], dict(active=False, paths=[], written=None, from_table=0, tuned=1,
                                                      retuned=0))
        self.assertEqual(report['shapes'][0]['choice_source'], 'tuned')
        self.assertNotIn('choice table', printed)
        self.assertIsNone(LT.active_choice_table())
        self.assertEqual(os.listdir(self.directory), ['report_1.json'])

    def test_use_choice_table_none_ignores_the_environment(self):
        committed = self.write_table({key(SHAPE): stored(1)})
        out_path = self.directory / 'out.json'
        with mock.patch.dict(os.environ, {LT.CHOICES_ENV: str(committed), LT.CHOICES_OUT_ENV: str(out_path)}):
            LT.use_choice_table(None)
            report, gpu, _ = self.tune([SHAPE])
        self.assertEqual(report['shapes'][0]['choice_source'], 'tuned')
        self.assertFalse(report['choice_table']['active'])
        self.assertFalse(out_path.exists())

    def test_summarize_report(self):
        path = self.write_table({key(SHAPE): stored(1)})
        LT.use_choice_table(path)
        report, _, _ = self.tune([SHAPE, SHAPE2])
        summary = LT.summarize_report(report)
        self.assertEqual(summary['chosen'][LT.shape_name(SHAPE._asdict())]['source'], 'table')
        self.assertEqual(summary['chosen'][LT.shape_name(SHAPE2._asdict())]['source'], 'tuned')
        self.assertEqual((summary['choice_table']['from_table'], summary['choice_table']['tuned']), (1, 1))
        old = dict(shapes=[dict(m=1, n=2, k=3, has_bias=False, chosen_index=0, calls=1, default_us=1.0, chosen_us=1.0,
                                candidate_count=1)], weighted=dict(default_us=1.0, chosen_us=1.0, speedup=1.0))
        old_summary = LT.summarize_report(old)
        self.assertEqual(old_summary['chosen']['M1_N2_K3_nobias']['source'], 'tuned')
        self.assertNotIn('choice_table', old_summary)


# --------------------------------------------------------------------------------------------------
# tools/aws/run_queue.sh
# --------------------------------------------------------------------------------------------------

def choice_block():
    """The choice-table block of run_queue.sh (between its two marker comments)."""
    text = RUN_QUEUE.read_text()
    start = text.index(BLOCK_START)
    end = text.index(BLOCK_END) + len(BLOCK_END)
    return text[start:end]


class RunQueueChoiceTableTest(unittest.TestCase):
    def test_bash_syntax(self):
        run = subprocess.run(['bash', '-n', str(RUN_QUEUE)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_block_runs_before_the_steps(self):
        text = RUN_QUEUE.read_text()
        self.assertEqual(text.count(BLOCK_START), 1)
        self.assertLess(text.index('export OUT PY REPO'), text.index(BLOCK_START))
        self.assertLess(text.index(BLOCK_END), text.index('while IFS= read -r line'))

    def run_block(self, repo, out):
        script = ('set -uo pipefail\n' + choice_block() + '\n'
                  'printf "IN=[%s]\\nOUT_TABLE=[%s]\\n" "${LEWM_LT_CHOICES-<unset>}" "$LEWM_LT_CHOICES_OUT"\n'
                  'bash -c \'printf "CHILD_IN=[%s] CHILD_OUT=[%s]\\n" "${LEWM_LT_CHOICES-<unset>}" '
                  '"$LEWM_LT_CHOICES_OUT"\'\n')
        env = dict(os.environ, REPO=str(repo), OUT=str(out), LEWM_LT_CHOICES='/stale/table.json')
        env.pop('LEWM_LT_CHOICES_OUT', None)
        run = subprocess.run(['bash', '-c', script], env=env, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        return run.stdout

    def test_exports_with_and_without_a_committed_table(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory) / 'repo'
            out = Path(directory) / 'results' / 'run'
            committed = repo / 'lewm' / 'assets' / 'lt_choices_l4.json'
            committed.parent.mkdir(parents=True)
            out_table = out / 'lt_choices_l4.json'

            printed = self.run_block(repo, out)
            self.assertIn('IN=[<unset>]', printed)  # no committed table: start empty (a stale value is dropped)
            self.assertIn(f'OUT_TABLE=[{out_table}]', printed)
            self.assertIn(f'CHILD_IN=[<unset>] CHILD_OUT=[{out_table}]', printed)
            self.assertIn('none at', printed)

            committed.write_text('{}')
            printed = self.run_block(repo, out)
            self.assertIn(f'IN=[{committed}]', printed)
            self.assertIn(f'CHILD_IN=[{committed}] CHILD_OUT=[{out_table}]', printed)  # exported to the steps
            self.assertIn(f'[queue] cuBLASLt choice table: {committed}', printed)


# --------------------------------------------------------------------------------------------------
# GPU (CUDA and LEWM_CANDIDATE_TESTS=1)
# --------------------------------------------------------------------------------------------------

GPU_SHAPES = (
    LT.GemmShape(1680, 3072, 192, False),
    LT.GemmShape(1680, 192, 1024, True),
)


@unittest.skipUnless(GPU_TESTS, 'needs CUDA and LEWM_CANDIDATE_TESTS=1')
class ChoiceTableCudaTest(unittest.TestCase):
    """T08 on CUDA: a second (fresh-cache) tuning from the table gives the same indices without any timing."""

    @classmethod
    def setUpClass(cls):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        LT.ensure_workspace()

    def setUp(self):
        isolate_choice_table(self)
        LT.clear_choices()
        self.addCleanup(LT.clear_choices)

    def test_second_tuning_comes_from_the_table(self):
        device = torch.device('cuda', torch.cuda.current_device())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'lt_choices.json'
            LT.use_choice_table(path)  # missing: starts empty
            with mock.patch.dict(os.environ, {LT.CHOICES_OUT_ENV: str(path)}):
                first = LT.tune_shapes(GPU_SHAPES, device=device, report_path=Path(directory) / 'first.json')
            table = LT.load_choice_table(path)
            self.assertEqual(table['versions'], LT.current_versions(device))
            self.assertEqual(len(table['choices']), 2)
            for row in first['shapes']:
                self.assertEqual(row['choice_source'], 'tuned')
            print(f"\n[t08] versions {table['versions']}", flush=True)

            # A fresh in-memory cache, as in a new process (the extension keeps its candidate lists).
            LT.clear_choices()
            LT.use_choice_table(path)
            with (mock.patch.object(LT, 'time_in_graph', side_effect=AssertionError('timed')),
                  mock.patch.object(LT, 'Heater', side_effect=AssertionError('heater built'))):
                second = LT.tune_shapes(GPU_SHAPES, device=device, report_path=Path(directory) / 'second.json')
        for before, after in zip(first['shapes'], second['shapes']):
            shape = LT.GemmShape(before['m'], before['n'], before['k'], before['has_bias'])
            with self.subTest(shape=shape):
                print(f"[t08] {LT.shape_name(before)}: tuned {before['chosen_index']} ({before['chosen_us']:.2f} us), "
                      f"from the table {after['chosen_index']}, check max abs diff {after['max_abs_diff']}", flush=True)
                self.assertEqual(after['choice_source'], 'table')
                self.assertEqual(after['chosen_index'], before['chosen_index'])
                self.assertEqual(after['chosen_us'], before['chosen_us'])
                self.assertEqual(LT.choice_for(device, shape), before['chosen_index'])
                if after['chosen_index'] != LT.TORCH_DEFAULT:
                    x, w, bias = LT.random_problem(shape, device, seed=81)
                    reference = F.linear(x, w, bias)
                    out = LT.lt_linear(x, w, bias, after['chosen_index'])
                    torch.cuda.synchronize(device)
                    self.assertLessEqual(float((out - reference).abs().max()), LT.tolerance_of(reference))
        self.assertEqual(second['choice_table']['from_table'], 2)


if __name__ == '__main__':
    unittest.main()
