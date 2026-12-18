"""T09 tests: CUTLASS FP32 SIMT GEMM candidates for lt_gemm's per-shape tuner (cutlass_gemm.py, csrc/cutlass_simt.cu).

CPU: the choice encoding and backend sets (a CUTLASS choice never serves the default set); `linear` / linear_gelu
dispatch to lewm::cutlass_linear; the kernel registry (KERNEL_TABLE) matches the .cu table; the source and build
flags use SIMT FP32 multiply-add only; the loader fails cleanly without headers, CUDA or a working build; tuning
with fake GPU primitives (CUTLASS rows are checked, timed and can win) and the choice table keys; the gemm_backends
planner option, profile_request and the T09 configs; tools/aws/get_cutlass.sh never fails the setup.
GPU (CUDA and LEWM_CANDIDATE_TESTS=1): every CUTLASS candidate vs F.linear on the real shapes, CUTLASS inside
torch.compile with CUDA graph replay, the split-K workspace, and the _cut runner vs the merge_lt runner at R = 8.

Run: cd lewm && python -m unittest test_t09_cutlass -v
GPU: cd lewm && LEWM_CANDIDATE_TESTS=1 python -m unittest test_t09_cutlass.CutlassCudaTest -v
"""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import types
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

import benchmark as B
import cuda_planner as CP
import cutlass_gemm as CG
import fast_rollout as FR
import lt_gemm as LT
import model as M
import optimized as O
import profile_request as P
import throughput as T
from cuda_planner import ConcurrentRunner, WholeSearchCUDAGraph
from test_t07_tune_mode import FakeCudaInput, FakeGpu, FakeOutput, fake_cuda_model, isolate_choice_table, median_factor
from test_t08_choice_table import fake_process, table_of

REPO_ROOT = Path(__file__).resolve().parent.parent
CUTLASS_SOURCE = Path(__file__).resolve().parent / 'csrc' / 'cutlass_simt.cu'
LT_SOURCE = Path(__file__).resolve().parent / 'csrc' / 'lt_linear.cpp'
GET_CUTLASS = REPO_ROOT / 'tools' / 'aws' / 'get_cutlass.sh'
REMOTE_SETUP = REPO_ROOT / 'tools' / 'aws' / 'remote_setup.sh'
GPU_TESTS = torch.cuda.is_available() and os.environ.get('LEWM_CANDIDATE_TESTS') == '1'
REAL_PIP_CUTLASS_INCLUDE = CG.pip_cutlass_include
REAL_BUILD_DIRECTORY = CG.build_directory

CUT = ('cublaslt', 'cutlass')
SHAPE = LT.GemmShape(64, 32, 16, True)
SHAPE2 = LT.GemmShape(32, 16, 64, False)
GELU_SHAPE = LT.GemmShape(64, 32, 16, True, True)
OFFSET = LT.CUTLASS_OFFSET

# Fake us per call (keys: TORCH_DEFAULT, cuBLASLt index, CUTLASS choice index). cuBLASLt 3 and CUTLASS kernel 2 are
# wrong (FakeGpu bad=(3,), FakeCutlass bad=(2,)). Burst: CUTLASS kernel 1 (7.0 us) wins. Sustained: cuBLASLt 1 wins.
BURST_US = {LT.TORCH_DEFAULT: 10.0, 0: 9.0, 1: 9.5, 2: 12.0, 3: 5.0, OFFSET: 8.5, OFFSET + 1: 7.0, OFFSET + 2: 3.0}
SUSTAINED_US = {LT.TORCH_DEFAULT: 10.0, 0: 9.8, 1: 8.0, 2: 11.0, 3: 4.0, OFFSET: 9.9, OFFSET + 1: 8.5,
                OFFSET + 2: 1.0}

BASE = 'optimized_tree_cuda_cond_merge_lt'
CUT_CONFIG = 'optimized_tree_cuda_cond_merge_lt_cut'
EXPECTED_T09 = {
    'optimized_tree_cuda_cond_merge_lt_cut': 'optimized_tree_cuda_cond_merge_lt',
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_cut': 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy',
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cut': 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4',
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_cut': 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy',
}
# CUTLASS's sm80 SIMT SGEMM configurations (cutlass_library generator.py, GenerateSM80_Simt_f32): tile -> warp tile.
CUTLASS_SM80_SIMT = {
    (256, 128, 8): (64, 64, 8),
    (128, 256, 8): (64, 64, 8),
    (128, 128, 8): (32, 64, 8),
    (128, 64, 8): (64, 32, 8),
    (64, 128, 8): (32, 64, 8),
    (64, 64, 8): (32, 64, 8),
    (128, 32, 8): (64, 32, 8),
    (32, 128, 8): (32, 64, 8),
}
# Tokens that must not appear in the CUTLASS source: tensor cores, TF32, reduced precision, fast math.
FORBIDDEN_TOKENS = ('OpClassTensorOp', 'OpClassWmmaTensorOp', 'tfloat32', 'TF32', 'tf32', 'OpMultiplyAddFast',
                    'half_t', 'bfloat16_t', '__half', 'fast_math', 'ftz', 'prec-div', 'prec-sqrt', 'Ofast',
                    'OpMultiplyAddComplex', 'int8_t')


class FakeCutlass:
    """CUTLASS on the CPU for lt_gemm's tuning code: `count` fake kernels (kernels in `bad` return a wrong result).

    Its calls set gpu.last to the choice index, so FakeGpu's timing knows which candidate a timing call runs.
    """

    def __init__(self, gpu, count=3, bad=(2,), version='3.5.1'):
        self.gpu = gpu
        self.count = count
        self.bad = set(bad)
        self.version = version
        self.calls = []
        self.description_calls = 0

    def descriptions(self, device=None):
        self.description_calls += 1
        rows = []
        for kernel in range(self.count):
            rows.append(dict(index=kernel, name=f'simt_fake_{kernel}', tile=[64, 64, 8], warp=[32, 64, 8], stages=5,
                             split_k=1, cutlass_version=self.version))
        return rows

    def call(self, x, w, bias, index):
        self.gpu.last = index
        self.calls.append(index)
        out = F.linear(x, w, bias)
        if index - OFFSET in self.bad:
            out = out + 1.0
        return out

    @contextlib.contextmanager
    def active(self):
        patches = [mock.patch.object(LT, 'cutlass_descriptions', side_effect=self.descriptions),
                   mock.patch.object(LT, 'cutlass_call', side_effect=self.call)]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            yield self


def fake_gpu():
    return FakeGpu(burst_us=BURST_US, sustained_us=SUSTAINED_US)


def cutlass_stored(kernel, version='3.5.1', chosen_us=7.0, default_us=10.0, source='committed.json'):
    """A table entry for CUTLASS kernel `kernel` as FakeCutlass describes it."""
    candidate = dict(index=kernel, name=f'simt_fake_{kernel}', tile=[64, 64, 8], warp=[32, 64, 8], stages=5,
                     split_k=1, cutlass_version=version)
    return dict(index=OFFSET + kernel, candidate=candidate, chosen_us=chosen_us, default_us=default_us,
                source=source, backend='cutlass')


# --------------------------------------------------------------------------------------------------
# Choice encoding and backend sets
# --------------------------------------------------------------------------------------------------

class ChoiceEncodingTest(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(LT.TORCH_DEFAULT, -1)
        self.assertEqual(LT.CUTLASS_OFFSET, 1000)
        self.assertEqual(LT.GEMM_BACKENDS, ('cublaslt', 'cutlass'))
        self.assertEqual(LT.DEFAULT_GEMM_BACKENDS, ('cublaslt',))
        # Every cuBLASLt index stays below the offset (the extension keeps at most 64 algorithms per shape).
        match = re.search(r'MAX_CANDIDATES = (\d+);', LT_SOURCE.read_text())
        self.assertIsNotNone(match)
        self.assertLess(int(match.group(1)), LT.CUTLASS_OFFSET)

    def test_encode_and_decode(self):
        cases = [(LT.TORCH_DEFAULT, 'torch', False), (0, 'cublaslt', False), (63, 'cublaslt', False),
                 (999, 'cublaslt', False), (1000, 'cutlass', True), (1011, 'cutlass', True)]
        for index, backend, is_cutlass in cases:
            with self.subTest(index=index):
                self.assertEqual(LT.choice_backend(index), backend)
                self.assertEqual(LT.is_cutlass_index(index), is_cutlass)
        self.assertEqual(LT.cutlass_choice_index(0), 1000)
        self.assertEqual(LT.cutlass_choice_index(11), 1011)
        self.assertEqual(LT.cutlass_choice_index(7) - LT.CUTLASS_OFFSET, 7)

    def test_backend_counts(self):
        rows = [dict(chosen_index=-1), dict(chosen_index=0), dict(chosen_index=2), dict(chosen_index=1004)]
        self.assertEqual(LT.backend_counts(rows), dict(torch=1, cublaslt=2, cutlass=1))


class BackendSetTest(unittest.TestCase):
    def setUp(self):
        LT.clear_choices()
        self.addCleanup(LT.clear_choices)

    def test_check_gemm_backends(self):
        self.assertEqual(LT.check_gemm_backends(('cublaslt',)), ('cublaslt',))
        self.assertEqual(LT.check_gemm_backends(['cutlass', 'cublaslt']), CUT)  # GEMM_BACKENDS order
        bad = ['cublaslt', ('cutlass',), (), ('cublaslt', 'triton'), ('cublaslt', 'cublaslt')]
        for backends in bad:
            with self.subTest(backends=backends):
                with self.assertRaises(ValueError):
                    LT.check_gemm_backends(backends)

    def test_using_gemm_backends(self):
        self.assertEqual(LT.active_gemm_backends(), ('cublaslt',))
        with LT.using_gemm_backends(['cutlass', 'cublaslt']) as active:
            self.assertEqual(active, CUT)
            self.assertEqual(LT.active_gemm_backends(), CUT)
            with LT.using_gemm_backends(('cublaslt',)):
                self.assertEqual(LT.active_gemm_backends(), ('cublaslt',))
            self.assertEqual(LT.active_gemm_backends(), CUT)
        self.assertEqual(LT.active_gemm_backends(), ('cublaslt',))
        with self.assertRaisesRegex(RuntimeError, 'boom'):
            with LT.using_gemm_backends(CUT):
                raise RuntimeError('boom')
        self.assertEqual(LT.active_gemm_backends(), ('cublaslt',))
        with self.assertRaises(ValueError):
            with LT.using_gemm_backends(('cutlass',)):
                pass

    def test_shape_key_includes_the_backend_set(self):
        plain = LT.shape_key('cuda:0', SHAPE, 'burst')
        self.assertEqual(plain, (0, 64, 32, 16, True, False, 'burst'))  # the T07 key, unchanged
        cut = LT.shape_key('cuda:0', SHAPE, 'burst', CUT)
        self.assertEqual(cut, (0, 64, 32, 16, True, False, 'burst', 'cublaslt+cutlass'))
        self.assertNotEqual(plain, cut)
        with LT.using_gemm_backends(CUT):
            self.assertEqual(LT.shape_key('cuda:0', SHAPE, 'burst'), cut)
            self.assertEqual(LT.shape_key('cuda:0', SHAPE, 'burst', ('cublaslt',)), plain)
            with LT.using_tune_mode('sustained'):
                self.assertEqual(LT.shape_key('cuda:0', SHAPE)[6:], ('sustained', 'cublaslt+cutlass'))

    def test_choice_key(self):
        shape = LT.GemmShape(3360, 3072, 192, False)
        self.assertEqual(LT.choice_key(shape, 'burst'), 'burst|3360x3072x192|bias=0|gelu=0')  # T08 format unchanged
        expected = 'burst|3360x3072x192|bias=0|gelu=0|backends=cublaslt+cutlass'
        self.assertEqual(LT.choice_key(shape, 'burst', CUT), expected)
        with LT.using_gemm_backends(CUT):
            self.assertEqual(LT.choice_key(shape, 'burst'), expected)
            self.assertEqual(LT.choice_key(shape, 'burst', ('cublaslt',)), 'burst|3360x3072x192|bias=0|gelu=0')
        self.assertEqual(LT.choice_key((30, 192, 1024, True), 'sustained', CUT),
                         'sustained|30x192x1024|bias=1|gelu=0|backends=cublaslt+cutlass')

    def test_cache_per_backend_set(self):
        with LT.using_gemm_backends(CUT):
            LT.set_choice('cuda:0', SHAPE, OFFSET + 4)
            self.assertEqual(LT.choice_for('cuda:0', SHAPE), OFFSET + 4)
        # The default set never sees a choice made with CUTLASS candidates.
        self.assertIsNone(LT.choice_for('cuda:0', SHAPE))
        LT.set_choice('cuda:0', SHAPE, 2)
        self.assertEqual(LT.choice_for('cuda:0', SHAPE), 2)
        with LT.using_gemm_backends(CUT):
            self.assertEqual(LT.choice_for('cuda:0', SHAPE), OFFSET + 4)

    def test_resolve_gemm_backends(self):
        # The default set needs no CUTLASS (and no CUDA).
        with mock.patch.object(CG, 'available', side_effect=AssertionError('not called')):
            self.assertEqual(LT.resolve_gemm_backends(('cublaslt',)), ('cublaslt',))
        with mock.patch.object(CG, 'available', return_value=True):
            self.assertEqual(LT.resolve_gemm_backends(['cutlass', 'cublaslt']), CUT)
        printed = io.StringIO()
        with (mock.patch.object(CG, 'available', return_value=False),
              mock.patch.object(CG, 'unavailable_reason', return_value='no headers'),
              contextlib.redirect_stdout(printed)):
            self.assertEqual(LT.resolve_gemm_backends(CUT), ('cublaslt',))
        self.assertIn('without cutlass (no headers)', printed.getvalue())


# --------------------------------------------------------------------------------------------------
# linear dispatch
# --------------------------------------------------------------------------------------------------

def fake_cutlass_linear(x, weight, bias, kernel_index, epilogue=CG.EPILOGUE_AUTO):
    return FakeOutput(('cutlass', kernel_index), epilogue)


class LinearDispatchTest(unittest.TestCase):
    def setUp(self):
        LT.clear_choices()
        self.addCleanup(LT.clear_choices)

    def test_cutlass_choice_calls_cutlass_linear(self):
        x = FakeCudaInput(64, 16)
        weight = torch.zeros(32, 16)
        bias = torch.zeros(32)
        with LT.using_gemm_backends(CUT):
            LT.set_choice('cuda:0', SHAPE, OFFSET + 5)
        with (mock.patch.object(CG, 'cutlass_linear', side_effect=fake_cutlass_linear) as cutlass,
              mock.patch.object(LT, 'lt_linear') as lt_linear,
              mock.patch.object(LT, 'lt_linear_rows') as lt_rows):
            with LT.using_gemm_backends(CUT):
                self.assertEqual(LT.linear(x, weight, bias).index, ('cutlass', 5))
                self.assertEqual(LT.linear(x, weight, bias, row_strided=True).index, ('cutlass', 5))
            lt_linear.assert_not_called()
            lt_rows.assert_not_called()
            self.assertEqual(cutlass.call_count, 2)
            # Without the backend set the CUTLASS choice is invisible: F.linear.
            with mock.patch.object(LT.F, 'linear', return_value='flinear'):
                self.assertEqual(LT.linear(x, weight, bias), 'flinear')
            self.assertEqual(cutlass.call_count, 2)

    def test_cublaslt_choice_under_the_cutlass_set(self):
        x = FakeCudaInput(64, 16)
        weight = torch.zeros(32, 16)
        with LT.using_gemm_backends(CUT):
            LT.set_choice('cuda:0', LT.GemmShape(64, 32, 16, False), 3)
            with (mock.patch.object(CG, 'cutlass_linear') as cutlass,
                  mock.patch.object(LT, 'lt_linear', side_effect=lambda *args: FakeOutput('lt', args[3])),
                  mock.patch.object(LT, 'lt_linear_rows', side_effect=lambda *args: FakeOutput('rows', args[3]))):
                self.assertEqual(LT.linear(x, weight, None).index, 'lt')
                self.assertEqual(LT.linear(x, weight, None, row_strided=True).index, 'rows')
            cutlass.assert_not_called()

    def test_linear_gelu(self):
        x = FakeCudaInput(64, 16)
        weight = torch.zeros(32, 16)
        bias = torch.zeros(32)
        with LT.using_gemm_backends(CUT):
            # T10: a CUTLASS GELU choice runs CUTLASS GELU kernel 0 with the GELU epilogue.
            LT.set_choice('cuda:0', GELU_SHAPE, OFFSET)
            with mock.patch.object(CG, 'cutlass_linear', side_effect=fake_cutlass_linear):
                out = LT.linear_gelu(x, weight, bias)
            self.assertEqual((out.index, out.epilogue), (('cutlass', 0), CG.EPILOGUE_GELU_BIAS))
            # The unfused default path runs the bias twin's CUTLASS choice + a separate GELU.
            LT.set_choice('cuda:0', GELU_SHAPE, LT.TORCH_DEFAULT)
            LT.set_choice('cuda:0', SHAPE, OFFSET + 1)
            with (mock.patch.object(CG, 'cutlass_linear', side_effect=fake_cutlass_linear),
                  mock.patch.object(LT.F, 'gelu', side_effect=lambda out, approximate='none': out)):
                self.assertEqual(LT.linear_gelu(x, weight, bias).index, ('cutlass', 1))


# --------------------------------------------------------------------------------------------------
# The candidate registry, the source and the build flags
# --------------------------------------------------------------------------------------------------

def source_table():
    """The candidate rows of csrc/cutlass_simt.cu table(): ((tile), (warp), stages, split_k) per candidate<...>(n)."""
    text = CUTLASS_SOURCE.read_text()
    pattern = r'candidate<(\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\d+)>\((\d+)\)'
    rows = []
    for match in re.finditer(pattern, text):
        numbers = [int(value) for value in match.groups()]
        rows.append((tuple(numbers[0:3]), tuple(numbers[3:6]), numbers[6], numbers[7]))
    return tuple(rows)


def code_lines(text):
    """The source without // comments (the strict-FP32 token check looks at code only)."""
    lines = []
    for line in text.splitlines():
        lines.append(line.split('//')[0])
    return '\n'.join(lines)


class RegistryTest(unittest.TestCase):
    def test_kernel_table(self):
        table = CG.KERNEL_TABLE
        self.assertGreaterEqual(len(table), 8)
        self.assertLessEqual(len(table), 12)
        self.assertEqual(len(set(table)), len(table))
        CG.check_table(table)
        split_kernels = set()
        for tile, warp, stages, split_k in table:
            with self.subTest(tile=tile, stages=stages, split_k=split_k):
                self.assertEqual(CUTLASS_SM80_SIMT.get(tile), warp)  # CUTLASS's own warp tile for this tile
                self.assertIn(stages, (3, 4, 5))
                if split_k > 1:
                    # A split-K row reuses the kernel of a split_k = 1 row (the same instantiation).
                    self.assertIn((tile, warp, stages, 1), table)
                    split_kernels.add((tile, warp, stages))
        splits = set()
        for row in table:
            splits.add(row[3])
        self.assertEqual(splits, {1, 2, 4})
        self.assertGreaterEqual(len(split_kernels), 2)
        self.assertLessEqual(len(split_kernels), 3)
        # The task's tiles: 256x128, 128x256, 128x128, 128x64, 64x128, 64x64.
        tiles = set()
        for row in table:
            tiles.add(row[0][:2])
        for tile in ((256, 128), (128, 256), (128, 128), (128, 64), (64, 128), (64, 64)):
            self.assertIn(tile, tiles)

    def test_check_table_rejects_bad_rows(self):
        bad_rows = [((128, 128, 8), (48, 64, 8), 4, 1),    # not a whole number of warp tiles
                    ((256, 256, 8), (32, 32, 8), 4, 1),    # 64 warps
                    ((128, 128, 16), (32, 64, 16), 4, 1),  # K 16
                    ((128, 128, 8), (32, 64, 8), 2, 1),    # 2 stages
                    ((128, 128, 8), (32, 64, 8), 4, 3)]    # split-K 3
        for row in bad_rows:
            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    CG.check_table([row])

    def test_registry_descriptions(self):
        rows = CG.registry()
        self.assertEqual(len(rows), len(CG.KERNEL_TABLE))
        names = set()
        for index, row in enumerate(rows):
            with self.subTest(index=index):
                self.assertEqual(tuple(row), CG.DESCRIPTION_KEYS)
                self.assertEqual(row['index'], index)
                tile, warp, stages, split_k = CG.KERNEL_TABLE[index]
                self.assertEqual((row['tile'], row['warp'], row['stages'], row['split_k']),
                                 (list(tile), list(warp), stages, split_k))
                # The T08 description check compares a stored (JSON) description with this one.
                self.assertEqual(json.loads(json.dumps(row)), row)
                names.add(row['name'])
        self.assertEqual(len(names), len(rows))
        self.assertEqual(rows[0]['name'], 'simt_sgemm_256x128_8x4')
        self.assertEqual(CG.kernel_name((64, 64, 8), 5, 4), 'simt_sgemm_64x64_8x5_splitk4')

    def test_source_table_matches_the_registry(self):
        self.assertEqual(source_table(), CG.KERNEL_TABLE)


class StrictFp32SourceTest(unittest.TestCase):
    def test_source_is_simt_fp32_only(self):
        text = CUTLASS_SOURCE.read_text()
        code = code_lines(text)
        for token in FORBIDDEN_TOKENS:
            with self.subTest(token=token):
                self.assertNotIn(token, code)
        for token in ('cutlass::arch::OpClassSimt', 'cutlass::arch::OpMultiplyAdd', 'cutlass::gemm::GemmShape<1, 1, 1>',
                      'LinearCombination<float, 1, float, float>', 'cutlass::arch::Sm80',
                      'cutlass::gemm::device::Gemm<'):
            with self.subTest(token=token):
                self.assertIn(token, code)
        # The SimtGemm alias takes float for A, B, C and the accumulator.
        alias = code_lines(text[text.index('using SimtGemm'):text.index('// Everything one GEMM call needs')])
        self.assertEqual(alias.count('float'), 4)
        self.assertEqual(code.count('static_assert('), 6)

    def test_build_flags(self):
        CG.check_build_flags(CG.CXX_FLAGS)
        CG.check_build_flags(CG.CUDA_FLAGS)
        self.assertIn('-O3', CG.CUDA_FLAGS)
        self.assertIn('-arch=sm_89', CG.CUDA_FLAGS)
        for flags in (CG.CXX_FLAGS, CG.CUDA_FLAGS):
            for flag in flags:
                self.assertNotIn('fast', flag)
                self.assertNotIn('ftz', flag)
                self.assertNotIn('prec', flag)
        for flag in ('--use_fast_math', '-use_fast_math', '-ftz=true', '-prec-div=false', '-prec-sqrt=false',
                     '-ffast-math', '-Ofast'):
            with self.subTest(flag=flag):
                with self.assertRaises(ValueError):
                    CG.check_build_flags([flag])


# --------------------------------------------------------------------------------------------------
# Loader
# --------------------------------------------------------------------------------------------------

def make_headers(root):
    """A fake CUTLASS include tree under `root` (only the header the loader checks)."""
    header = Path(root) / CG.CHECK_HEADER
    header.parent.mkdir(parents=True)
    header.write_text('// fake\n')
    return str(root)


def fake_cutlass_extension(table=None, operator_class='OpClassSimt', gelu_table=None, gelu_functor=None):
    """A fake built extension; T10: with the GELU kernels of gelu_table (default GELU_KERNEL_TABLE) and gelu_functor
    (default the erf GELU functor's name)."""
    if table is None:
        table = CG.KERNEL_TABLE
    if gelu_table is None:
        gelu_table = CG.GELU_KERNEL_TABLE
    if gelu_functor is None:
        gelu_functor = CG.GELU_FUNCTOR
    rows = []
    for index, (tile, warp, stages, split_k) in enumerate(table):
        rows.append(dict(index=index, tile=list(tile), warp=list(warp), stages=stages, split_k=split_k))
    gelu_rows = []
    for index, (tile, warp, stages) in enumerate(gelu_table):
        gelu_rows.append(dict(index=index, tile=list(tile), warp=list(warp), stages=stages, split_k=1))
    return types.SimpleNamespace(operator_class=operator_class, math_operator='OpMultiplyAdd', element='float32',
                                 cutlass_version='3.5.1', candidates=lambda: rows, set_workspace=mock.Mock(),
                                 gelu_functor=gelu_functor, gelu_candidates=lambda: gelu_rows)


class LoaderTest(unittest.TestCase):
    def setUp(self):
        CG.reset_for_tests()
        self.addCleanup(CG.reset_for_tests)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(CG.CUTLASS_HOME_ENV, None)
        # No real CUTLASS of this machine: the known homes and the pip package point at nothing, and a (fake) build
        # never creates a directory outside the test's temporary one.
        for patch in (mock.patch.object(CG, 'KNOWN_CUTLASS_HOMES', (str(self.directory / 'none'),)),
                      mock.patch.object(CG, 'pip_cutlass_include', return_value=None),
                      mock.patch.object(CG, 'build_directory', return_value=str(self.directory / 'build'))):
            patch.start()
            self.addCleanup(patch.stop)

    @contextlib.contextmanager
    def fake_cuda(self, capability=(8, 9)):
        patches = [mock.patch.object(torch.cuda, 'is_available', return_value=True),
                   mock.patch.object(torch.cuda, 'get_device_capability', return_value=capability),
                   mock.patch.object(CG.PP, 'prepare_build_environment')]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            yield

    def test_find_cutlass_include(self):
        self.assertIsNone(CG.find_cutlass_include())
        home = self.directory / 'home'
        make_headers(home / 'include')
        os.environ[CG.CUTLASS_HOME_ENV] = str(home)
        self.assertEqual(CG.find_cutlass_include(), str(home / 'include'))
        # CUTLASS_HOME may name the include directory itself.
        os.environ[CG.CUTLASS_HOME_ENV] = str(home / 'include')
        self.assertEqual(CG.find_cutlass_include(), str(home / 'include'))
        del os.environ[CG.CUTLASS_HOME_ENV]
        known = self.directory / 'known'
        make_headers(known / 'include')
        with mock.patch.object(CG, 'KNOWN_CUTLASS_HOMES', (str(known),)):
            self.assertEqual(CG.find_cutlass_include(), str(known / 'include'))

    def test_pip_cutlass_include(self):
        spec = types.SimpleNamespace(submodule_search_locations=['/site/cutlass_library'])
        with mock.patch.object(CG.importlib.util, 'find_spec', return_value=spec):
            self.assertEqual(REAL_PIP_CUTLASS_INCLUDE(), os.path.join('/site/cutlass_library', 'source', 'include'))
        with mock.patch.object(CG.importlib.util, 'find_spec', return_value=None):
            self.assertIsNone(REAL_PIP_CUTLASS_INCLUDE())

    def test_without_cuda(self):
        with (mock.patch.object(torch.cuda, 'is_available', return_value=False),
              mock.patch('torch.utils.cpp_extension.load') as build,
              contextlib.redirect_stdout(io.StringIO()) as printed):
            self.assertFalse(CG.available())
            self.assertEqual(CG.cutlass_candidates(), [])
            with self.assertRaises(CG.CutlassUnavailable):
                CG.load_extension()
        build.assert_not_called()
        self.assertEqual(CG.unavailable_reason(), 'CUTLASS candidates need CUDA')
        self.assertIn('WARNING: CUTLASS candidates unavailable', printed.getvalue())
        self.assertFalse(CG.is_loaded())
        self.assertIsNone(CG.cutlass_version())

    def test_old_gpu(self):
        with self.fake_cuda((7, 5)), mock.patch('torch.utils.cpp_extension.load') as build:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(CG.available())
        build.assert_not_called()
        self.assertIn('compute capability >= 8.0', CG.unavailable_reason())

    def test_missing_headers(self):
        with self.fake_cuda(), mock.patch('torch.utils.cpp_extension.load') as build:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(CG.available())
                self.assertFalse(CG.available())  # remembered, not retried
                self.assertEqual(CG.cutlass_candidates(), [])
        build.assert_not_called()
        self.assertIn('CUTLASS headers not found', CG.unavailable_reason())
        self.assertIn('get_cutlass.sh', CG.unavailable_reason())

    def test_failed_build_is_not_retried(self):
        home = self.directory / 'cutlass'
        make_headers(home / 'include')
        os.environ[CG.CUTLASS_HOME_ENV] = str(home)
        with (self.fake_cuda(),
              mock.patch('torch.utils.cpp_extension.load', side_effect=RuntimeError('nvcc error\nmore')) as build,
              contextlib.redirect_stdout(io.StringIO())):
            self.assertFalse(CG.available())
            self.assertFalse(CG.available())
            with self.assertRaises(CG.CutlassUnavailable):
                CG.load_extension()
        self.assertEqual(build.call_count, 1)
        self.assertEqual(CG.unavailable_reason(), 'the CUTLASS extension did not build: nvcc error')

    def test_build_arguments_and_success(self):
        home = self.directory / 'cutlass'
        make_headers(home / 'include')
        os.environ[CG.CUTLASS_HOME_ENV] = str(home)
        extension = fake_cutlass_extension()
        with (self.fake_cuda(), mock.patch('torch.utils.cpp_extension.load', return_value=extension) as build,
              contextlib.redirect_stdout(io.StringIO())):
            self.assertTrue(CG.available())
            self.assertIs(CG.load_extension(), extension)
            rows = CG.cutlass_candidates()
        self.assertEqual(build.call_count, 1)
        kwargs = build.call_args.kwargs
        self.assertEqual(kwargs['name'], CG.EXTENSION_NAME)
        self.assertEqual(kwargs['sources'], [CG.SOURCE])
        self.assertEqual(kwargs['extra_include_paths'], [str(home / 'include')])
        self.assertEqual(kwargs['extra_cuda_cflags'], list(CG.CUDA_FLAGS))
        self.assertEqual(kwargs['build_directory'], str(self.directory / 'build'))
        self.assertIn(os.path.join('.cache', 'lewm_cutlass_simt'), REAL_BUILD_DIRECTORY())
        self.assertTrue(CG.is_loaded())
        self.assertIsNone(CG.unavailable_reason())
        self.assertEqual(len(rows), len(CG.KERNEL_TABLE))
        for row, expected in zip(rows, CG.registry()):
            self.assertEqual(row['cutlass_version'], '3.5.1')
            del row['cutlass_version']
            self.assertEqual(row, expected)

    def test_wrong_extension_is_unavailable(self):
        home = self.directory / 'cutlass'
        make_headers(home / 'include')
        os.environ[CG.CUTLASS_HOME_ENV] = str(home)
        cases = [fake_cutlass_extension(table=CG.KERNEL_TABLE[:-1]),
                 fake_cutlass_extension(operator_class='OpClassTensorOp')]
        for extension in cases:
            CG.reset_for_tests()
            with (self.fake_cuda(), mock.patch('torch.utils.cpp_extension.load', return_value=extension),
                  contextlib.redirect_stdout(io.StringIO())):
                self.assertFalse(CG.available())
            self.assertIsNotNone(CG.unavailable_reason())

    def test_cutlass_linear_needs_cuda(self):
        with self.assertRaisesRegex(RuntimeError, 'runs on CUDA only'):
            CG.cutlass_linear(torch.zeros(2, 3), torch.zeros(4, 3), None, 0)

    def test_fake_shape(self):
        x = torch.empty(5, 3, device='meta')
        w = torch.empty(4, 3, device='meta')
        out = torch.ops.lewm.cutlass_linear(x, w, None, 0)
        self.assertEqual(tuple(out.shape), (5, 4))
        self.assertEqual(out.device.type, 'meta')

    def test_row_strided_ok(self):
        base = torch.zeros(6, 3, 10)
        self.assertTrue(CG.row_strided_ok(base[:, -1, :]))          # row stride 30 >= 10, no alignment needed
        self.assertTrue(CG.row_strided_ok(torch.zeros(4, 11)[:, :7]))  # row stride 11
        self.assertFalse(CG.row_strided_ok(torch.zeros(10, 6).t()))
        self.assertFalse(CG.row_strided_ok(torch.zeros(4, 7, dtype=torch.float64)))
        self.assertTrue(CG.row_strided_ok(torch.zeros(1, 5)))

    def test_lt_gemm_needs_an_available_cutlass(self):
        with (mock.patch.object(CG, 'available', return_value=False),
              mock.patch.object(CG, 'unavailable_reason', return_value='no headers')):
            with self.assertRaisesRegex(RuntimeError, 'CUTLASS is unavailable'):
                LT.cutlass_descriptions('cuda:0')

    def test_private_workspace(self):
        extension = fake_cutlass_extension()
        default = object()
        with (mock.patch.object(CG, 'load_extension', return_value=extension),
              mock.patch.object(CG, 'ensure_workspace', return_value=default),
              mock.patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False)):
            with CG.private_workspace('cuda:0', 'mine') as buffer:
                self.assertEqual(buffer, 'mine')
                extension.set_workspace.assert_called_with(0, 'mine')
            extension.set_workspace.assert_called_with(0, default)
            with self.assertRaisesRegex(RuntimeError, 'boom'):
                with CG.private_workspace('cuda:0', 'mine'):
                    raise RuntimeError('boom')
            extension.set_workspace.assert_called_with(0, default)

    def test_lt_private_workspace_swaps_both(self):
        lt_extension = types.SimpleNamespace(set_workspace=mock.Mock())
        calls = []

        @contextlib.contextmanager
        def fake_cutlass_private(device, workspace):
            calls.append(('enter', device, workspace))
            yield workspace
            calls.append(('exit', device, workspace))

        with (mock.patch.object(LT, 'load_extension', return_value=lt_extension),
              mock.patch.object(LT, 'ensure_workspace', return_value='lt_default'),
              mock.patch.object(CG, 'private_workspace', side_effect=fake_cutlass_private),
              mock.patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False)):
            with LT.private_workspace('cuda:0', 'lt_mine') as buffer:
                self.assertEqual(buffer, 'lt_mine')
            self.assertEqual(calls, [])  # no CUTLASS workspace given: not swapped
            with LT.private_workspace('cuda:0', 'lt_mine', cutlass_workspace='cut_mine'):
                self.assertEqual(calls, [('enter', 0, 'cut_mine')])
        self.assertEqual(calls, [('enter', 0, 'cut_mine'), ('exit', 0, 'cut_mine')])
        lt_extension.set_workspace.assert_called_with(0, 'lt_default')


# --------------------------------------------------------------------------------------------------
# Tuning with fake GPU primitives and fake CUTLASS kernels
# --------------------------------------------------------------------------------------------------

class CutlassTuningTest(unittest.TestCase):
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

    def tune(self, shapes, backends=CUT, mode='burst', gpu=None, cutlass=None, gelu_gate=None):
        """tune_shapes in the fake process with FakeGpu + FakeCutlass; returns (report, gpu, cutlass, printed)."""
        if gpu is None:
            gpu = fake_gpu()
        if cutlass is None:
            cutlass = FakeCutlass(gpu)
        printed = io.StringIO()
        gate_patch = contextlib.nullcontext()
        if gelu_gate is not None:
            gate_patch = mock.patch.object(LT, 'gelu_gate', return_value=gelu_gate)
        with (fake_process(), gpu.active(), cutlass.active(), gate_patch, contextlib.redirect_stdout(printed)):
            report = LT.tune_shapes(shapes, device='cuda:0', tune_mode=mode, report_path=self.report_path(),
                                    gemm_backends=backends)
        return report, gpu, cutlass, printed.getvalue()

    def new_process(self):
        LT.clear_choices()
        LT.reset_choice_table()

    def test_burst_tuning_times_and_chooses_cutlass(self):
        report, gpu, cutlass, _ = self.tune([SHAPE, SHAPE])
        # Every cuBLASLt candidate that passed, then every CUTLASS candidate that passed (kernel 2 is wrong).
        self.assertEqual(gpu.timed, [LT.TORCH_DEFAULT, 0, 1, 2, OFFSET, OFFSET + 1])
        row = report['shapes'][0]
        self.assertEqual(row['calls'], 2)
        self.assertEqual((row['chosen_index'], row['chosen_us'], row['backend']), (OFFSET + 1, 7.0, 'cutlass'))
        self.assertEqual(row['candidate_count'], 4 + 3)
        cutlass_rows = [item for item in row['candidates'] if item.get('backend') == 'cutlass']
        self.assertEqual([item['index'] for item in cutlass_rows], [OFFSET, OFFSET + 1, OFFSET + 2])
        self.assertEqual([item['kernel_index'] for item in cutlass_rows], [0, 1, 2])
        self.assertEqual([item['ok'] for item in cutlass_rows], [True, True, False])
        self.assertNotIn('median_us', cutlass_rows[2])
        for item in row['candidates']:
            if item['index'] < OFFSET:
                self.assertNotIn('backend', item)  # cuBLASLt rows are unchanged
        self.assertEqual(report['gemm_backends'], ['cublaslt', 'cutlass'])
        self.assertEqual(report['backend_counts'], dict(torch=0, cublaslt=0, cutlass=1))
        # The choice lives under the CUTLASS backend set only.
        with LT.using_gemm_backends(CUT):
            self.assertEqual(LT.choice_for('cuda:0', SHAPE), OFFSET + 1)
        self.assertIsNone(LT.choice_for('cuda:0', SHAPE))
        summary = LT.summarize_report(report)
        name = LT.shape_name(SHAPE._asdict())
        self.assertEqual(summary['chosen'][name]['backend'], 'cutlass')
        self.assertEqual(summary['chosen'][name]['index'], OFFSET + 1)
        self.assertEqual(summary['gemm_backends'], ['cublaslt', 'cutlass'])
        self.assertEqual(summary['backend_counts']['cutlass'], 1)

    def test_default_set_never_touches_cutlass(self):
        report, gpu, cutlass, _ = self.tune([SHAPE], backends=('cublaslt',))
        self.assertEqual(gpu.timed, [LT.TORCH_DEFAULT, 0, 1, 2])
        self.assertEqual(cutlass.calls, [])
        self.assertEqual(cutlass.description_calls, 0)
        self.assertEqual(report['shapes'][0]['chosen_index'], 0)
        self.assertEqual(report['gemm_backends'], ['cublaslt'])
        self.assertNotIn('cutlass_version', report)
        self.assertEqual(LT.summarize_report(report)['chosen'][LT.shape_name(SHAPE._asdict())]['backend'], 'cublaslt')
        # Old reports (before T09) summarize with the default set.
        old = dict(shapes=[], weighted=dict(default_us=1.0, chosen_us=1.0, speedup=1.0))
        self.assertEqual(LT.summarize_report(old)['gemm_backends'], ['cublaslt'])

    def test_sustained_mode_retimes_cutlass(self):
        report, gpu, _, _ = self.tune([SHAPE], mode='sustained')
        captured = []
        for event in gpu.events('capture'):
            captured.append(event[1])
        self.assertEqual(captured, [LT.TORCH_DEFAULT, 0, 1, 2, OFFSET, OFFSET + 1])
        row = report['shapes'][0]
        self.assertEqual(row['burst_chosen_index'], OFFSET + 1)  # the burst pass chose CUTLASS kernel 1
        self.assertEqual(row['chosen_index'], 1)                 # the sustained medians choose cuBLASLt 1
        self.assertEqual(row['backend'], 'cublaslt')
        self.assertAlmostEqual(row['chosen_us'], 8.0 * median_factor())
        cutlass_row = row['candidates'][5]
        self.assertEqual(cutlass_row['index'], OFFSET + 1)
        self.assertEqual(cutlass_row['burst_us'], 7.0)
        self.assertAlmostEqual(cutlass_row['median_us'], 8.5 * median_factor())

    def test_gelu_shape_twin_sees_cutlass(self):
        name = LT.shape_name(GELU_SHAPE._asdict())
        gate = dict(exact=True, reason=None, exact_candidates={name: [0, 1, 2]}, probe_max_abs=1e-7, max_abs=1e-7,
                    max_rel=1e-6)
        report, gpu, cutlass, _ = self.tune([GELU_SHAPE], gelu_gate=gate)
        row = report['shapes'][0]
        self.assertTrue(row['gelu'])
        for item in row['candidates']:
            # The gate has no CUTLASS verdict (T10), so no CUTLASS GELU kernel is a fused candidate here.
            self.assertLess(item['index'], OFFSET)
        self.assertTrue(row['cutlass_refused'])
        with LT.using_gemm_backends(CUT):
            twin = LT._ENTRIES[LT.shape_key('cuda:0', LT.bias_twin(GELU_SHAPE), 'burst')]
        self.assertEqual(twin['chosen_index'], OFFSET + 1)
        self.assertEqual(row['bias_choice'], OFFSET + 1)
        self.assertIn(OFFSET + 1, cutlass.calls)

    def test_table_entries_with_a_backend_set(self):
        out_path = self.directory / 'out.json'
        LT.use_choice_table(out_path)  # a missing file: the table starts empty
        report, _, _, _ = self.tune([SHAPE, SHAPE2])
        self.assertEqual(report['choice_table']['tuned'], 2)
        table = LT.active_choice_table()
        cut_key = LT.choice_key(SHAPE, 'burst', CUT)
        self.assertEqual(sorted(table['choices']), sorted([cut_key, LT.choice_key(SHAPE2, 'burst', CUT)]))
        entry = table['choices'][cut_key]
        self.assertEqual(entry['index'], OFFSET + 1)
        self.assertEqual(entry['backend'], 'cutlass')
        self.assertEqual(entry['candidate']['name'], 'simt_fake_1')
        self.assertEqual(entry['candidate']['cutlass_version'], '3.5.1')
        other = table['choices'][LT.choice_key(SHAPE2, 'burst', CUT)]
        self.assertIn(other['backend'], ('torch', 'cublaslt', 'cutlass'))
        # The default set's keys are untouched.
        self.assertNotIn(LT.choice_key(SHAPE, 'burst'), table['choices'])
        LT.check_choice_table(table, 'test')

    def test_table_hit_needs_no_timing(self):
        path = self.directory / 'committed.json'
        LT.save_choice_table(table_of({LT.choice_key(SHAPE, 'burst', CUT): cutlass_stored(1)}), path)
        LT.use_choice_table(path)
        report, gpu, cutlass, _ = self.tune([SHAPE])
        self.assertEqual(gpu.timed, [])
        self.assertEqual(cutlass.calls, [OFFSET + 1])  # only the numerical check
        row = report['shapes'][0]
        self.assertEqual((row['choice_source'], row['chosen_index'], row['backend']), ('table', OFFSET + 1, 'cutlass'))
        with LT.using_gemm_backends(CUT):
            self.assertEqual(LT.choice_for('cuda:0', SHAPE), OFFSET + 1)

    def test_changed_cutlass_description_retunes(self):
        path = self.directory / 'committed.json'
        stale = cutlass_stored(1, version='3.4.0')
        LT.save_choice_table(table_of({LT.choice_key(SHAPE, 'burst', CUT): stale}), path)
        LT.use_choice_table(path)
        report, gpu, _, printed = self.tune([SHAPE])
        self.assertEqual(gpu.timed, [LT.TORCH_DEFAULT, 0, 1, 2, OFFSET, OFFSET + 1])
        row = report['shapes'][0]
        self.assertEqual(row['choice_source'], 'tuned')
        self.assertIn('CUTLASS kernel 1 changed', row['table_mismatch'])
        self.assertIn('is tuned again', printed)
        entry = LT.active_choice_table()['choices'][LT.choice_key(SHAPE, 'burst', CUT)]
        self.assertEqual(entry['candidate']['cutlass_version'], '3.5.1')  # replaced

    def test_failing_cutlass_choice_retunes(self):
        path = self.directory / 'committed.json'
        LT.save_choice_table(table_of({LT.choice_key(SHAPE, 'burst', CUT): cutlass_stored(2)}), path)
        LT.use_choice_table(path)
        report, _, _, _ = self.tune([SHAPE])
        self.assertIn('CUTLASS kernel 2 fails the check', report['shapes'][0]['table_mismatch'])
        LT.reset_choice_table()
        self.new_process()
        LT.save_choice_table(table_of({LT.choice_key(SHAPE, 'burst', CUT): cutlass_stored(7)}), path)
        LT.use_choice_table(path)
        report, _, _, _ = self.tune([SHAPE])
        self.assertIn('not among the 3 CUTLASS candidates', report['shapes'][0]['table_mismatch'])

    def test_cutlass_choice_under_a_default_key_is_refused(self):
        # A (hand-edited) CUTLASS choice under a key without the cutlass backend never runs.
        path = self.directory / 'committed.json'
        LT.save_choice_table(table_of({LT.choice_key(SHAPE, 'burst'): cutlass_stored(1)}), path)
        LT.use_choice_table(path)
        report, gpu, cutlass, _ = self.tune([SHAPE], backends=('cublaslt',))
        row = report['shapes'][0]
        self.assertEqual(row['choice_source'], 'tuned')
        self.assertIn('has no cutlass', row['table_mismatch'])
        self.assertEqual(row['chosen_index'], 0)
        self.assertEqual(cutlass.calls, [])
        entry = LT.active_choice_table()['choices'][LT.choice_key(SHAPE, 'burst')]
        self.assertNotIn('backend', entry)  # default-set entries keep the T08 format

    def test_check_choice_runs_the_cutlass_call(self):
        gpu = fake_gpu()
        cutlass = FakeCutlass(gpu)
        with gpu.active(), cutlass.active():
            ok, diff, tolerance, error = LT.check_choice(SHAPE, OFFSET + 1, 'cuda:0')
            bad = LT.check_choice(SHAPE, OFFSET + 2, 'cuda:0')
        self.assertEqual((ok, diff, error), (True, 0.0, None))
        self.assertFalse(bad[0])
        self.assertEqual(cutlass.calls, [OFFSET + 1, OFFSET + 2])


# --------------------------------------------------------------------------------------------------
# Planner, profile_request, benchmark registry
# --------------------------------------------------------------------------------------------------

class PlannerOptionTest(unittest.TestCase):
    def test_option_checks(self):
        plain = WholeSearchCUDAGraph(None, layout='late', **B.RUNNER_OPTIONS[BASE])
        self.assertEqual(plain.gemm_backends, ('cublaslt',))
        self.assertIsNone(plain.effective_gemm_backends)
        runner = WholeSearchCUDAGraph(None, layout='late', **B.RUNNER_OPTIONS[CUT_CONFIG])
        self.assertEqual(runner.gemm_backends, CUT)
        with self.assertRaisesRegex(ValueError, "needs gemm_impl='cublaslt'"):
            WholeSearchCUDAGraph(None, layout='late', gemm_backends=CUT)
        with self.assertRaisesRegex(ValueError, 'unknown backend'):
            WholeSearchCUDAGraph(None, layout='late', gemm_backends=('cublaslt', 'triton'), **B.RUNNER_OPTIONS[BASE])
        self.assertEqual(CP.check_gemm_backend_options(['cutlass', 'cublaslt'], 'cublaslt'), CUT)
        self.assertEqual(CP.check_gemm_backend_options(('cublaslt',), 'torch'), ('cublaslt',))

    def test_build_runs_inside_the_resolved_backend_set(self):
        seen = []

        def fake_build_runner(self, device):
            seen.append((self.gemm_backends, LT.active_gemm_backends(), LT.active_tune_mode()))

        with mock.patch.object(WholeSearchCUDAGraph, '_build_runner', fake_build_runner):
            for available in (True, False):
                runner = WholeSearchCUDAGraph(None, layout='late', **B.RUNNER_OPTIONS[CUT_CONFIG])
                with (mock.patch.object(CG, 'available', return_value=available),
                      contextlib.redirect_stdout(io.StringIO())):
                    runner._build('cuda:0')
                self.assertEqual(LT.active_gemm_backends(), ('cublaslt',))
            plain = WholeSearchCUDAGraph(None, layout='late', **B.RUNNER_OPTIONS[BASE])
            with LT.using_gemm_backends(CUT):
                plain._build('cuda:0')  # a default runner built while another set is active still uses its own
        self.assertEqual(seen, [(CUT, CUT, 'burst'), (CUT, ('cublaslt',), 'burst'),
                                (('cublaslt',), ('cublaslt',), 'burst')])

    def test_build_restores_the_set_after_an_error(self):
        runner = WholeSearchCUDAGraph(None, layout='late', **B.RUNNER_OPTIONS[CUT_CONFIG])
        with (mock.patch.object(CG, 'available', return_value=True),
              mock.patch.object(WholeSearchCUDAGraph, '_build_runner', side_effect=RuntimeError('boom'))):
            with self.assertRaisesRegex(RuntimeError, 'boom'):
                runner._build('cuda:0')
        self.assertEqual(LT.active_gemm_backends(), ('cublaslt',))

    def test_private_cutlass_workspace(self):
        options = dict(B.RUNNER_OPTIONS[CUT_CONFIG])
        runner = WholeSearchCUDAGraph(None, layout='late', private_streams=True, **options)
        runner.effective_gemm_backends = CUT
        fake_context = contextlib.nullcontext('ctx')
        with (mock.patch.object(LT, 'new_workspace', return_value='lt_buffer'),
              mock.patch.object(CG, 'new_workspace', return_value='cut_buffer') as cut_new,
              mock.patch.object(LT, 'private_workspace', return_value=fake_context) as private_workspace):
            with runner._gemm_workspace('cuda:0') as value:
                self.assertEqual(value, 'ctx')
            runner._gemm_workspace('cuda:0')
        cut_new.assert_called_once_with('cuda:0')
        self.assertEqual(runner.cutlass_workspace, 'cut_buffer')
        expected = mock.call('cuda:0', 'lt_buffer', cutlass_workspace='cut_buffer')
        self.assertEqual(private_workspace.call_args_list, [expected, expected])
        # Without CUTLASS (unavailable) the call is the T06 one.
        fallback = WholeSearchCUDAGraph(None, layout='late', private_streams=True, **options)
        fallback.effective_gemm_backends = ('cublaslt',)
        with (mock.patch.object(LT, 'new_workspace', return_value='lt_buffer'),
              mock.patch.object(CG, 'new_workspace') as cut_new,
              mock.patch.object(LT, 'private_workspace', return_value=fake_context) as private_workspace):
            fallback._gemm_workspace('cuda:0')
        cut_new.assert_not_called()
        self.assertEqual(private_workspace.call_args_list, [mock.call('cuda:0', 'lt_buffer')])

    def test_concurrent_runner_passes_the_backends(self):
        options = dict(B.RUNNER_OPTIONS[CUT_CONFIG])
        runner = ConcurrentRunner(None, parts=2, batch_size=8, layout='late', **options)
        for part in runner.runners:
            self.assertEqual(part.gemm_backends, CUT)
            self.assertTrue(part.private_streams)

    def test_profile_request_uses_the_config_backends(self):
        seen = []

        def fake_in_mode(args, model, name):
            seen.append((name, LT.active_gemm_backends()))
            return {'name': name}

        with (mock.patch.object(P, 'profile_round_stages_in_mode', side_effect=fake_in_mode),
              mock.patch.object(CG, 'available', return_value=True)):
            P.profile_round_stages(None, None, CUT_CONFIG)
            P.profile_round_stages(None, None, BASE)
        self.assertEqual(seen, [(CUT_CONFIG, CUT), (BASE, ('cublaslt',))])
        self.assertEqual(LT.active_gemm_backends(), ('cublaslt',))


class TuneGemmsBackendTest(unittest.TestCase):
    """_tune_gemms (tune_shapes mocked) passes the runner's resolved backend set and reports it."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def test_tune_gemms_passes_the_backends(self):
        plan = O.tree_plan('late', 'cpu', batch_size=1)
        tables = FR.get_conditioning_tables(self.model, plan)
        cases = ((BASE, True, ('cublaslt',), None), (CUT_CONFIG, True, CUT, None),
                 (CUT_CONFIG, False, ('cublaslt',), 'no headers'))
        for name, available, expected, reason in cases:
            report = dict(shapes=[], weighted=dict(default_us=1.0, chosen_us=1.0, speedup=1.0),
                          path='/tmp/fake.json', tune_seconds=0.0, compute_type='CUBLAS_COMPUTE_32F',
                          tune_mode='burst', gemm_backends=list(expected))
            runner = WholeSearchCUDAGraph(self.model, layout='late', **B.RUNNER_OPTIONS[name])
            with self.subTest(name=name, available=available):
                with (mock.patch.object(LT, 'check_strict_fp32'),
                      mock.patch.object(CG, 'available', return_value=available),
                      mock.patch.object(CG, 'unavailable_reason', return_value=reason),
                      mock.patch.object(LT, 'tune_shapes', return_value=report) as tune,
                      contextlib.redirect_stdout(io.StringIO())):
                    summary = runner._tune_gemms(torch.device('cpu'), plan, tables)
                self.assertEqual(tune.call_args.kwargs['gemm_backends'], expected)
                self.assertEqual(LT.count_shapes(tune.call_args.args[0]), LT.ROUND_SHAPES)
                self.assertEqual(summary['gemm_backends'], list(expected))
                self.assertEqual(summary['requested_gemm_backends'], list(runner.gemm_backends))
                self.assertEqual(summary['cutlass_unavailable'], reason)


class RegistryConfigTest(unittest.TestCase):
    def test_t09_table_and_options(self):
        self.assertEqual(B.T09_CONFIGS, EXPECTED_T09)
        self.assertEqual(B.CUTLASS_BACKENDS, CUT)
        for name, base in EXPECTED_T09.items():
            with self.subTest(name=name):
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name][0], 'cuda_whole_graph')
                expected = dict(B.RUNNER_OPTIONS[base])
                expected['gemm_backends'] = CUT
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)
                self.assertNotIn('gemm_backends', B.RUNNER_OPTIONS[base])  # the base config is unchanged
                self.assertEqual(B.RUNNER_OPTIONS[name]['gemm_impl'], 'cublaslt')
                self.assertNotIn('lt_tune_mode', B.RUNNER_OPTIONS[name])
                self.assertNotIn(name, B.DEFAULT_CUDA_CONFIGS)
                self.assertEqual(B.concurrent_parts(name), 0)
                self.assertEqual(B.config_layout(name), 'late')
                self.assertEqual(B.single_request_twin(name), name)
                self.assertEqual(T.check_layout(name), 'late')
                self.assertIn(name, T.sweep_choices())
                self.assertEqual(P.config_kind(name), 'cuda_whole_graph')
        self.assertTrue(B.uses_graph_encoder('optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_cut'))
        self.assertFalse(B.uses_graph_encoder('optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cut'))
        self.assertEqual(B.RUNNER_OPTIONS['optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cut']['wide_chunk_roots'],
                         4)
        self.assertEqual(B.RUNNER_OPTIONS['optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_cut']['attn_impl'],
                         'triton_split')
        self.assertTrue(B.RUNNER_OPTIONS['optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_cut']['lt_nocopy'])
        # No other config sets a backend set (except the T10 CUTLASS exact-GELU configs, test_t10_cutgelu.py, the
        # T13 stacks, the T14 config and the T15 chunk-size variants built on one, test_t13_stack.py, the T16
        # configs built on T14, test_t16_merge.py, the T17 configs built on T16, test_t17_merge.py, the T19
        # configs built on T16 / T17, test_t19_merge.py, the T20 / T21 configs built on T19, test_t20_t21.py, and
        # the T23 configs built on T19, test_t23_merge.py).
        for name, options in B.RUNNER_OPTIONS.items():
            if name in EXPECTED_T09 or name in B.T10_CONFIGS or name in B.T13_CONFIGS:
                continue
            if name in B.T14_CONFIGS or name in B.T15_CONFIGS or name in B.T16_CONFIGS:
                continue
            if name in B.T17_CONFIGS or name in B.T19_CONFIGS:
                continue
            if name in B.T20_CONFIGS or name in B.T21_CONFIGS:
                continue
            if name in B.T23_CONFIGS:   # T23: T19 + the I45 L2 budget (test_t23_merge.py)
                continue
            if name in B.T24_CONFIGS:   # T24: T19 + the I45 budget up to a batch size R (test_t24_rbudget.py)
                continue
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
            if name in B.L34_CONFIGS:   # I41: the latency best + CUTLASS candidates (test_lewm.py)
                continue
            self.assertNotIn('gemm_backends', options, name)


    def test_get_runner_builds_cutlass_runners(self):
        model = fake_cuda_model()
        for name, base in EXPECTED_T09.items():
            with self.subTest(name=name):
                with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
                    runner = B.get_batch_runner(model, name, 8)
                    base_runner = B.get_batch_runner(model, base, 8)
                    single = B.get_runner(model, name, 1)
                self.assertIsInstance(runner, WholeSearchCUDAGraph)
                self.assertEqual(runner.gemm_backends, CUT)
                self.assertEqual(single.gemm_backends, CUT)
                self.assertEqual(base_runner.gemm_backends, ('cublaslt',))
                self.assertEqual(runner.wide_chunk_roots, base_runner.wide_chunk_roots)
                self.assertEqual(runner.graph_encoder, base_runner.graph_encoder)
                self.assertEqual(runner.attn_impl, base_runner.attn_impl)
                self.assertEqual(runner.lt_nocopy, base_runner.lt_nocopy)


# --------------------------------------------------------------------------------------------------
# tools/aws/get_cutlass.sh
# --------------------------------------------------------------------------------------------------

def restricted_path(directory, tools):
    """A PATH directory with symlinks to only `tools` (so git and curl can be left out)."""
    bin_dir = Path(directory) / 'bin'
    bin_dir.mkdir()
    for tool in tools:
        found = shutil.which(tool)
        if found is not None:
            os.symlink(found, bin_dir / tool)
    return str(bin_dir)


class GetCutlassScriptTest(unittest.TestCase):
    BASIC_TOOLS = ('bash', 'mktemp', 'dirname', 'ls', 'cat', 'rm', 'mkdir', 'mv')

    def run_script(self, destination, path=None):
        environment = dict(os.environ)
        environment.pop('CUTLASS_HOME', None)
        environment.pop('LEWM_CUTLASS_TAG', None)
        if path is not None:
            environment['PATH'] = path
        return subprocess.run(['bash', str(GET_CUTLASS), str(destination)], capture_output=True, text=True,
                              env=environment, timeout=60)

    def test_bash_syntax_and_pin(self):
        subprocess.run(['bash', '-n', str(GET_CUTLASS)], check=True)
        text = GET_CUTLASS.read_text()
        self.assertIn('CUTLASS_TAG="${LEWM_CUTLASS_TAG:-v3.5.1}"', text)
        self.assertIn('git clone --quiet --depth 1 --branch "$CUTLASS_TAG"', text)
        self.assertIn(CG.CHECK_HEADER, text)

    def test_remote_setup_calls_it_without_failing(self):
        subprocess.run(['bash', '-n', str(REMOTE_SETUP)], check=True)
        text = REMOTE_SETUP.read_text()
        line = 'bash "$REPO_ROOT/tools/aws/get_cutlass.sh" || echo'
        self.assertIn(line, text)
        # It runs after the requirements and before the CUDA check.
        self.assertLess(text.index('pip install -r requirements.txt'), text.index(line))
        self.assertLess(text.index(line), text.index('echo "[setup] Checking CUDA"'))
        # The loader's default location is the script's default destination.
        self.assertIn('~/cutlass', CG.KNOWN_CUTLASS_HOMES)
        self.assertIn('${CUTLASS_HOME:-$HOME/cutlass}', GET_CUTLASS.read_text())

    def test_no_download_tools_only_warns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = restricted_path(directory, self.BASIC_TOOLS)
            destination = Path(directory) / 'cutlass'
            result = self.run_script(destination, path)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('WARNING', result.stderr)
            self.assertIn('candidates will be unavailable', result.stderr)
            self.assertFalse(destination.exists())
            leftovers = [name for name in os.listdir(directory) if name.startswith('.cutlass_fetch')]
            self.assertEqual(leftovers, [])

    def test_existing_checkouts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = restricted_path(directory, self.BASIC_TOOLS)
            # A CUTLASS checkout not made by the script is used as it is.
            foreign = Path(directory) / 'foreign'
            make_headers(foreign / 'include')
            result = self.run_script(foreign, path)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('using the existing CUTLASS headers', result.stdout)
            # The script's own checkout of the pinned tag is kept.
            mine = Path(directory) / 'mine'
            make_headers(mine / 'include')
            (mine / '.lewm_cutlass_tag').write_text('v3.5.1\n')
            result = self.run_script(mine, path)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('already at', result.stdout)
            # A non-empty directory without the headers is left alone.
            other = Path(directory) / 'other'
            other.mkdir()
            (other / 'keep.txt').write_text('x')
            result = self.run_script(other, path)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('left alone', result.stderr)
            self.assertEqual(os.listdir(other), ['keep.txt'])


# --------------------------------------------------------------------------------------------------
# GPU (CUDA and LEWM_CANDIDATE_TESTS=1)
# --------------------------------------------------------------------------------------------------

# The big predictor GEMMs of the batched planner: (N, K, has_bias) as the model runs them (to_qkv has no bias).
GPU_NK = ((3072, 192, False), (2048, 192, True), (192, 2048, True), (192, 1024, True), (6912, 192, True))
GPU_ROWS = (30, 420, 1680, 3360)


def row_strided_views(x):
    """Two row-strided copies of x [M, K]: a slice [:, -1, :] of [M, 3, K] (row stride 3K, 16-byte aligned) and the
    first K columns of [M, K + 1] (row stride K + 1, not aligned)."""
    rows, width = x.shape
    wide = torch.zeros(rows, 3, width, device=x.device)
    wide[:, -1, :] = x
    odd = torch.zeros(rows, width + 1, device=x.device)
    odd[:, :width] = x
    return wide[:, -1, :], odd[:, :width]


@unittest.skipUnless(GPU_TESTS, 'needs CUDA and LEWM_CANDIDATE_TESTS=1')
class CutlassCudaTest(unittest.TestCase):
    """T09 on CUDA: build, exactness of every candidate, compile + graph capture, timings, the _cut runner at R = 8."""

    @classmethod
    def setUpClass(cls):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cls.device = torch.device('cuda', torch.cuda.current_device())
        cls.available = CG.available()
        if cls.available:
            CG.ensure_workspace(cls.device)
        LT.ensure_workspace(cls.device)
        LT.clear_choices()

    @classmethod
    def tearDownClass(cls):
        LT.clear_choices()

    def setUp(self):
        if not self.available:
            self.fail(f'the CUTLASS extension is unavailable: {CG.unavailable_reason()}')

    def test_extension(self):
        extension = CG.load_extension()
        self.assertEqual(extension.operator_class, 'OpClassSimt')
        self.assertEqual(extension.candidate_count(), len(CG.KERNEL_TABLE))
        rows = CG.cutlass_candidates()
        print(f'\n[t09] CUTLASS {CG.cutlass_version()}: {len(rows)} candidates', flush=True)
        for row in extension.candidates():
            print(f"  {row['index']:2d} tile {row['tile']} warp {row['warp']} stages {row['stages']} split_k "
                  f"{row['split_k']} threads {row['threads']} smem {row['smem_bytes']} B", flush=True)
            self.assertLessEqual(row['smem_bytes'], 99 * 1024)
        # Split-K workspace of the biggest problem fits the registered buffer.
        for index, row in enumerate(CG.registry()):
            need = extension.workspace_bytes(6720, 6912, 192, index)
            if row['split_k'] == 1:
                self.assertEqual(need, 0)
            else:
                self.assertGreater(need, 0)
                self.assertLessEqual(need, CG.WORKSPACE_BYTES)

    @torch.inference_mode()
    def test_every_candidate_matches_linear(self):
        worst = 0.0
        checked = 0
        for rows in GPU_ROWS:
            for n, k, real_bias in GPU_NK:
                for has_bias in (True, False):
                    shape = LT.GemmShape(rows, n, k, has_bias)
                    x, w, bias = LT.random_problem(shape, self.device, seed=rows + n + k)
                    reference = F.linear(x, w, bias)
                    tolerance = LT.tolerance_of(reference)
                    inputs = (x,) + row_strided_views(x)
                    for kernel in range(len(CG.KERNEL_TABLE)):
                        for layout, x_in in enumerate(inputs):
                            out = CG.cutlass_linear(x_in, w, bias, kernel)
                            diff = float((out - reference).abs().max())
                            checked += 1
                            worst = max(worst, diff / tolerance)
                            self.assertLessEqual(diff, tolerance, f'{shape} kernel {kernel} layout {layout}')
        torch.cuda.synchronize()
        print(f'\n[t09] {checked} CUTLASS GEMMs match F.linear; worst diff / tolerance {worst:.3f}', flush=True)

    def test_compile_and_graph_capture(self):
        rows, n, k = 1680, 2048, 192
        gen = torch.Generator(device=self.device).manual_seed(5)
        w = torch.randn(n, k, device=self.device, generator=gen) * k ** -0.5
        bias = torch.randn(n, device=self.device, generator=gen)
        shape = LT.GemmShape(rows, n, k, True)
        split_kernel = len(CG.KERNEL_TABLE) - 1  # split-K 4: the memset node and the semaphores
        try:
            for kernel in (0, split_kernel):
                with self.subTest(kernel=kernel), torch.inference_mode():
                    torch._dynamo.reset()

                    def direct(x3):
                        return CG.cutlass_linear(x3[:, -1, :], w, bias, kernel) * 2.0

                    def through_linear(x3):
                        return LT.linear(x3[:, -1, :], w, bias, row_strided=True) * 2.0

                    with LT.using_gemm_backends(CUT):
                        LT.set_choice(self.device, shape, LT.cutlass_choice_index(kernel))
                        for fn in (direct, through_linear):
                            compiled = torch.compile(fn, dynamic=False)
                            static_x = torch.randn(rows, 3, k, device=self.device, generator=gen)
                            stream = torch.cuda.Stream()
                            stream.wait_stream(torch.cuda.current_stream())
                            with torch.cuda.stream(stream):
                                for _ in range(2):
                                    compiled(static_x)
                            torch.cuda.current_stream().wait_stream(stream)
                            torch.cuda.synchronize()
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                out = compiled(static_x)
                            for _ in range(2):
                                new_x = torch.randn(rows, 3, k, device=self.device, generator=gen)
                                static_x.copy_(new_x)
                                graph.replay()
                                torch.cuda.synchronize()
                                reference = F.linear(new_x[:, -1, :], w, bias) * 2.0
                                diff = float((out - reference).abs().max())
                                self.assertLessEqual(diff, 2.0 * LT.tolerance_of(reference / 2.0), fn.__name__)
                            del graph
        finally:
            torch._dynamo.reset()
            LT.clear_choices()

    @torch.inference_mode()
    def test_private_workspace(self):
        shape = LT.GemmShape(3360, 192, 2048, True)
        x, w, bias = LT.random_problem(shape, self.device, seed=3)
        kernel = len(CG.KERNEL_TABLE) - 1
        before = CG.cutlass_linear(x, w, bias, kernel)
        buffer = CG.new_workspace(self.device)
        with CG.private_workspace(self.device, buffer):
            inside = CG.cutlass_linear(x, w, bias, kernel)
        after = CG.cutlass_linear(x, w, bias, kernel)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(before, inside))
        self.assertTrue(torch.equal(before, after))

    @torch.inference_mode()
    def test_timings_best_cublaslt_vs_best_cutlass(self):
        """Informational: per shape, the best cuBLASLt and the best CUTLASS candidate (burst timing, from_table=False)."""
        print('\n[t09] shape: F.linear | best cuBLASLt | best CUTLASS (burst us per call)', flush=True)
        with LT.using_gemm_backends(CUT):
            for rows in (1680, 3360):
                for n, k, has_bias in GPU_NK:
                    shape = LT.GemmShape(rows, n, k, has_bias)
                    entry = LT.lt_autotune(shape, device=self.device, from_table=False)
                    best = {'cublaslt': None, 'cutlass': None}
                    for row in entry['candidates']:
                        if row.get('median_us') is None:
                            continue
                        backend = row.get('backend', 'cublaslt')
                        if best[backend] is None or row['median_us'] < best[backend]['median_us']:
                            best[backend] = row
                    texts = []
                    for backend in ('cublaslt', 'cutlass'):
                        row = best[backend]
                        if row is None:
                            texts.append('none')
                        elif backend == 'cutlass':
                            texts.append(f"{row['median_us']:.2f} ({row['name']})")
                        else:
                            texts.append(f"{row['median_us']:.2f} (algo {row['algo_id']} tile {row['tile']} "
                                         f"splitk {row['splitk']})")
                    print(f"  {LT.shape_name(shape._asdict())}: {entry['default_us']:.2f} | {texts[0]} | "
                          f"{texts[1]} -> chosen {entry['chosen_index']} ({entry['backend']})", flush=True)
                    self.assertIsNotNone(best['cutlass'], f'{shape}: no CUTLASS candidate passed the check')

    def test_cut_runner_at_r8(self):
        model = M.load_model('cuda')
        device = next(model.parameters()).device
        r = 8
        _, pixels, goals, seeds = B.batch_inputs(12, 47, r)
        with (torch._dynamo.config.patch(recompile_limit=B.BATCH_SWEEP_RECOMPILE_LIMIT),
              mock.patch.dict(B._RUNNER_CACHE, {})):
            base_runner = B.get_batch_runner(model, BASE, r)
            base_out = base_runner.request(pixels, goals, seeds)
            cut_runner = B.get_batch_runner(model, CUT_CONFIG, r)
            cut_out = cut_runner.request(pixels, goals, seeds)
            base_again = base_runner.request(pixels, goals, seeds)
        report = cut_runner.lt_report
        self.assertEqual(report['gemm_backends'], ['cublaslt', 'cutlass'])
        self.assertIsNone(report['cutlass_unavailable'])
        for name, item in report['chosen'].items():
            base_item = base_runner.lt_report['chosen'].get(name)
            base_index = None if base_item is None else base_item['index']
            print(f"[t09] {name}: base {base_index}, cut {item['index']} ({item['backend']}), "
                  f"{item['chosen_us']:.2f} us (F.linear {item['default_us']:.2f} us)", flush=True)
        print(f"[t09] backends: {report['backend_counts']}; per round: base "
              f"{base_runner.lt_report['weighted']['chosen_us']:.1f} us, cut {report['weighted']['chosen_us']:.1f} us",
              flush=True)
        for key in CP.OUTPUT_KEYS:
            self.assertTrue(torch.equal(base_out[key], base_again[key]), key)
        self.assertEqual(tuple(cut_out['actions'].shape), (r, M.HORIZON, M.ACTION_DIM))
        self.assertTrue(bool(torch.isfinite(cut_out['actions']).all()))
        flips = []
        for root in range(r):
            diff = float((cut_out['actions'][root] - base_out['actions'][root]).abs().max())
            cost_diff = float((cut_out['cost'][root] - base_out['cost'][root]).abs().max())
            print(f'[t09] R={r} root {root}: actions max abs diff {diff:.3e}, cost {cost_diff:.3e}', flush=True)
            if diff > 1e-5:
                flips.append(root)
        if flips:
            print(f'[t09] FLIPS: roots {flips} differ by more than 1e-5 ({CUT_CONFIG} vs {BASE}; FP32 summation '
                  f'order of the CUTLASS kernels)', flush=True)
        else:
            print(f'[t09] all {r} roots within 1e-5', flush=True)
        # A flip is reported, not failed; most roots flipping would mean a wrong GEMM, not a summation-order flip.
        self.assertLessEqual(len(flips), r // 2, f'flipped roots {flips}')


if __name__ == '__main__':
    unittest.main()
