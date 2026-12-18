"""T10 tests: CUTLASS FP32 GEMM with a fused bias + exact (erf) GELU epilogue.

CPU: the GELU kernel registry (6 T09 tiles, no split-K, equal to the .cu table); the source uses the erf GELU, never
the tanh form, and no fast-math flags; the gate (real gelu_gate code with fake kernels) refuses a tanh-GELU kernel
and accepts erf ones; tuning, choice table keys and report fields for GELU shapes; the T10 configs, the runner's
_tune_gemms and profile_request's stages.
GPU (CUDA and LEWM_CANDIDATE_TESTS=1): every CUTLASS GELU kernel vs F.gelu(F.linear) on the real shapes, the gate
on real model inputs, the GELU path inside torch.compile with CUDA graph replay, and the _wc4_cutgelu runner vs
_wc4 at R = 8 (all roots within 1e-5, or the flipped roots are reported).

Run: cd lewm && python -m unittest test_t10_cutgelu -v
GPU: cd lewm && LEWM_CANDIDATE_TESTS=1 python -m unittest test_t10_cutgelu.CutGeluCudaTest -v
"""
import contextlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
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
from cuda_planner import WholeSearchCUDAGraph
from test_t07_tune_mode import FakeCudaInput, FakeGpu, fake_cuda_model, isolate_choice_table, median_factor
from test_t08_choice_table import fake_process, table_of
from test_t09_cutlass import (CUTLASS_SM80_SIMT, FORBIDDEN_TOKENS, FakeCutlass, code_lines, fake_cutlass_extension,
                              fake_cutlass_linear, row_strided_views)

CUTLASS_SOURCE = Path(__file__).resolve().parent / 'csrc' / 'cutlass_simt.cu'
GPU_TESTS = torch.cuda.is_available() and os.environ.get('LEWM_CANDIDATE_TESTS') == '1'
REAL_CHECK_SHAPE_WITH = LT.check_shape_with

CUT = ('cublaslt', 'cutlass')
OFFSET = LT.CUTLASS_OFFSET
SQRT_HALF = math.sqrt(0.5)
SHAPE = LT.GemmShape(64, 32, 16, True)
GELU_SHAPE = LT.GemmShape(64, 32, 16, True, True)
GELU_NAME = LT.shape_name(GELU_SHAPE._asdict())
# Small GELU shapes for the CPU gate runs.
GATE_SHAPES = (LT.GemmShape(30, 64, 16, True, True), LT.GemmShape(60, 64, 16, True, True))

# Fake us per call (keys: TORCH_DEFAULT, cuBLASLt index, CUTLASS choice index; the bias twin's CUTLASS kernels and the
# GELU shape's CUTLASS GELU kernels share the keys). Burst: CUTLASS GELU kernel 1 (7.0 us) wins among the allowed,
# correct kernels 0 and 1. Sustained: kernel 0 wins.
BURST_US = {LT.TORCH_DEFAULT: 10.0, 0: 9.0, 1: 9.5, 2: 12.0, 3: 5.0, OFFSET: 8.5, OFFSET + 1: 7.0, OFFSET + 2: 3.0,
            OFFSET + 3: 2.0}
SUSTAINED_US = {LT.TORCH_DEFAULT: 10.0, 0: 9.8, 1: 8.0, 2: 11.0, 3: 4.0, OFFSET: 7.5, OFFSET + 1: 8.5,
                OFFSET + 2: 1.0, OFFSET + 3: 1.0}

EXPECTED_T10 = {
    'optimized_tree_cuda_cond_merge_lt_cutgelu': 'optimized_tree_cuda_cond_merge_lt',
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cutgelu': 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4',
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_cutgelu': 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy',
}
R8_BASE = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4'
R8_CANDIDATE = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cutgelu'


def cutlass_gelu_formula(pre):
    """CUTLASS 3.5.1's GELU<float>: 0.5 * x * (1 + erf(x * sqrt(1/2))), written with torch ops."""
    return 0.5 * pre * (1.0 + torch.erf(pre * SQRT_HALF))


class FakeCutlassGelu:
    """The CUTLASS GELU kernels on the CPU for lt_gemm's gate and tuning code: `count` fake kernels.

    kinds: {kernel: kind}. 'erf' (the default) computes CUTLASS's formula (cutlass_gelu_formula); 'tanh' the tanh
    approximation (like cuBLASLt's GELU epilogue); 'bad' adds 1 to the erf result (fails every check); 'model_error'
    adds 1e-3 * |x[:, 1]| (exact on the gate's probe, whose x is zero outside column 0, but not on real inputs).
    Calls set gpu.last to the choice index, so FakeGpu's timing knows which kernel a timing call runs.
    """

    def __init__(self, gpu=None, count=4, kinds=None, version='3.5.1'):
        self.gpu = gpu
        self.count = count
        self.kinds = dict(kinds or {})
        self.version = version
        self.calls = []
        self.description_calls = 0

    def descriptions(self, device=None):
        self.description_calls += 1
        rows = []
        for kernel in range(self.count):
            rows.append(gelu_description(kernel, self.version))
        return rows

    def call(self, x, w, bias, index):
        if self.gpu is not None:
            self.gpu.last = index
        self.calls.append(index)
        kind = self.kinds.get(index - OFFSET, 'erf')
        pre = F.linear(x, w, bias)
        if kind == 'tanh':
            return F.gelu(pre, approximate='tanh')
        out = cutlass_gelu_formula(pre)
        if kind == 'bad':
            out = out + 1.0
        if kind == 'model_error':
            out = out + 1e-3 * x[:, 1:2].abs()
        return out

    @contextlib.contextmanager
    def active(self):
        patches = [mock.patch.object(LT, 'cutlass_gelu_descriptions', side_effect=self.descriptions),
                   mock.patch.object(LT, 'cutlass_gelu_call', side_effect=self.call)]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            yield self


def gelu_description(kernel, version='3.5.1'):
    """FakeCutlassGelu's description of GELU kernel `kernel`."""
    return dict(index=kernel, name=f'simt_fake_{kernel}_gelu', tile=[64, 64, 8], warp=[32, 64, 8], stages=5,
                split_k=1, epilogue='gelu_bias', cutlass_version=version)


class TanhGpu(FakeGpu):
    """FakeGpu whose cuBLASLt GELU epilogue is the tanh approximation (what the I14 gate found on the L4)."""

    def lt_linear(self, x, w, bias, algo, epilogue=LT.EPILOGUE_AUTO):
        self.last = algo
        self.epilogues[algo] = epilogue
        out = F.linear(x, w, bias)
        if epilogue == LT.EPILOGUE_GELU_BIAS:
            out = F.gelu(out, approximate='tanh')
        if algo in self.bad:
            out = out + 1.0
        return out


def fake_gpu(cls=FakeGpu):
    return cls(burst_us=BURST_US, sustained_us=SUSTAINED_US)


def cpu_check_shape_with(check, shape, sample, device):
    """lt_gemm.check_shape_with on the CPU (the gate's probe and model inputs stay CPU tensors)."""
    return REAL_CHECK_SHAPE_WITH(check, shape, sample, 'cpu')


def gate_samples(shapes=GATE_SHAPES, seed=0):
    """{GELU shape: (x, w, bias)} like gelu_sampling's: x about N(0, 1) (a LayerNorm output), outputs of size ~1."""
    gen = torch.Generator().manual_seed(seed)
    samples = {}
    for shape in shapes:
        x = torch.randn(shape.m, shape.k, generator=gen)
        w = torch.randn(shape.n, shape.k, generator=gen) * shape.k ** -0.5
        bias = 0.1 * torch.randn(shape.n, generator=gen)
        samples[shape] = (x, w, bias)
    return samples


def verdict(allowed=(OFFSET, OFFSET + 1, OFFSET + 2), exact=True, shape=GELU_SHAPE, count=4):
    """A gelu_verdict-like CUTLASS verdict for `shape`: kernel k has probe error 1e-7 * (k + 1) and model error
    1e-6 * (k + 1); refused (exact=False) like a tanh epilogue."""
    name = LT.shape_name(shape._asdict())
    probe = []
    model = []
    for kernel in range(count):
        probe.append(dict(index=OFFSET + kernel, max_abs=1e-7 * (kernel + 1)))
        model.append(dict(index=OFFSET + kernel, max_abs=1e-6 * (kernel + 1)))
    result = dict(exact=exact, reason=None, exact_candidates={name: list(allowed)}, probe_max_abs=4e-7,
                  probe_max_abs_vs_tanh=4.7e-4, max_abs=4e-6, max_rel=1e-5, tolerance=LT.GELU_EXACT_TOL,
                  shapes=[dict(shape=name, probe=probe, model=model)])
    if not exact:
        result['reason'] = 'probe max abs error 4.700e-04 > 1e-05: the epilogue is not the exact erf GELU'
        result['exact_candidates'] = {name: []}
    return result


def gate_with(cutlass_verdict, lt_exact=False, lt_allowed=(0, 1, 2)):
    """A gelu_gate result: the cuBLASLt verdict (refused by default, like the L4's tanh epilogue) + `cutlass_verdict`."""
    if lt_exact:
        gate = dict(exact=True, reason=None, exact_candidates={GELU_NAME: list(lt_allowed)}, probe_max_abs=1e-7,
                    max_abs=1e-7, max_rel=1e-6)
    else:
        gate = dict(exact=False, reason='probe max abs error 4.7e-04 > 1e-05', exact_candidates={})
    gate['cutlass'] = cutlass_verdict
    return gate


# --------------------------------------------------------------------------------------------------
# The GELU kernel registry, the loader and the custom op
# --------------------------------------------------------------------------------------------------

def source_gelu_table():
    """The rows of csrc/cutlass_simt.cu gelu_table(): ((tile), (warp), stages) per gelu_kernel<...>()."""
    text = CUTLASS_SOURCE.read_text()
    pattern = r'gelu_kernel<(\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\d+)>\(\)'
    rows = []
    for match in re.finditer(pattern, text):
        numbers = [int(value) for value in match.groups()]
        rows.append((tuple(numbers[0:3]), tuple(numbers[3:6]), numbers[6]))
    return tuple(rows)


class GeluRegistryTest(unittest.TestCase):
    def test_gelu_kernel_table(self):
        table = CG.GELU_KERNEL_TABLE
        self.assertEqual(len(table), 6)
        self.assertEqual(len(set(table)), len(table))
        CG.check_gelu_table(table)
        for tile, warp, stages in table:
            with self.subTest(tile=tile, stages=stages):
                self.assertEqual(CUTLASS_SM80_SIMT.get(tile), warp)
                # A split_k = 1 T09 kernel with the same tile, warp tile and stages.
                self.assertIn((tile, warp, stages, 1), CG.KERNEL_TABLE)
        # The rows are T09 rows 0, 1, 2, 4, 5 and 6, in that order.
        expected = []
        for index in (0, 1, 2, 4, 5, 6):
            tile, warp, stages, split_k = CG.KERNEL_TABLE[index]
            self.assertEqual(split_k, 1)
            expected.append((tile, warp, stages))
        self.assertEqual(table, tuple(expected))

    def test_check_gelu_table_rejects_bad_rows(self):
        bad_rows = [((128, 128, 8), (48, 64, 8), 4),   # not a whole number of warp tiles
                    ((32, 128, 8), (32, 64, 8), 5),    # a valid CUTLASS tile, but not a T09 kernel
                    ((128, 128, 8), (32, 64, 8), 3)]   # not a T09 kernel (3 stages)
        for row in bad_rows:
            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    CG.check_gelu_table([row])

    def test_gelu_descriptions(self):
        rows = CG.gelu_registry()
        self.assertEqual(len(rows), len(CG.GELU_KERNEL_TABLE))
        t09_rows = CG.registry()
        names = set()
        for index, row in enumerate(rows):
            with self.subTest(index=index):
                self.assertEqual(tuple(row), CG.GELU_DESCRIPTION_KEYS)
                self.assertEqual(row['index'], index)
                self.assertEqual(row['epilogue'], 'gelu_bias')
                self.assertEqual(row['split_k'], 1)
                self.assertTrue(row['name'].endswith('_gelu'))
                tile, warp, stages = CG.GELU_KERNEL_TABLE[index]
                self.assertEqual((row['tile'], row['warp'], row['stages']), (list(tile), list(warp), stages))
                self.assertEqual(json.loads(json.dumps(row)), row)
                # Never equal to a T09 description (the choice table's description check tells them apart).
                for t09 in t09_rows:
                    self.assertNotEqual(row, t09)
                names.add(row['name'])
        self.assertEqual(len(names), len(rows))
        self.assertEqual(rows[0]['name'], 'simt_sgemm_256x128_8x4_gelu')

    def test_source_gelu_table_matches_the_registry(self):
        self.assertEqual(source_gelu_table(), CG.GELU_KERNEL_TABLE)

    def test_epilogue_constants(self):
        self.assertEqual(CG.EPILOGUE_AUTO, LT.EPILOGUE_AUTO)
        self.assertEqual(CG.EPILOGUE_GELU_BIAS, LT.EPILOGUE_GELU_BIAS)
        self.assertEqual(CG.EPILOGUES, (-1, 2))
        source = CUTLASS_SOURCE.read_text()
        self.assertIn('constexpr int64_t kEpilogueAuto = -1;', source)
        self.assertIn('constexpr int64_t kEpilogueGeluBias = 2;', source)

    def test_check_epilogue(self):
        bias = torch.zeros(4)
        CG.check_epilogue(CG.EPILOGUE_AUTO, None)
        CG.check_epilogue(CG.EPILOGUE_AUTO, bias)
        CG.check_epilogue(CG.EPILOGUE_GELU_BIAS, bias)
        with self.assertRaisesRegex(ValueError, 'needs a bias'):
            CG.check_epilogue(CG.EPILOGUE_GELU_BIAS, None)
        for epilogue in (0, 1, 3):
            with self.assertRaisesRegex(ValueError, 'epilogue must be one of'):
                CG.check_epilogue(epilogue, bias)

    def test_custom_op_epilogue_argument(self):
        with self.assertRaisesRegex(RuntimeError, 'runs on CUDA only'):
            CG.cutlass_linear(torch.zeros(2, 3), torch.zeros(4, 3), torch.zeros(4), 0, CG.EPILOGUE_GELU_BIAS)
        x = torch.empty(5, 3, device='meta')
        w = torch.empty(4, 3, device='meta')
        bias = torch.empty(4, device='meta')
        gelu = torch.ops.lewm.cutlass_linear(x, w, bias, 0, CG.EPILOGUE_GELU_BIAS)
        plain = torch.ops.lewm.cutlass_linear(x, w, None, 0)
        self.assertEqual(tuple(gelu.shape), (5, 4))
        self.assertEqual(tuple(plain.shape), (5, 4))
        self.assertEqual(gelu.device.type, 'meta')

    def test_check_extension_needs_the_gelu_kernels(self):
        CG.check_extension(fake_cutlass_extension())
        cases = [fake_cutlass_extension(gelu_table=CG.GELU_KERNEL_TABLE[:-1]),
                 fake_cutlass_extension(gelu_table=tuple(reversed(CG.GELU_KERNEL_TABLE))),
                 fake_cutlass_extension(gelu_functor='cutlass::epilogue::thread::GELU_taylor')]
        for extension in cases:
            with self.assertRaises(CG.CutlassUnavailable):
                CG.check_extension(extension)
        old = fake_cutlass_extension()
        del old.gelu_functor  # an extension without the GELU kernels (built before T10)
        with self.assertRaisesRegex(CG.CutlassUnavailable, 'GELU functor'):
            CG.check_extension(old)

    def test_cutlass_gelu_candidates(self):
        CG.reset_for_tests()
        self.addCleanup(CG.reset_for_tests)
        with mock.patch.object(CG, 'available', return_value=False):
            self.assertEqual(CG.cutlass_gelu_candidates(), [])
        with (mock.patch.object(CG, 'available', return_value=True),
              mock.patch.object(CG, 'cutlass_version', return_value='3.5.1')):
            rows = CG.cutlass_gelu_candidates()
        self.assertEqual(len(rows), len(CG.GELU_KERNEL_TABLE))
        for row, expected in zip(rows, CG.gelu_registry()):
            self.assertEqual(row['cutlass_version'], '3.5.1')
            del row['cutlass_version']
            self.assertEqual(row, expected)
        # lt_gemm's wrapper needs an available CUTLASS.
        with (mock.patch.object(CG, 'available', return_value=False),
              mock.patch.object(CG, 'unavailable_reason', return_value='no headers')):
            with self.assertRaisesRegex(RuntimeError, 'CUTLASS is unavailable'):
                LT.cutlass_gelu_descriptions('cuda:0')


# --------------------------------------------------------------------------------------------------
# The source: the erf GELU functor, no split-K, strict FP32, no fast math
# --------------------------------------------------------------------------------------------------

class GeluSourceTest(unittest.TestCase):
    def test_gelu_epilogue_is_the_erf_functor(self):
        text = CUTLASS_SOURCE.read_text()
        code = code_lines(text)
        compact = ' '.join(code.split())
        self.assertIn('using GeluEpilogueOp = cutlass::epilogue::thread::LinearCombinationGeneric< '
                      'cutlass::epilogue::thread::GELU, float, 1, float, float, '
                      'cutlass::epilogue::thread::ScaleType::Default, cutlass::FloatRoundStyle::round_to_nearest, '
                      'true>;', compact)
        self.assertIn('#include "cutlass/epilogue/thread/activation.h"', code)
        # Never the Taylor / tanh GELU (anywhere in the file), and no tanh in the code.
        self.assertNotIn('GELU_taylor', text)
        self.assertNotIn('fast_tanh', text)
        self.assertNotIn('tanh', code)
        # The extension names its functor, and the loader checks the name.
        self.assertIn('m.attr("gelu_functor") = "cutlass::epilogue::thread::GELU";', code)
        self.assertEqual(CG.GELU_FUNCTOR, 'cutlass::epilogue::thread::GELU')

    def test_gelu_kernels_have_no_split_k(self):
        code = code_lines(CUTLASS_SOURCE.read_text())
        compact = ' '.join(code.split())
        self.assertIn('using Gemm = SimtGemm<TileM, TileN, TileK, WarpM, WarpN, WarpK, Stages, GeluEpilogueOp, false>; '
                      'return make_candidate<Gemm>(1);', compact)
        # GeluEpilogueOp: defined once, used by gelu_kernel only.
        self.assertEqual(code.count('GeluEpilogueOp'), 2)
        # The SimtGemm alias passes its SplitKSerial parameter to CUTLASS (T09 kernels keep the default, true).
        self.assertIn('typename Epilogue = EpilogueOp, bool SplitKSerial = true>', compact)
        self.assertIn('Epilogue, Swizzle, Stages, 1, 1, SplitKSerial, cutlass::arch::OpMultiplyAdd>;', compact)

    def test_every_kernel_goes_through_the_strict_fp32_checks(self):
        text = CUTLASS_SOURCE.read_text()
        code = code_lines(text)
        start = code.index('Candidate make_candidate(int split_k) {')
        end = code.index('Candidate candidate(int split_k) {')
        self.assertEqual(code[start:end].count('static_assert('), 6)
        self.assertEqual(code.count('static_assert('), 6)
        self.assertEqual(code.count('return make_candidate<Gemm>('), 2)  # candidate() and gelu_kernel()
        for token in FORBIDDEN_TOKENS:
            with self.subTest(token=token):
                self.assertNotIn(token, code)

    def test_no_fast_math(self):
        code = code_lines(CUTLASS_SOURCE.read_text())
        for token in ('use_fast_math', '__expf', '__fdividef', '__frcp', '__fsqrt', '__erff', '#pragma'):
            with self.subTest(token=token):
                self.assertNotIn(token, code)
        for flags in (CG.CXX_FLAGS, CG.CUDA_FLAGS):
            CG.check_build_flags(flags)
            for flag in flags:
                self.assertNotIn('fast', flag)
                self.assertNotIn('ftz', flag)
        self.assertIn('--use_fast_math', CG.FORBIDDEN_FLAGS)

    def test_cutlass_header_gelu_is_erf(self):
        """With CUTLASS headers installed (the GPU instance): their GELU<float> is the erf form."""
        include = CG.find_cutlass_include()
        if include is None:
            self.skipTest('CUTLASS headers not found (tools/aws/get_cutlass.sh installs them on the GPU instance)')
        activation = (Path(include) / 'cutlass' / 'epilogue' / 'thread' / 'activation.h').read_text()
        start = activation.index('struct GELU<float>')
        block = activation[start:activation.index('};', start)]
        self.assertIn('erff(', block)
        self.assertNotIn('tanh', block)
        alias = (Path(include) / 'cutlass' / 'epilogue' / 'thread' / 'linear_combination_gelu.h').read_text()
        self.assertIn('LinearCombinationGeneric<GELU,', alias)


# --------------------------------------------------------------------------------------------------
# The gate (real gelu_gate code with fake kernels on the CPU)
# --------------------------------------------------------------------------------------------------

class GeluGateTest(unittest.TestCase):
    def setUp(self):
        LT.clear_choices()
        self.addCleanup(LT.clear_choices)

    def run_gate(self, kinds=None, backends=CUT, samples=None, cutlass_count=3):
        """gelu_gate with TanhGpu as cuBLASLt and FakeCutlassGelu(kinds) as the CUTLASS GELU kernels."""
        gpu = fake_gpu(TanhGpu)
        cutlass = FakeCutlassGelu(gpu, count=cutlass_count, kinds=kinds)
        if samples is None:
            samples = gate_samples()
        with (gpu.active(), cutlass.active(),
              mock.patch.object(LT, 'check_shape_with', side_effect=cpu_check_shape_with),
              LT.using_gemm_backends(backends)):
            gate = LT.gelu_gate(samples, device='cuda:0')
        return gate, cutlass

    def test_erf_kernels_pass_and_tanh_cublaslt_is_refused(self):
        gate, cutlass = self.run_gate()
        # cuBLASLt (tanh): refused, exactly as before T10.
        self.assertFalse(gate['exact'])
        self.assertIn('not the exact erf GELU', gate['reason'])
        self.assertGreater(gate['probe_max_abs'], 1e-4)
        # CUTLASS (CUTLASS's erf formula): accepted, every kernel exact on both inputs.
        cut = gate['cutlass']
        self.assertTrue(cut['exact'], cut['reason'])
        self.assertIsNone(cut['reason'])
        self.assertLessEqual(cut['probe_max_abs'], LT.GELU_EXACT_TOL)
        self.assertLessEqual(cut['max_abs'], LT.GELU_EXACT_TOL)
        self.assertGreater(cut['probe_max_abs_vs_tanh'], 1e-4)  # the probe does tell erf and tanh apart
        for shape in GATE_SHAPES:
            name = LT.shape_name(shape._asdict())
            self.assertEqual(cut['exact_candidates'][name], [OFFSET, OFFSET + 1, OFFSET + 2])
        self.assertEqual(len(cut['shapes']), len(GATE_SHAPES))
        for row in cut['shapes']:
            self.assertEqual([item['index'] for item in row['probe']], [OFFSET, OFFSET + 1, OFFSET + 2])
            self.assertEqual(len(row['model']), 3)
        # Both inputs (probe and model) of both shapes ran every kernel.
        self.assertEqual(len(cutlass.calls), 2 * len(GATE_SHAPES) * 3)
        self.assertIs(LT._GELU_GATES[0], gate)
        summary = LT.gelu_gate_summary(gate)
        self.assertFalse(summary['exact'])
        self.assertTrue(summary['cutlass']['exact'])
        self.assertEqual(set(summary['cutlass']), {'exact', 'reason', 'tolerance', 'probe_max_abs',
                                                   'probe_max_abs_vs_tanh', 'max_abs', 'max_rel'})

    def test_a_tanh_cutlass_kernel_is_refused(self):
        gate, _ = self.run_gate(kinds={1: 'tanh'})
        cut = gate['cutlass']
        self.assertFalse(cut['exact'])
        self.assertIn('not the exact erf GELU', cut['reason'])
        self.assertGreater(cut['probe_max_abs'], 1e-4)
        refusal, allowed = LT.cutlass_gelu_refusal(gate, GATE_SHAPES[0])
        self.assertIn('CUTLASS GELU epilogue refused by the gate', refusal)
        self.assertIsNone(allowed)
        # A kernel that is only tanh: refused too.
        gate, _ = self.run_gate(kinds={0: 'tanh'}, cutlass_count=1)
        self.assertFalse(gate['cutlass']['exact'])

    def test_a_kernel_inexact_on_model_inputs_is_left_out(self):
        gate, _ = self.run_gate(kinds={1: 'model_error'})
        cut = gate['cutlass']
        self.assertTrue(cut['exact'], cut['reason'])
        self.assertLessEqual(cut['probe_max_abs'], LT.GELU_EXACT_TOL)
        self.assertGreater(cut['max_abs'], LT.GELU_EXACT_TOL)
        for shape in GATE_SHAPES:
            refusal, allowed = LT.cutlass_gelu_refusal(gate, shape)
            self.assertIsNone(refusal)
            self.assertEqual(allowed, [OFFSET, OFFSET + 2])
        # Every kernel inexact on the model inputs: refused.
        gate, _ = self.run_gate(kinds={0: 'model_error'}, cutlass_count=1)
        self.assertFalse(gate['cutlass']['exact'])
        self.assertIn('no candidate within', gate['cutlass']['reason'])

    def test_failed_kernels_and_no_samples(self):
        gate, _ = self.run_gate(samples={})
        self.assertFalse(gate['cutlass']['exact'])
        self.assertIn('no model inputs', gate['cutlass']['reason'])
        gpu = fake_gpu(TanhGpu)
        failing = FakeCutlassGelu(gpu, count=2)
        with (gpu.active(), failing.active(),
              mock.patch.object(LT, 'cutlass_gelu_call', side_effect=RuntimeError('launch failed\nmore')),
              mock.patch.object(LT, 'check_shape_with', side_effect=cpu_check_shape_with),
              LT.using_gemm_backends(CUT)):
            gate = LT.gelu_gate(gate_samples(), device='cuda:0')
        self.assertFalse(gate['cutlass']['exact'])
        self.assertIn('no CUTLASS GELU kernel ran', gate['cutlass']['reason'])
        self.assertEqual(gate['cutlass']['shapes'][0]['probe'][0]['error'], 'launch failed')

    def test_without_cutlass_there_is_no_cutlass_verdict(self):
        gate, cutlass = self.run_gate(backends=('cublaslt',))
        self.assertIsNone(gate['cutlass'])
        self.assertEqual(cutlass.calls, [])
        self.assertEqual(cutlass.description_calls, 0)
        self.assertNotIn('cutlass', LT.gelu_gate_summary(gate))
        refusal, allowed = LT.cutlass_gelu_refusal(gate, GATE_SHAPES[0])
        self.assertIn('did not check the CUTLASS GELU kernels', refusal)
        self.assertIsNone(allowed)
        refusal, _ = LT.cutlass_gelu_refusal(None, GATE_SHAPES[0])
        self.assertIsNotNone(refusal)

    def test_gate_errors(self):
        errors = LT.gate_errors(verdict(), GELU_SHAPE)
        self.assertEqual(sorted(errors), [OFFSET, OFFSET + 1, OFFSET + 2, OFFSET + 3])
        self.assertEqual(errors[OFFSET + 1], dict(gate_probe_max_abs=2e-7, gate_model_max_abs=2e-6))
        self.assertEqual(LT.gate_errors(verdict(), SHAPE._replace(m=7)), {})
        self.assertEqual(LT.gate_errors(None, GELU_SHAPE), {})
        self.assertEqual(LT.gate_errors(dict(exact=True), GELU_SHAPE), {})  # old gates without rows


# --------------------------------------------------------------------------------------------------
# Tuning with fake GPU primitives
# --------------------------------------------------------------------------------------------------

class TuningHarness:
    """setUp and helpers of the tuning tests (a mixin: the TestCase classes below add the tests)."""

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

    def tune(self, shapes, gate=None, backends=CUT, mode='burst', gpu=None, kinds=None, samples=None):
        """tune_shapes in the fake process: FakeGpu (cuBLASLt), FakeCutlass (bias kernels: 3, kernel 2 wrong) and
        FakeCutlassGelu (GELU kernels: 4, `kinds`). gate: a gelu_gate result to use (None: the real gate runs on
        `samples` on the CPU). Returns (report, gpu, cutlass GELU fake, printed)."""
        if gpu is None:
            gpu = fake_gpu()
        cutlass = FakeCutlass(gpu)
        gelu = FakeCutlassGelu(gpu, kinds=kinds)
        gate_patch = mock.patch.object(LT, 'check_shape_with', side_effect=cpu_check_shape_with)
        if gate is not None:
            gate_patch = mock.patch.object(LT, 'gelu_gate', return_value=gate)
        printed = io.StringIO()
        with (fake_process(), gpu.active(), cutlass.active(), gelu.active(), gate_patch,
              contextlib.redirect_stdout(printed)):
            report = LT.tune_shapes(shapes, device='cuda:0', tune_mode=mode, report_path=self.report_path(),
                                    gelu_samples=samples, gemm_backends=backends)
        return report, gpu, gelu, printed.getvalue()

    def gelu_row(self, report):
        for row in report['shapes']:
            if row.get('gelu'):
                return row
        self.fail('no GELU row in the report')


class CutGeluTuningTest(TuningHarness, unittest.TestCase):
    def test_only_exact_kernels_are_checked_and_timed(self):
        # The gate allows kernels 0, 1 and 2 (not 3); kernel 2 is wrong on the random problem.
        report, gpu, gelu, _ = self.tune([GELU_SHAPE], gate=gate_with(verdict()), kinds={2: 'bad'})
        # The bias twin first (cuBLASLt 0-2 and CUTLASS bias kernels 0-1 pass), then the GELU shape.
        twin_timed = [LT.TORCH_DEFAULT, 0, 1, 2, OFFSET, OFFSET + 1]
        self.assertEqual(gpu.timed, twin_timed + [LT.TORCH_DEFAULT, OFFSET, OFFSET + 1])
        # Check kernel 0, time it (one call), check and time kernel 1, check kernel 2 (wrong: not timed). Kernel 3 is
        # not exact on the gate inputs: never run.
        self.assertEqual(gelu.calls, [OFFSET, OFFSET, OFFSET + 1, OFFSET + 1, OFFSET + 2])
        row = self.gelu_row(report)
        self.assertEqual((row['chosen_index'], row['chosen_us'], row['backend']), (OFFSET + 1, 7.0, 'cutlass'))
        self.assertTrue(row['refused'])           # cuBLASLt's (tanh) GELU epilogue stays refused
        self.assertFalse(row['cutlass_refused'])
        self.assertIsNone(row['cutlass_refusal'])
        self.assertEqual(row['candidate_count'], 4)  # no cuBLASLt GELU rows (refused), 4 CUTLASS GELU rows
        rows = row['candidates']
        self.assertEqual([item['index'] for item in rows], [OFFSET, OFFSET + 1, OFFSET + 2, OFFSET + 3])
        self.assertEqual([item['kernel_index'] for item in rows], [0, 1, 2, 3])
        self.assertEqual([item['ok'] for item in rows], [True, True, False, False])
        self.assertEqual(rows[3]['error'], 'not exact on the gate inputs')
        self.assertNotIn('max_abs_diff', rows[3])
        self.assertNotIn('median_us', rows[2])
        for kernel, item in enumerate(rows):
            self.assertEqual(item['backend'], 'cutlass')
            self.assertEqual(item['epilogue'], 'gelu_bias')
            self.assertEqual(item['gate_probe_max_abs'], 1e-7 * (kernel + 1))
            self.assertEqual(item['gate_model_max_abs'], 1e-6 * (kernel + 1))
        # The choice lives under the CUTLASS backend set only, and linear_gelu runs it.
        with LT.using_gemm_backends(CUT):
            self.assertEqual(LT.choice_for('cuda:0', GELU_SHAPE), OFFSET + 1)
        self.assertIsNone(LT.choice_for('cuda:0', GELU_SHAPE))
        summary = LT.summarize_report(report)
        self.assertEqual(summary['chosen'][GELU_NAME]['backend'], 'cutlass')
        self.assertFalse(summary['chosen'][GELU_NAME]['cutlass_refused'])
        self.assertEqual(summary['gelu_backend_counts'], dict(torch=0, cublaslt=0, cutlass=1))
        self.assertTrue(summary['gelu_gate']['cutlass']['exact'])

    def test_refused_cutlass_verdict_adds_no_rows(self):
        report, gpu, gelu, _ = self.tune([GELU_SHAPE], gate=gate_with(verdict(exact=False)))
        row = self.gelu_row(report)
        self.assertEqual(row['candidates'], [])
        self.assertEqual(row['chosen_index'], LT.TORCH_DEFAULT)
        self.assertTrue(row['cutlass_refused'])
        self.assertIn('CUTLASS GELU epilogue refused by the gate', row['cutlass_refusal'])
        self.assertEqual(gelu.calls, [])
        self.assertEqual(gelu.description_calls, 0)
        # A gate without a CUTLASS verdict (made without 'cutlass'): refused the same way.
        LT.clear_choices()
        report, _, gelu, _ = self.tune([GELU_SHAPE], gate=gate_with(None))
        self.assertIn('did not check the CUTLASS GELU kernels', self.gelu_row(report)['cutlass_refusal'])
        self.assertEqual(gelu.calls, [])

    def test_cublaslt_and_cutlass_gelu_candidates_together(self):
        # cuBLASLt passed (allowed 0, 1) and CUTLASS passed (allowed 0-3): both kinds of rows, the fastest wins.
        gate = gate_with(verdict(allowed=(OFFSET, OFFSET + 1, OFFSET + 2, OFFSET + 3)), lt_exact=True,
                         lt_allowed=(0, 1))
        report, _, _, _ = self.tune([GELU_SHAPE], gate=gate)
        row = self.gelu_row(report)
        indices = [item['index'] for item in row['candidates']]
        self.assertEqual(indices, [0, 1, 2, 3, OFFSET, OFFSET + 1, OFFSET + 2, OFFSET + 3])
        self.assertEqual(row['candidates'][2]['error'], 'not exact on the gate inputs')  # cuBLASLt 2
        self.assertEqual((row['chosen_index'], row['chosen_us']), (OFFSET + 3, 2.0))
        self.assertFalse(row['refused'])
        self.assertFalse(row['cutlass_refused'])

    def test_sustained_mode_retimes_cutlass_gelu_kernels(self):
        report, gpu, _, _ = self.tune([GELU_SHAPE], gate=gate_with(verdict()), mode='sustained', kinds={2: 'bad'})
        captured = []
        for event in gpu.events('capture'):
            captured.append(event[1])
        # Twin: default, cuBLASLt 0-2, CUTLASS bias 0-1; GELU: default, CUTLASS GELU 0-1.
        self.assertEqual(captured, [LT.TORCH_DEFAULT, 0, 1, 2, OFFSET, OFFSET + 1,
                                    LT.TORCH_DEFAULT, OFFSET, OFFSET + 1])
        row = self.gelu_row(report)
        self.assertEqual(row['burst_chosen_index'], OFFSET + 1)
        self.assertEqual(row['chosen_index'], OFFSET)
        self.assertEqual(row['backend'], 'cutlass')
        self.assertAlmostEqual(row['chosen_us'], 7.5 * median_factor())
        self.assertEqual(row['candidates'][1]['burst_us'], 7.0)

    def test_default_set_never_touches_cutlass_gelu(self):
        gate = gate_with(verdict())
        report, gpu, gelu, _ = self.tune([GELU_SHAPE], gate=gate, backends=('cublaslt',))
        row = self.gelu_row(report)
        self.assertNotIn('cutlass_refused', row)
        self.assertEqual(gelu.calls, [])
        self.assertEqual(gelu.description_calls, 0)
        self.assertNotIn('cutlass_refused', LT.summarize_report(report)['chosen'][GELU_NAME])

    def test_gate_to_tuning_end_to_end(self):
        """The real gate on CPU samples (tanh cuBLASLt, CUTLASS erf kernels, kernel 1 inexact on model inputs)."""
        samples = gate_samples(shapes=(GELU_SHAPE,))
        report, gpu, gelu, printed = self.tune([GELU_SHAPE], gpu=fake_gpu(TanhGpu), kinds={1: 'model_error'},
                                               samples=samples)
        gate = report['gelu_gate']
        self.assertFalse(gate['exact'])
        self.assertTrue(gate['cutlass']['exact'])
        self.assertEqual(gate['cutlass']['exact_candidates'][GELU_NAME], [OFFSET, OFFSET + 2, OFFSET + 3])
        self.assertIn('GELU epilogue REFUSED (bias GEMM + separate GELU instead)', printed)
        self.assertIn('CUTLASS GELU epilogue gate PASSED', printed)
        row = self.gelu_row(report)
        self.assertEqual([item['ok'] for item in row['candidates']], [True, False, True, True])
        self.assertEqual(row['candidates'][1]['error'], 'not exact on the gate inputs')
        self.assertGreater(row['candidates'][1]['gate_model_max_abs'], LT.GELU_EXACT_TOL)
        self.assertLessEqual(row['candidates'][0]['gate_model_max_abs'], LT.GELU_EXACT_TOL)
        self.assertEqual(row['chosen_index'], OFFSET + 3)  # 2.0 us
        saved = json.loads(Path(report['path']).read_text())
        self.assertTrue(saved['gelu_gate']['cutlass']['exact'])
        # A tanh CUTLASS kernel refuses the CUTLASS GELU epilogue as a whole.
        LT.clear_choices()
        report, _, _, printed = self.tune([GELU_SHAPE], gpu=fake_gpu(TanhGpu), kinds={0: 'tanh'}, samples=samples)
        self.assertIn('CUTLASS GELU epilogue REFUSED', printed)
        row = self.gelu_row(report)
        self.assertEqual((row['candidates'], row['chosen_index']), ([], LT.TORCH_DEFAULT))

    def test_dispatch(self):
        x = FakeCudaInput(64, 16)
        weight = torch.zeros(32, 16)
        bias = torch.zeros(32)
        with LT.using_gemm_backends(CUT):
            LT.set_choice('cuda:0', GELU_SHAPE, OFFSET + 4)
            with (mock.patch.object(CG, 'cutlass_linear', side_effect=fake_cutlass_linear) as cutlass,
                  mock.patch.object(LT, 'lt_linear') as lt_linear):
                out = LT.linear_gelu(x, weight, bias)
            lt_linear.assert_not_called()
        self.assertEqual((out.index, out.epilogue), (('cutlass', 4), CG.EPILOGUE_GELU_BIAS))
        self.assertEqual(cutlass.call_count, 1)
        # Without the backend set the CUTLASS choice is invisible: the CPU-free fallback (not tuned) is the unfused path.
        with (mock.patch.object(LT, 'linear', return_value='bias_gemm') as linear,
              mock.patch.object(LT.F, 'gelu', side_effect=lambda out, approximate='none': ('gelu', out))):
            self.assertEqual(LT.linear_gelu(x, weight, bias), ('gelu', 'bias_gemm'))
        linear.assert_called_once()
        # candidate_call and check_choice run the CUTLASS GELU kernel for a GELU epilogue.
        call = LT.candidate_call('x', 'w', 'b', OFFSET + 2, LT.EPILOGUE_GELU_BIAS)
        self.assertIs(call.func, LT.cutlass_gelu_call)
        self.assertEqual(call.args, ('x', 'w', 'b', OFFSET + 2))
        self.assertIs(LT.candidate_call('x', 'w', 'b', OFFSET + 2).func, LT.cutlass_call)
        gpu = fake_gpu()
        gelu = FakeCutlassGelu(gpu, kinds={1: 'bad'})
        with gpu.active(), gelu.active():
            ok, diff, _, error = LT.check_choice(GELU_SHAPE, OFFSET, 'cuda:0')
            bad = LT.check_choice(GELU_SHAPE, OFFSET + 1, 'cuda:0')
        self.assertTrue(ok)
        self.assertIsNone(error)
        self.assertLess(diff, 1e-5)
        self.assertFalse(bad[0])
        self.assertEqual(gelu.calls, [OFFSET, OFFSET + 1])

    def test_real_cutlass_gelu_call(self):
        """cutlass_gelu_call passes the GELU kernel index and EPILOGUE_GELU_BIAS to lewm::cutlass_linear."""
        with mock.patch.object(CG, 'cutlass_linear', side_effect=fake_cutlass_linear) as cutlass:
            out = LT.cutlass_gelu_call('x', 'w', 'b', OFFSET + 5)
        self.assertEqual((out.index, out.epilogue), (('cutlass', 5), CG.EPILOGUE_GELU_BIAS))
        cutlass.assert_called_once_with('x', 'w', 'b', 5, CG.EPILOGUE_GELU_BIAS)


# --------------------------------------------------------------------------------------------------
# The choice table
# --------------------------------------------------------------------------------------------------

def gelu_stored(kernel, candidate=None, chosen_us=7.0, default_us=10.0, source='committed.json'):
    """A table entry for CUTLASS GELU kernel `kernel` as FakeCutlassGelu describes it (candidate: another one)."""
    if candidate is None:
        candidate = gelu_description(kernel)
    return dict(index=OFFSET + kernel, candidate=candidate, chosen_us=chosen_us, default_us=default_us,
                source=source, backend='cutlass')


def twin_stored():
    """The bias twin as F.linear in the table (no timing for the twin)."""
    return dict(index=LT.TORCH_DEFAULT, candidate=None, chosen_us=10.0, default_us=10.0, source='committed.json',
                backend='torch')


class CutGeluChoiceTableTest(TuningHarness, unittest.TestCase):
    def save(self, choices):
        path = self.directory / 'committed.json'
        LT.save_choice_table(table_of(choices), path)
        LT.use_choice_table(path)

    def test_tuned_gelu_choice_is_stored_with_its_gelu_description(self):
        LT.use_choice_table(self.directory / 'out.json')  # missing: starts empty
        self.tune([GELU_SHAPE], gate=gate_with(verdict()), kinds={2: 'bad'})
        table = LT.active_choice_table()
        key = LT.choice_key(GELU_SHAPE, 'burst', CUT)
        self.assertTrue(key.endswith('|gelu=1|backends=cublaslt+cutlass'))
        entry = table['choices'][key]
        self.assertEqual(entry['index'], OFFSET + 1)
        self.assertEqual(entry['backend'], 'cutlass')
        self.assertEqual(entry['candidate'], gelu_description(1))
        self.assertEqual(entry['candidate']['epilogue'], 'gelu_bias')
        # The bias twin's key holds a bias-kernel description (no epilogue).
        twin = table['choices'][LT.choice_key(SHAPE, 'burst', CUT)]
        self.assertNotIn('epilogue', twin['candidate'] or {})
        self.assertNotIn(LT.choice_key(GELU_SHAPE, 'burst'), table['choices'])
        LT.check_choice_table(table, 'test')

    def test_table_hit_needs_no_timing(self):
        self.save({LT.choice_key(GELU_SHAPE, 'burst', CUT): gelu_stored(1),
                   LT.choice_key(SHAPE, 'burst', CUT): twin_stored()})
        report, gpu, gelu, _ = self.tune([GELU_SHAPE], gate=gate_with(verdict()))
        self.assertEqual(gpu.timed, [])
        self.assertEqual(gelu.calls, [OFFSET + 1])  # only the numerical check
        row = self.gelu_row(report)
        self.assertEqual((row['choice_source'], row['chosen_index'], row['backend']), ('table', OFFSET + 1, 'cutlass'))
        self.assertFalse(row['cutlass_refused'])
        self.assertTrue(row['refused'])
        with LT.using_gemm_backends(CUT):
            self.assertEqual(LT.choice_for('cuda:0', GELU_SHAPE), OFFSET + 1)

    def test_stale_or_unsafe_gelu_choices_are_tuned_again(self):
        bias_description = dict(index=1, name='simt_fake_1', tile=[64, 64, 8], warp=[32, 64, 8], stages=5, split_k=1,
                                cutlass_version='3.5.1')
        cases = [
            ('a bias-kernel description', gelu_stored(1, candidate=bias_description), gate_with(verdict()),
             'CUTLASS GELU kernel 1 changed'),
            ('another CUTLASS version', gelu_stored(1, candidate=gelu_description(1, '3.4.0')), gate_with(verdict()),
             'CUTLASS GELU kernel 1 changed'),
            ('a refused CUTLASS verdict', gelu_stored(1), gate_with(verdict(exact=False)),
             'CUTLASS GELU epilogue refused by the gate'),
            ('a gate without a CUTLASS verdict', gelu_stored(1), gate_with(None),
             'did not check the CUTLASS GELU kernels'),
            ('a kernel the gate did not find exact', gelu_stored(3), gate_with(verdict()),
             'CUTLASS GELU kernel 3 is not exact on the GELU gate inputs'),
            ('a kernel out of range', gelu_stored(9), gate_with(verdict(allowed=(OFFSET + 9,))),
             'not among the 4 CUTLASS candidates'),
            ('a wrong kernel', gelu_stored(2), gate_with(verdict()), 'CUTLASS GELU kernel 2 fails the check'),
        ]
        for label, entry, gate, message in cases:
            with self.subTest(label):
                LT.clear_choices()
                LT.reset_choice_table()
                self.save({LT.choice_key(GELU_SHAPE, 'burst', CUT): entry,
                           LT.choice_key(SHAPE, 'burst', CUT): twin_stored()})
                report, _, _, printed = self.tune([GELU_SHAPE], gate=gate, kinds={2: 'bad'})
                row = self.gelu_row(report)
                self.assertEqual(row['choice_source'], 'tuned')
                self.assertIn(message, row['table_mismatch'])
                self.assertIn('is tuned again', printed)
                stored = LT.active_choice_table()['choices'][LT.choice_key(GELU_SHAPE, 'burst', CUT)]
                self.assertEqual(stored['index'], row['chosen_index'])  # replaced by the new tuning

    def test_cutlass_gelu_choice_under_a_default_key_is_refused(self):
        self.save({LT.choice_key(GELU_SHAPE, 'burst'): gelu_stored(1)})
        report, _, gelu, _ = self.tune([GELU_SHAPE], gate=gate_with(verdict()), backends=('cublaslt',))
        row = self.gelu_row(report)
        self.assertIn('has no cutlass', row['table_mismatch'])
        self.assertEqual(row['chosen_index'], LT.TORCH_DEFAULT)
        self.assertEqual(gelu.calls, [])


# --------------------------------------------------------------------------------------------------
# Benchmark configs, the planner options and _tune_gemms
# --------------------------------------------------------------------------------------------------

class T10ConfigTest(unittest.TestCase):
    def test_t10_table_and_options(self):
        self.assertEqual(B.T10_CONFIGS, EXPECTED_T10)
        for name, base in EXPECTED_T10.items():
            with self.subTest(name=name):
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name][0], 'cuda_whole_graph')
                expected = dict(B.RUNNER_OPTIONS[base])
                expected['gemm_backends'] = CUT
                expected['lt_gelu_epilogue'] = True
                self.assertEqual(B.RUNNER_OPTIONS[name], expected)
                self.assertNotIn('lt_gelu_epilogue', B.RUNNER_OPTIONS[base])
                self.assertNotIn('gemm_backends', B.RUNNER_OPTIONS[base])
                self.assertEqual(B.RUNNER_OPTIONS[name]['gemm_impl'], 'cublaslt')
                self.assertNotIn(name, B.DEFAULT_CUDA_CONFIGS)
                self.assertEqual(B.concurrent_parts(name), 0)
                self.assertEqual(B.config_layout(name), 'late')
                self.assertEqual(B.single_request_twin(name), name)
                # Its _cut twin (T09) has the same options without the GELU epilogue, where it exists.
                cut_twin = name.replace('_cutgelu', '_cut')
                if cut_twin in B.T09_CONFIGS:
                    twin_options = dict(B.RUNNER_OPTIONS[cut_twin])
                    twin_options['lt_gelu_epilogue'] = True
                    self.assertEqual(B.RUNNER_OPTIONS[name], twin_options)
        options = B.RUNNER_OPTIONS['optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cutgelu']
        self.assertEqual((options['wide_chunk_roots'], options['attn_impl'], options['lt_nocopy']),
                         (4, 'triton_split', True))
        self.assertTrue(B.uses_graph_encoder('optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_cutgelu'))
        self.assertFalse(B.uses_graph_encoder('optimized_tree_cuda_cond_merge_lt_cutgelu'))


    def test_runners_compose_the_options(self):
        model = fake_cuda_model()
        for name, base in EXPECTED_T10.items():
            with self.subTest(name=name):
                # The constructor validates the combination (lt_gelu_epilogue + I16 / I17 / T02 / T09).
                plain = WholeSearchCUDAGraph(None, layout='late', **B.RUNNER_OPTIONS[name])
                self.assertTrue(plain.lt_gelu_epilogue)
                self.assertEqual(plain.gemm_backends, CUT)
                with mock.patch.dict(B._RUNNER_CACHE, {}, clear=True):
                    runner = B.get_batch_runner(model, name, 8)
                    base_runner = B.get_batch_runner(model, base, 8)
                    single = B.get_runner(model, name, 1)
                self.assertIsInstance(runner, WholeSearchCUDAGraph)
                for built in (runner, single):
                    self.assertTrue(built.lt_gelu_epilogue)
                    self.assertEqual(built.gemm_backends, CUT)
                    self.assertEqual(built.rollout_impl, 'fast')
                self.assertFalse(base_runner.lt_gelu_epilogue)
                self.assertEqual(runner.wide_chunk_roots, base_runner.wide_chunk_roots)
                self.assertEqual(runner.attn_impl, base_runner.attn_impl)
                self.assertEqual(runner.lt_nocopy, base_runner.lt_nocopy)
                self.assertEqual(runner.graph_encoder, base_runner.graph_encoder)


class TuneGemmsGeluTest(unittest.TestCase):
    """_tune_gemms of a T10 runner (tune_shapes mocked): GELU shapes, real GELU samples and the CUTLASS backend set."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    @torch.inference_mode()
    def test_tune_gemms_passes_samples_and_backends(self):
        name = 'optimized_tree_cuda_cond_merge_lt_cutgelu'
        plan = O.tree_plan('late', 'cpu', batch_size=1)
        tables = FR.get_conditioning_tables(self.model, plan)
        gelu_row = dict(m=30, n=2048, k=192, has_bias=True, gelu=True, chosen_index=OFFSET + 2, calls=12,
                        default_us=20.0, chosen_us=15.0, candidate_count=6, refused=True, cutlass_refused=False)
        twin_row = dict(m=30, n=2048, k=192, has_bias=True, chosen_index=OFFSET, calls=0, default_us=10.0,
                        chosen_us=9.0, candidate_count=20)
        gate = gate_with(verdict())
        report = dict(shapes=[twin_row, gelu_row], weighted=dict(default_us=1.0, chosen_us=1.0, speedup=1.0),
                      path='/tmp/fake.json', tune_seconds=0.0, compute_type='CUBLAS_COMPUTE_32F', tune_mode='burst',
                      gemm_backends=list(CUT), gelu_gate=gate)
        runner = WholeSearchCUDAGraph(self.model, layout='late', **B.RUNNER_OPTIONS[name])
        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(CG, 'available', return_value=True),
              mock.patch.object(LT, 'tune_shapes', return_value=report) as tune,
              contextlib.redirect_stdout(io.StringIO()) as printed):
            summary = runner._tune_gemms(torch.device('cpu'), plan, tables)
        self.assertEqual(tune.call_args.kwargs['gemm_backends'], CUT)
        shapes = LT.count_shapes(tune.call_args.args[0])
        gelu_shapes = sorted(shape for shape in shapes if shape.gelu)
        self.assertTrue(gelu_shapes)
        for shape in gelu_shapes:
            self.assertEqual((shape.n, shape.k), (2048, 192))  # only the FeedForward up-projection
        samples = tune.call_args.kwargs['gelu_samples']
        self.assertEqual(sorted(samples), gelu_shapes)
        self.assertEqual(summary['gelu_backend_counts'], dict(torch=0, cublaslt=0, cutlass=1))
        self.assertTrue(summary['gelu_gate']['cutlass']['exact'])
        self.assertFalse(summary['chosen']['M30_N2048_K192_bias_gelu']['cutlass_refused'])
        self.assertIn('GELU shapes: 1 chose a CUTLASS exact-GELU kernel', printed.getvalue())


class ProfileStagesTest(unittest.TestCase):
    """profile_request: the timed stages of a T10 config run linear_gelu with the CUTLASS backend set active."""

    def test_timed_stages_get_the_gelu_epilogue(self):
        calls = []

        class Stop(Exception):
            pass

        def fake_make_stage_fns(*args, **kwargs):
            calls.append((kwargs, LT.active_gemm_backends()))
            if len(calls) == 2:
                raise Stop()
            return {}, None

        runner = mock.Mock(_graph=object(), lt_report=None)
        args = mock.Mock(scene=12, seed=47, repeats=1, bootstrap_resamples=10, batch_size=8)
        seeds = list(range(47, 55))
        with (mock.patch.object(P, 'model_device', return_value=torch.device('cpu')),
              mock.patch.object(B, 'batch_inputs', return_value=(None, None, None, seeds)),
              mock.patch.object(B, 'get_runner', return_value=runner),
              mock.patch.object(B, 'apply_l2_policy'),
              mock.patch.object(P, 'batch_round_inputs', return_value={}),
              mock.patch.object(CG, 'available', return_value=True),
              mock.patch.object(P, 'make_stage_fns', side_effect=fake_make_stage_fns)):
            with self.assertRaises(Stop):
                P.profile_round_stages(args, None, R8_CANDIDATE)
        (eager, eager_backends), (timed, timed_backends) = calls
        self.assertNotIn('lt_gelu_epilogue', eager)  # the eager FLOP pass stays unfused (torch GEMMs)
        self.assertTrue(timed['lt_gelu_epilogue'])
        self.assertEqual((timed['attn_impl'], timed['lt_nocopy'], timed['wide_chunk_roots']),
                         ('triton_split', True, 4))
        self.assertEqual(timed_backends, CUT)
        self.assertEqual(eager_backends, CUT)

    def test_make_stage_fns_checks_the_option(self):
        with self.assertRaisesRegex(ValueError, "lt_gelu_epilogue=True needs gemm_impl='cublaslt'"):
            P.make_stage_fns(None, 'late', False, True, torch.device('cpu'), lt_gelu_epilogue=True)


# --------------------------------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------------------------------

GPU_ROWS = (30, 420, 1680, 3360)
GPU_N = 2048
GPU_K = 192


@unittest.skipUnless(GPU_TESTS, 'needs CUDA and LEWM_CANDIDATE_TESTS=1')
class CutGeluCudaTest(unittest.TestCase):
    """T10 on CUDA: exactness of every CUTLASS GELU kernel, the gate on real inputs, compile + graph capture, R = 8."""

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
        cls.model = M.load_model('cuda')

    @classmethod
    def tearDownClass(cls):
        LT.clear_choices()

    def setUp(self):
        if not self.available:
            self.fail(f'the CUTLASS extension is unavailable: {CG.unavailable_reason()}')

    def up_projection(self, rows, seed):
        """(x, w, bias) of the real FeedForward up-projection: block 0's LayerNorm on random rows, its Linear."""
        ff = self.model.predictor.transformer.layers[0].mlp.net
        norm = ff[0]
        first = ff[1]
        gen = torch.Generator(device=self.device).manual_seed(seed)
        raw = torch.randn(rows, GPU_K, device=self.device, generator=gen) * 2.0
        x = F.layer_norm(raw, norm.normalized_shape, norm.weight, norm.bias, norm.eps)
        return x.contiguous(), first.weight.detach().contiguous(), first.bias.detach().contiguous()

    def test_extension(self):
        extension = CG.load_extension()
        self.assertEqual(extension.gelu_functor, CG.GELU_FUNCTOR)
        self.assertEqual(extension.gelu_candidate_count(), len(CG.GELU_KERNEL_TABLE))
        print(f'\n[t10] CUTLASS {CG.cutlass_version()}: {len(CG.GELU_KERNEL_TABLE)} GELU-epilogue kernels', flush=True)
        for row in extension.gelu_candidates():
            print(f"  {row['index']:2d} tile {row['tile']} warp {row['warp']} stages {row['stages']} split_k "
                  f"{row['split_k']} threads {row['threads']} smem {row['smem_bytes']} B", flush=True)
            self.assertEqual(row['split_k'], 1)
            self.assertLessEqual(row['smem_bytes'], 99 * 1024)
        x = torch.randn(4, GPU_K, device=self.device)
        w = torch.randn(GPU_N, GPU_K, device=self.device)
        with self.assertRaises((ValueError, RuntimeError)):
            CG.cutlass_linear(x, w, None, 0, CG.EPILOGUE_GELU_BIAS)
        with self.assertRaises(RuntimeError):
            CG.cutlass_linear(x, w, torch.zeros(GPU_N, device=self.device), len(CG.GELU_KERNEL_TABLE),
                              CG.EPILOGUE_GELU_BIAS)

    @torch.inference_mode()
    def test_every_gelu_kernel_matches_the_exact_gelu(self):
        print(f'\n[t10] CUTLASS GELU kernel vs F.gelu(F.linear(x, w, b)), N={GPU_N}, K={GPU_K} (max abs error; '
              f'gate threshold {LT.GELU_EXACT_TOL:.0e})', flush=True)
        worst = 0.0
        for rows in GPU_ROWS:
            shape = LT.GemmShape(rows, GPU_N, GPU_K, True, True)
            x, w, bias = self.up_projection(rows, seed=rows)
            reference = F.gelu(F.linear(x, w, bias))
            probe_x, probe_w, probe_bias = LT.gelu_probe_problem(shape, self.device)
            probe_reference = F.gelu(F.linear(probe_x, probe_w, probe_bias))
            probe_tanh = F.gelu(F.linear(probe_x, probe_w, probe_bias), approximate='tanh')
            rx, rw, rbias = LT.random_problem(LT.bias_twin(shape), self.device, seed=rows + 1)
            random_reference = F.gelu(F.linear(rx, rw, rbias))
            random_tolerance = LT.tolerance_of(random_reference)
            texts = []
            for kernel in range(len(CG.GELU_KERNEL_TABLE)):
                model_errors = []
                for x_in in (x,) + row_strided_views(x):
                    out = CG.cutlass_linear(x_in, w, bias, kernel, CG.EPILOGUE_GELU_BIAS)
                    model_errors.append(float((out - reference).abs().max()))
                probe_out = CG.cutlass_linear(probe_x, probe_w, probe_bias, kernel, CG.EPILOGUE_GELU_BIAS)
                probe_error = float((probe_out - probe_reference).abs().max())
                vs_tanh = float((probe_out - probe_tanh).abs().max())
                random_out = CG.cutlass_linear(rx, rw, rbias, kernel, CG.EPILOGUE_GELU_BIAS)
                random_error = float((random_out - random_reference).abs().max())
                model_error = max(model_errors)
                worst = max(worst, model_error, probe_error)
                texts.append(f'{kernel}: model {model_error:.2e} probe {probe_error:.2e} (vs tanh {vs_tanh:.1e})')
                self.assertLessEqual(model_error, LT.GELU_EXACT_TOL, f'M={rows} kernel {kernel} (model inputs)')
                self.assertLessEqual(probe_error, LT.GELU_EXACT_TOL, f'M={rows} kernel {kernel} (probe)')
                self.assertLessEqual(random_error, random_tolerance, f'M={rows} kernel {kernel} (random problem)')
            print(f'  M={rows}: ' + '; '.join(texts), flush=True)
        torch.cuda.synchronize()
        print(f'[t10] worst max abs error {worst:.3e} (threshold {LT.GELU_EXACT_TOL:.0e})', flush=True)

    def test_gate_on_real_model_inputs(self):
        runner = WholeSearchCUDAGraph(self.model, layout='late', **B.RUNNER_OPTIONS[R8_CANDIDATE])
        plan = O.tree_plan('late', self.device, batch_size=1)
        tables = FR.get_conditioning_tables(self.model, plan)
        samples = runner._gelu_samples(self.device, plan, tables)
        self.assertTrue(samples)
        with LT.using_gemm_backends(CUT):
            gate = LT.gelu_gate(samples, device=self.device)
        cut = gate['cutlass']
        print(f"\n[t10] gate on real inputs: cuBLASLt exact={gate['exact']} probe {gate['probe_max_abs']:.3e} "
              f"({gate['reason']}); CUTLASS exact={cut['exact']} probe {cut['probe_max_abs']:.3e} model "
              f"{cut['max_abs']:.3e} max rel {cut['max_rel']:.3e}", flush=True)
        for row in cut['shapes']:
            print(f"  {row['shape']}: CUTLASS probe {row['probe_max_abs']:.3e}, model {row['model_max_abs']:.3e}, "
                  f"exact {row['exact_count']}/{row['candidate_count']}", flush=True)
        self.assertTrue(cut['exact'], cut['reason'])
        for row in cut['shapes']:
            self.assertEqual(row['exact_count'], len(CG.GELU_KERNEL_TABLE), row['shape'])

    def test_compile_and_graph_capture(self):
        rows = 1680
        shape = LT.GemmShape(rows, GPU_N, GPU_K, True, True)
        _, w, bias = self.up_projection(rows, seed=5)
        gen = torch.Generator(device=self.device).manual_seed(6)
        try:
            for kernel in (0, len(CG.GELU_KERNEL_TABLE) - 1):
                with self.subTest(kernel=kernel), torch.inference_mode():
                    torch._dynamo.reset()

                    def direct(x):
                        return CG.cutlass_linear(x, w, bias, kernel, CG.EPILOGUE_GELU_BIAS) * 2.0

                    def through_linear_gelu(x):
                        return LT.linear_gelu(x, w, bias) * 2.0

                    with LT.using_gemm_backends(CUT):
                        LT.set_choice(self.device, shape, LT.cutlass_choice_index(kernel))
                        for fn in (direct, through_linear_gelu):
                            compiled = torch.compile(fn, dynamic=False)
                            static_x = torch.randn(rows, GPU_K, device=self.device, generator=gen)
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
                                new_x = torch.randn(rows, GPU_K, device=self.device, generator=gen)
                                static_x.copy_(new_x)
                                graph.replay()
                                torch.cuda.synchronize()
                                reference = F.gelu(F.linear(new_x, w, bias)) * 2.0
                                diff = float((out - reference).abs().max())
                                self.assertLessEqual(diff, 2.0 * LT.GELU_EXACT_TOL, fn.__name__)
                            del graph
        finally:
            torch._dynamo.reset()
            LT.clear_choices()

    def test_cutgelu_runner_at_r8(self):
        r = 8
        _, pixels, goals, seeds = B.batch_inputs(12, 47, r)
        with (torch._dynamo.config.patch(recompile_limit=B.BATCH_SWEEP_RECOMPILE_LIMIT),
              mock.patch.dict(B._RUNNER_CACHE, {})):
            base_runner = B.get_batch_runner(self.model, R8_BASE, r)
            base_out = base_runner.request(pixels, goals, seeds)
            runner = B.get_batch_runner(self.model, R8_CANDIDATE, r)
            out = runner.request(pixels, goals, seeds)
            base_again = base_runner.request(pixels, goals, seeds)
        report = runner.lt_report
        self.assertEqual(report['gemm_backends'], ['cublaslt', 'cutlass'])
        self.assertIsNone(report['cutlass_unavailable'])
        gate = report['gelu_gate']
        print(f"\n[t10] gate: cuBLASLt exact={gate['exact']}; CUTLASS {gate.get('cutlass')}", flush=True)
        gelu_total = 0
        gelu_cutlass = 0
        for name, item in report['chosen'].items():
            if not name.endswith('_gelu'):
                continue
            gelu_total += 1
            if item['backend'] == 'cutlass':
                gelu_cutlass += 1
            print(f"[t10] {name}: {item['index']} ({item['backend']}), {item['chosen_us']:.2f} us (unfused path "
                  f"{item['default_us']:.2f} us), cuBLASLt refused {item.get('refused')}, CUTLASS refused "
                  f"{item.get('cutlass_refused')}", flush=True)
        print(f'[t10] {gelu_cutlass} of {gelu_total} GELU shapes chose a CUTLASS exact-GELU kernel; per round: base '
              f"{base_runner.lt_report['weighted']['chosen_us']:.1f} us, cutgelu {report['weighted']['chosen_us']:.1f} "
              f'us', flush=True)
        self.assertGreater(gelu_total, 0)
        for key in CP.OUTPUT_KEYS:
            self.assertTrue(torch.equal(base_out[key], base_again[key]), key)
        self.assertEqual(tuple(out['actions'].shape), (r, M.HORIZON, M.ACTION_DIM))
        self.assertTrue(bool(torch.isfinite(out['actions']).all()))
        flips = []
        for root in range(r):
            diff = float((out['actions'][root] - base_out['actions'][root]).abs().max())
            cost_diff = float((out['cost'][root] - base_out['cost'][root]).abs().max())
            print(f'[t10] R={r} root {root}: actions max abs diff {diff:.3e}, cost {cost_diff:.3e}', flush=True)
            if diff > 1e-5:
                flips.append(root)
        if flips:
            print(f'[t10] FLIPS: roots {flips} differ by more than 1e-5 ({R8_CANDIDATE} vs {R8_BASE}; FP32 summation '
                  f'order of the CUTLASS kernels)', flush=True)
        else:
            print(f'[t10] all {r} roots within 1e-5', flush=True)
        # A flip is reported, not failed; most roots flipping would mean a wrong kernel, not a summation-order flip.
        self.assertLessEqual(len(flips), r // 2, f'flipped roots {flips}')


if __name__ == '__main__':
    unittest.main()
