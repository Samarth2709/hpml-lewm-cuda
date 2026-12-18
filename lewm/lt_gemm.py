"""Per-shape GEMM autotuning for the predictor's strict-FP32 Linear layers (I08).

F.linear takes cuBLAS's single heuristic choice per shape. For the skinny FP32 GEMMs of the rollout
(M = 30 to 480 rows) another cuBLASLt algorithm is often faster. This module lists candidate
algorithms per shape, checks each against F.linear, times them inside CUDA graphs and keeps the
fastest. The rollout then calls the custom op lewm::lt_linear with that choice. Only
CUBLAS_COMPUTE_32F is used, and check_strict_fp32 refuses to run while TF32 is allowed.

Main pieces:
  lt_linear / linear     custom op and the rollout's entry point (F.linear when not tuned or not CUDA)
  lt_autotune            check and time every candidate of one shape; tune_shapes runs a list of them
  exhaustive_autotune    search hand-built cuBLASLt configurations, not just the heuristic's 7-8 (I18, I19)
  gelu_gate              refuses a fused bias + GELU epilogue unless it matches exact erf GELU (I14, T10)
  lt_linear_rows         reads row-strided inputs in place instead of copying them (I17)
  lt_linear_partials     K-slice partial products as one strided-batched GEMM; the sum is fused into
                         the consumer, which removes the split-K reduce kernel (I26)
  choice table           a JSON file of chosen algorithms, so every process uses the same choices (T08);
                         read from $LEWM_LT_CHOICES, merged with `python lt_gemm.py merge-choices`
  tune modes             'burst' (default) or 'sustained' timing at the power cap (T07)
  GEMM backends          optional CUTLASS SIMT candidates next to cuBLASLt (T09, I41)

Choices are keyed by shape_key (device, shape, tune mode, backend set, search mode), so runners with
different settings in one process never share a choice. The choice is fixed at trace time, so a
runner holds its modes while it tunes, traces and captures.
"""
import argparse
import collections
import contextlib
import copy
import datetime
import functools
import json
import math
import os
import re
import statistics
import tempfile
import time
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

import cutlass_gemm as CG
import persistent_prefix as PP

GEMM_IMPLS = ('torch', 'cublaslt')

# T09: GEMM backends (the candidates a shape is tuned with). 'cublaslt' is always there.
GEMM_BACKENDS = ('cublaslt', 'cutlass')
DEFAULT_GEMM_BACKENDS = ('cublaslt',)
CUTLASS_OFFSET = 1000     # choice index >= CUTLASS_OFFSET: CUTLASS kernel (index - CUTLASS_OFFSET)

# Build settings. The source is plain C++ (host compiler), so no nvcc flags; no fast-math flags.
SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csrc', 'lt_linear.cpp')
EXTENSION_NAME = 'lewm_lt_linear'
CXX_FLAGS = ('-O3',)
FORBIDDEN_FLAGS = ('-ffast-math', '-Ofast', '--use_fast_math', '-use_fast_math')

WORKSPACE_BYTES = 32 * 1024 * 1024
TORCH_DEFAULT = -1        # choice value: F.linear (default cuBLAS) was fastest
MIN_GAIN = 0.01           # a cuBLASLt algorithm must be at least 1% faster than F.linear to be chosen
TOLERANCE = 1e-4          # candidate check: max |lt - F.linear| <= TOLERANCE * max(1, max |F.linear|)
GRAPH_CALLS = 20          # GEMM calls captured in one timing CUDA graph
DEFAULT_REPEATS = 30      # timed graph replays per candidate (median)
DEFAULT_WARMUPS = 5       # untimed graph replays per candidate
REPORT_DIR_ENV = 'LEWM_LT_REPORT_DIR'

# T07: tune modes. 'burst' = the original short isolated timing; 'sustained' = timing at the power cap.
TUNE_MODES = ('burst', 'sustained')
DEFAULT_TUNE_MODE = 'burst'
HEAT_SECONDS = 0.3              # heater run before the sustained timing of a shape
BETWEEN_ROUNDS_SECONDS = 0.05   # heater run between two sustained rounds
SUSTAINED_ROUNDS = 7            # round-robin rounds over the candidates (median per candidate)
SUSTAINED_GRAPH_US = 5000.0     # one sustained timing graph replay lasts about this long (5 ms)
SUSTAINED_MAX_CALLS = 10000     # only a guard against a broken burst estimate (real shapes need far fewer)
HEATER_SIZE = 2048              # heater GEMM: [2048, 2048] @ [2048, 2048] in FP32
HEATER_GEMMS = 8                # heater GEMMs per heater graph replay (a few ms)

# T08: the persisted choice table.
CHOICES_ENV = 'LEWM_LT_CHOICES'          # the table file to read (the committed lewm/assets/lt_choices_l4.json)
CHOICES_OUT_ENV = 'LEWM_LT_CHOICES_OUT'  # tune_shapes writes the merged table here after every call
CHOICE_TABLE_FORMAT = 1
VERSION_KEYS = ('cublaslt_version', 'cuda_runtime', 'driver', 'device_name', 'torch')
OPTIONAL_VERSION_KEYS = ('driver',)      # compared only when both sides know it
CHOICE_FIELDS = ('index', 'candidate', 'chosen_us', 'default_us', 'source')

# I18 exhaustive search.
SEARCHES = ('heuristic', 'exhaustive', 'exhaustive_wide')
EXHAUSTIVE_SEARCHES = ('exhaustive', 'exhaustive_wide')
EXHAUSTIVE_MAX_CANDIDATES = 400   # candidates per shape (heuristic ones included; never fewer than the heuristic's)
EXHAUSTIVE_MAX_CHECKS = 20000     # cublasLtMatmulAlgoCheck calls per list at most (csrc MAX_CHECKS)
EXHAUSTIVE_FIRST_REPEATS = 20     # first pass: timed graph replays per candidate
EXHAUSTIVE_FIRST_WARMUPS = 2
EXHAUSTIVE_TOP = 5                # finalists re-checked on a second problem and re-timed
EXHAUSTIVE_FINAL_REPEATS = 100    # final pass: timed graph replays per finalist and for F.linear
EXHAUSTIVE_FINAL_WARMUPS = 10
EXHAUSTIVE_EMPTY_CACHE_EVERY = 50  # first pass: free the deleted timing graphs' memory pools this often
EXHAUSTIVE_CACHE_NAME = 'lt_exhaustive_cache.json'
EXHAUSTIVE_CACHE_VERSION = 1
# I19 'exhaustive_wide': a wider list, ids taking turns by added configuration, for the shapes with M <= WIDE_MAX_ROWS.
WIDE_MAX_ROWS = 60
WIDE_MAX_CANDIDATES = 1500
WIDE_MAX_CHECKS = 60000
CONFIG_FIELDS = ('algo_id', 'tile', 'stages', 'splitk', 'reduction', 'swizzle', 'custom')
# I26 strided-batched K-slice partials (fast_rollout splitk_fuse='lt').
PARTIALS_SPLITS = (2, 4, 8, 16)   # split counts tried per shape (those that divide K into 16-byte slices)
PARTIALS_MAX_CANDIDATES = 200     # candidates per (shape, S) list: heuristic + hand-built, split-K 1 only
PARTIALS_MAX_CHECKS = 20000       # cublasLtMatmulAlgoCheck calls per list at most
PARTIALS_FIRST_SECONDS = 180.0    # time cap of one shape's first pass (all split counts together)

# gelu=True: the bias + GELU epilogue (I14; needs has_bias). Shapes without it compare equal to 4-tuples.
GemmShape = collections.namedtuple('GemmShape', ['m', 'n', 'k', 'has_bias', 'gelu'], defaults=(False,))

# Epilogue modes of the extension (csrc/lt_linear.cpp). EPILOGUE_AUTO: from the bias (BIAS or NONE).
EPILOGUE_AUTO = -1
EPILOGUE_NONE = 0
EPILOGUE_BIAS = 1
EPILOGUE_GELU_BIAS = 2

# I14 exactness gate of the GELU epilogue.
GELU_EXACT_TOL = 1e-5     # max abs error vs F.gelu(F.linear(...)) (exact erf GELU) that still counts as exact
GELU_PROBE_RANGE = 8.0    # the probe's pre-activations cover [-8, 8] (where erf and tanh GELU differ most)
GELU_REL_FLOOR = 1e-3     # relative errors divide by max(|reference|, GELU_REL_FLOOR)

# The GEMMs that go through `linear` in one CEM round of config optimized_tree_cuda_cond_enc_merge
# (layout 'late', R = 1), as (M, N, K, has_bias): calls per round. M = rows, K = input width,
# N = output width. 131 calls in total (test_lewm.LtGemmTest checks it). The action encoder's two
# GEMMs stay native. input_proj, cond_proj and output_proj are nn.Identity, so they have no GEMM.
ROUND_SHAPES = {
    GemmShape(30, 3072, 192, False): 12,   # to_qkv, prefix depths 0-1 (30 rows)
    GemmShape(30, 192, 1024, True): 12,    # to_out
    GemmShape(30, 2048, 192, True): 14,    # MLP first layer (12) + pred_proj first layer (2)
    GemmShape(30, 192, 2048, True): 14,    # MLP second layer (12) + pred_proj second layer (2)
    GemmShape(60, 3072, 192, False): 6,    # to_qkv, prefix depth 2 (60 rows)
    GemmShape(60, 192, 1024, True): 7,     # to_out, depth 2 (6) + depth 3 last block (1)
    GemmShape(60, 2048, 192, True): 9,     # MLP (6 + 1) + pred_proj (2)
    GemmShape(60, 192, 2048, True): 9,
    GemmShape(180, 3072, 192, False): 6,   # depth 3 window step: 60 rows x 3 positions
    GemmShape(180, 192, 1024, True): 5,
    GemmShape(180, 2048, 192, True): 5,
    GemmShape(180, 192, 2048, True): 5,
    GemmShape(300, 192, 1024, True): 1,    # depth 4 last block (children only)
    GemmShape(300, 2048, 192, True): 2,    # MLP (1) + pred_proj (1)
    GemmShape(300, 192, 2048, True): 2,
    GemmShape(420, 3072, 192, False): 6,   # depth 4 merged shared window: 60 x 2 parents + 300 children
    GemmShape(420, 192, 1024, True): 5,
    GemmShape(420, 2048, 192, True): 5,
    GemmShape(420, 192, 2048, True): 5,
    GemmShape(480, 6912, 192, True): 1,    # hoisted adaLN of all 6 layers (480 unique action blocks)
}

_EXTENSION = None
_WORKSPACES = {}   # device index -> uint8 workspace tensor (kept alive for the whole process)
# shape_key (device, M, N, K, has_bias, gelu, tune mode[, backends][, search]) -> algorithm index, or TORCH_DEFAULT
_CHOICES = {}
_ENTRIES = {}      # same key -> lt_autotune / gelu_autotune report entry
_TUNE_MODE = DEFAULT_TUNE_MODE  # T07: the active tune mode (using_tune_mode)
_GEMM_BACKENDS = DEFAULT_GEMM_BACKENDS  # T09: the active backend set (using_gemm_backends)
_GELU_GATES = {}   # device index -> the last gelu_gate result (I14)
_RECORDING = None  # a list while `recording()` is active, else None
_GELU_SAMPLES = None  # a dict while `gelu_sampling()` is active, else None
_TABLE = None         # T08: the active choice table once loaded (a choice-table dict), else None
_TABLE_PATHS = None   # T08: the files the active table is read from ([]: start empty); None: no table
_TABLE_ENV_READ = False  # T08: _TABLE_PATHS is decided (from the environment, or by use_choice_table)
_SEARCH = 'heuristic'  # the active search mode (I18), set by `search_mode`
_PARTIALS = {}     # partials_key -> {splits, index, chosen[, entry]} (I26)


def check_gemm_impl(gemm_impl):
    if gemm_impl not in GEMM_IMPLS:
        raise ValueError(f'gemm_impl must be one of {GEMM_IMPLS}, got {gemm_impl!r}')


def check_strict_fp32():
    """Refuse to tune or run cuBLASLt GEMMs while TF32 matmuls are allowed."""
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError('lt_gemm: torch.backends.cuda.matmul.allow_tf32 is True; the project is strict '
                           'FP32 (set it to False)')


def check_eval_mode(module):
    # The functional versions skip Dropout and use BatchNorm running statistics: eval mode only.
    if module.training:
        raise ValueError(f'lt_gemm: {type(module).__name__} must be in eval mode')


# --------------------------------------------------------------------------------------------------
# Extension (lazy JIT build)
# --------------------------------------------------------------------------------------------------

def check_build_flags(flags):
    for flag in flags:
        if flag in FORBIDDEN_FLAGS:
            raise ValueError(f'lt_gemm: {flag} breaks strict FP32')


def build_directory():
    """Build directory in ~/.cache (not the repository), one per torch version."""
    version = torch.__version__.replace('+', '_')
    return os.path.join(os.path.expanduser('~'), '.cache', 'lewm_lt_linear', f'torch-{version}')


def link_flags(cuda_home):
    """Linker flags for cuBLASLt: the toolkit's libcublasLt.so, or else the pip wheel's .so.12."""
    toolkit_lib = os.path.join(cuda_home or '', 'lib64')
    if os.path.exists(os.path.join(toolkit_lib, 'libcublasLt.so')):
        return ['-L' + toolkit_lib, '-lcublasLt']
    try:
        import nvidia.cublas
        wheel_lib = os.path.join(list(nvidia.cublas.__path__)[0], 'lib')
    except (ImportError, IndexError):
        wheel_lib = None
    if wheel_lib and os.path.exists(os.path.join(wheel_lib, 'libcublasLt.so.12')):
        return ['-L' + wheel_lib, '-l:libcublasLt.so.12']
    return ['-lcublasLt']


def load_extension():
    """Build (first call only, under a minute) and load the cuBLASLt extension."""
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    if not torch.cuda.is_available():
        raise RuntimeError('lewm::lt_linear needs CUDA')
    check_build_flags(CXX_FLAGS)
    PP.prepare_build_environment()  # CUDA_HOME and ninja, like the persistent prefix kernel
    from torch.utils import cpp_extension
    # cpp_extension reads CUDA_HOME once, when it is first imported (possibly before this call).
    if cpp_extension.CUDA_HOME is None and os.path.isdir(PP.DEFAULT_CUDA_HOME):
        cpp_extension.CUDA_HOME = PP.DEFAULT_CUDA_HOME
    directory = build_directory()
    os.makedirs(directory, exist_ok=True)
    extension = cpp_extension.load(name=EXTENSION_NAME, sources=[SOURCE], extra_cflags=list(CXX_FLAGS),
                                   extra_ldflags=link_flags(cpp_extension.CUDA_HOME), with_cuda=True,
                                   build_directory=directory, verbose=True)
    if extension.compute_type != 'CUBLAS_COMPUTE_32F':
        raise RuntimeError(f'lt_gemm: the extension uses {extension.compute_type}, expected CUBLAS_COMPUTE_32F')
    _EXTENSION = extension
    return _EXTENSION


def device_index(device):
    """CUDA device index of a device (None or no index: the current device)."""
    if device is None:
        return torch.cuda.current_device()
    device = torch.device(device)
    if device.index is None:
        return torch.cuda.current_device()
    return device.index


def ensure_workspace(device=None):
    """Allocate and register the persistent workspace of `device` once. Call it eagerly (not in capture)."""
    index = device_index(device)
    if index in _WORKSPACES:
        return _WORKSPACES[index]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('lt_gemm: the workspace must be allocated before CUDA graph capture')
    extension = load_extension()
    workspace = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=f'cuda:{index}')
    extension.set_workspace(index, workspace)
    _WORKSPACES[index] = workspace
    return workspace


def new_workspace(device=None):
    """A new WORKSPACE_BYTES uint8 buffer on `device` (not registered). Call it eagerly (not in capture)."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('lt_gemm: a workspace must be allocated before CUDA graph capture')
    index = device_index(device)
    return torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=f'cuda:{index}')


@contextlib.contextmanager
def private_workspace(device=None, workspace=None, cutlass_workspace=None):
    """Make every lt_linear call inside the block use a private cuBLASLt workspace (T06).

    The extension keeps one workspace pointer per device, read on the host, so a CUDA graph captured
    inside the block bakes in the private pointer. Two graphs captured with different workspaces can
    then replay at the same time on two streams without sharing scratch memory.
    workspace: a buffer from new_workspace (None allocates one). cutlass_workspace: an optional CUTLASS
    split-K workspace swapped in the same way. Yields the buffer; the caller keeps it alive while its
    graphs exist. On exit the default workspace is registered again. Enter the block outside capture.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('lt_gemm.private_workspace must be entered outside CUDA graph capture')
    index = device_index(device)
    default = ensure_workspace(index)
    extension = load_extension()
    if workspace is None:
        workspace = new_workspace(index)
    cutlass_context = contextlib.nullcontext()
    if cutlass_workspace is not None:
        cutlass_context = CG.private_workspace(index, cutlass_workspace)
    extension.set_workspace(index, workspace)
    try:
        with cutlass_context:
            yield workspace
    finally:
        extension.set_workspace(index, default)


def check_tune_mode(mode):
    if mode not in TUNE_MODES:
        raise ValueError(f'tune_mode must be one of {TUNE_MODES}, got {mode!r}')


def active_tune_mode():
    """T07: the tune mode whose choices `linear` and `linear_gelu` use now ('burst' outside using_tune_mode)."""
    return _TUNE_MODE


def resolve_tune_mode(mode):
    """mode itself (checked), or the active tune mode when mode is None."""
    if mode is None:
        return _TUNE_MODE
    check_tune_mode(mode)
    return mode


@contextlib.contextmanager
def using_tune_mode(mode):
    """Make `mode` the active tune mode inside the block (T07); the previous mode comes back on exit.

    `linear`, `linear_gelu`, choice_for and set_choice read the choices of the active mode. A runner
    holds it while it tunes, traces, warms up and captures.
    """
    global _TUNE_MODE
    check_tune_mode(mode)
    previous = _TUNE_MODE
    _TUNE_MODE = mode
    try:
        yield mode
    finally:
        _TUNE_MODE = previous


def check_gemm_backends(backends):
    """T09: the backend set as a tuple in GEMM_BACKENDS order. It must hold 'cublaslt' and only known backends."""
    if isinstance(backends, str):
        raise ValueError(f'gemm_backends must be a tuple of backend names, got the string {backends!r}')
    names = list(backends)
    for name in names:
        if name not in GEMM_BACKENDS:
            raise ValueError(f'gemm_backends: unknown backend {name!r} (known: {GEMM_BACKENDS})')
    if len(set(names)) != len(names):
        raise ValueError(f'gemm_backends: repeated backend in {tuple(names)}')
    if 'cublaslt' not in names:
        raise ValueError(f"gemm_backends must include 'cublaslt', got {tuple(names)}")
    ordered = []
    for name in GEMM_BACKENDS:
        if name in names:
            ordered.append(name)
    return tuple(ordered)


def gemm_backends_tag(backends):
    """'cublaslt' or 'cublaslt+cutlass': the backend set as one string (cache and choice table keys)."""
    return '+'.join(backends)


def active_gemm_backends():
    """T09: the backend set whose choices `linear` uses now (DEFAULT_GEMM_BACKENDS outside using_gemm_backends)."""
    return _GEMM_BACKENDS


def resolve_gemm_backends_arg(backends):
    """backends itself (checked), or the active backend set when backends is None."""
    if backends is None:
        return _GEMM_BACKENDS
    return check_gemm_backends(backends)


@contextlib.contextmanager
def using_gemm_backends(backends):
    """Make `backends` the active backend set inside the block (T09); the previous set comes back on exit.

    Tuning times the candidates of the active set, and `linear` / choice_for read the choices made
    with it. A runner holds it around its whole build, like using_tune_mode.
    """
    global _GEMM_BACKENDS
    backends = check_gemm_backends(backends)
    previous = _GEMM_BACKENDS
    _GEMM_BACKENDS = backends
    try:
        yield backends
    finally:
        _GEMM_BACKENDS = previous


def resolve_gemm_backends(backends):
    """The backend set a runner really uses: `backends` without 'cutlass' when the CUTLASS extension is unavailable
    (cutlass_gemm.available() builds it at the first call; a warning says why it is not)."""
    backends = check_gemm_backends(backends)
    if 'cutlass' not in backends:
        return backends
    if CG.available():
        return backends
    print(f'[lt_gemm] WARNING: gemm_backends {backends} without cutlass ({CG.unavailable_reason()}); only the '
          f'cuBLASLt candidates are tuned', flush=True)
    kept = []
    for name in backends:
        if name != 'cutlass':
            kept.append(name)
    return tuple(kept)


def is_cutlass_index(index):
    """True when a choice index means a CUTLASS kernel (index >= CUTLASS_OFFSET)."""
    return int(index) >= CUTLASS_OFFSET


def cutlass_choice_index(kernel_index):
    """The choice index of CUTLASS kernel `kernel_index`."""
    return CUTLASS_OFFSET + int(kernel_index)


def choice_backend(index):
    """The backend of a choice index: 'torch' (TORCH_DEFAULT), 'cublaslt' or 'cutlass'."""
    index = int(index)
    if index == TORCH_DEFAULT:
        return 'torch'
    if is_cutlass_index(index):
        return 'cutlass'
    return 'cublaslt'


def shape_key(device, shape, mode=None, backends=None, search=None):
    """Cache key of a shape's choice and entry: (device index, M, N, K, has_bias, gelu, tune mode, ...).

    None for mode, backends or search means the active one. A non-default backend set adds its tag and
    an exhaustive search mode adds its name at the end, so choices made under different settings never
    serve each other. Default keys stay 7 elements long.
    """
    shape = GemmShape(*shape)
    mode = resolve_tune_mode(mode)
    key = (device_index(device), int(shape.m), int(shape.n), int(shape.k), bool(shape.has_bias), bool(shape.gelu),
           mode)
    backends = resolve_gemm_backends_arg(backends)
    if backends != DEFAULT_GEMM_BACKENDS:
        key = key + (gemm_backends_tag(backends),)
    search = resolve_search(search)
    if search != 'heuristic':
        key = key + (search,)
    return key


def epilogue_of(shape):
    """The extension's epilogue mode of a GemmShape: GELU_BIAS, BIAS or NONE."""
    shape = GemmShape(*shape)
    if shape.gelu:
        if not shape.has_bias:
            raise ValueError(f'lt_gemm: a GELU-epilogue shape needs a bias: {shape}')
        return EPILOGUE_GELU_BIAS
    if shape.has_bias:
        return EPILOGUE_BIAS
    return EPILOGUE_NONE


def bias_twin(shape):
    """The same GEMM without the GELU epilogue (the fallback path of a GELU shape)."""
    shape = GemmShape(*shape)
    return GemmShape(shape.m, shape.n, shape.k, shape.has_bias, False)


def candidates(shape, device=None):
    """Descriptions (dicts) of the heuristic's algorithms for `shape` (and its epilogue); their order is the
    index order."""
    ensure_workspace(device)
    extension = load_extension()
    m = int(shape.m)
    n = int(shape.n)
    k = int(shape.k)
    epilogue = epilogue_of(shape)
    return extension.lt_candidates(m, n, k, epilogue, device_index(device))


# --------------------------------------------------------------------------------------------------
# Custom op
# --------------------------------------------------------------------------------------------------

@torch.library.custom_op('lewm::lt_linear', mutates_args=())
def lt_linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], algo_index: int,
              epilogue: int = -1) -> torch.Tensor:
    """y [M, N] = x [M, K] @ weight [N, K]^T (+ bias [N]) with cuBLASLt algorithm `algo_index`.

    epilogue: EPILOGUE_AUTO (bias epilogue if there is a bias) or EPILOGUE_GELU_BIAS
    (y = GELU(x @ w^T + bias), needs a bias). The (shape, epilogue) must already be in the extension's
    table. algo_index and epilogue are Python ints, so they are constants under torch.compile.
    """
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::lt_linear runs on CUDA only, got {x.device}')
    extension = load_extension()
    if bias is None:
        bias_arg = x.new_empty(0)
    else:
        bias_arg = bias.contiguous()
    return extension.lt_linear(x.contiguous(), weight.contiguous(), bias_arg, algo_index, epilogue)


@lt_linear.register_fake
def _lt_linear_fake(x, weight, bias, algo_index, epilogue=-1):
    return x.new_empty((x.shape[0], weight.shape[0]))


def row_strided_ok(x):
    """True when a 2-D FP32 x can be read in place by lt_linear_rows: contiguous inner dimension, row stride >= K
    and a multiple of 4 elements (16 bytes). The data pointer alignment is checked by the extension."""
    if x.dim() != 2 or x.dtype != torch.float32:
        return False
    rows, width = x.shape
    if rows == 1:
        return x.stride(1) == 1 or width == 1
    if x.stride(1) != 1:
        return False
    return x.stride(0) >= width and x.stride(0) % 4 == 0


@torch.library.custom_op('lewm::lt_linear_rows', mutates_args=())
def lt_linear_rows(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], algo_index: int,
                   epilogue: int = -1) -> torch.Tensor:
    """lt_linear for a row-strided x [M, K] (I17): reads with leading dimension x.stride(0), no copy.

    Falls back to a contiguous copy inside the extension when the row stride or the pointer is not
    16-byte aligned. Same table, algorithm index, epilogue and result as lt_linear.
    """
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::lt_linear_rows runs on CUDA only, got {x.device}')
    extension = load_extension()
    if bias is None:
        bias_arg = x.new_empty(0)
    else:
        bias_arg = bias.contiguous()
    if not row_strided_ok(x):
        x = x.contiguous()
    return extension.lt_linear_rows(x, weight.contiguous(), bias_arg, algo_index, epilogue)


@lt_linear_rows.register_fake
def _lt_linear_rows_fake(x, weight, bias, algo_index, epilogue=-1):
    return x.new_empty((x.shape[0], weight.shape[0]))


@torch.library.custom_op('lewm::lt_linear_partials', mutates_args=())
def lt_linear_partials(x: torch.Tensor, weight: torch.Tensor, splits: int, algo_index: int) -> torch.Tensor:
    """out [S, M, N] with out[s] = x[:, s*k:(s+1)*k] @ weight[:, s*k:(s+1)*k]^T, k = K / S (I26).

    One strided-batched cuBLASLt GEMM (no bias, no reduction) with candidate `algo_index` of
    partials_candidates(shape, splits). x may be row-strided.
    """
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::lt_linear_partials runs on CUDA only, got {x.device}')
    extension = load_extension()
    if not row_strided_ok(x):
        x = x.contiguous()
    return extension.lt_linear_partials(x, weight.contiguous(), splits, algo_index)


@lt_linear_partials.register_fake
def _lt_linear_partials_fake(x, weight, splits, algo_index):
    return x.new_empty((splits, x.shape[0], weight.shape[0]))


def lt_linear_out(x, weight, bias, out, algo_index):
    """out [M, N] = x [M, K] @ weight [N, K]^T + bias [N], written into the given view `out`.

    `out` must have stride(1) == 1 and row stride >= N (a block of a larger table). This is a plain
    eager call, not a custom op: cond_side.py calls it inside its own custom op. The shape must be
    tuned and the pointers 16-byte aligned. Allocates nothing; runs on the current stream.
    """
    if x.device.type != 'cuda':
        raise RuntimeError(f'lt_gemm.lt_linear_out runs on CUDA only, got {x.device}')
    extension = load_extension()
    extension.lt_linear_out(x.contiguous(), weight.contiguous(), bias.contiguous(), out, int(algo_index))


# --------------------------------------------------------------------------------------------------
# Rollout helpers
# --------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def recording():
    """Record the GemmShape of every `linear` call inside the block (the calls run F.linear)."""
    global _RECORDING
    if _RECORDING is not None:
        raise RuntimeError('lt_gemm.recording() is already active')
    shapes = []
    _RECORDING = shapes
    try:
        yield shapes
    finally:
        _RECORDING = None


@contextlib.contextmanager
def gelu_sampling():
    """Keep the first input of every GELU-epilogue shape that `linear_gelu` sees inside the block.

    Yields {GemmShape: (x [M, K] copy, weight, bias)}, detached: real model activations for gelu_gate.
    """
    global _GELU_SAMPLES
    if _GELU_SAMPLES is not None:
        raise RuntimeError('lt_gemm.gelu_sampling() is already active')
    samples = {}
    _GELU_SAMPLES = samples
    try:
        yield samples
    finally:
        _GELU_SAMPLES = None


def check_search(search):
    if search not in SEARCHES:
        raise ValueError(f'lt_gemm search must be one of {SEARCHES}, got {search!r}')


def check_search_setting(search, mode, backends):
    """An exhaustive search mode needs tune mode 'burst'.

    exhaustive_autotune times like 'burst' (short graph replays, no heater), so 'sustained' would get
    choices that were not timed that way. 'heuristic' works with every tune mode, and every search
    mode works with every backend set.
    """
    check_search(search)
    check_tune_mode(mode)
    check_gemm_backends(backends)
    if search == 'heuristic':
        return
    if mode != DEFAULT_TUNE_MODE:
        raise ValueError(f'lt_gemm search {search!r} needs tune mode {DEFAULT_TUNE_MODE!r} (it times short graph '
                         f'replays), got {mode!r}')


def active_search():
    """I18: the search mode whose choices `linear` uses now ('heuristic' outside search_mode)."""
    return _SEARCH


def resolve_search(search):
    """search itself (checked), or the active search mode when search is None."""
    if search is None:
        return _SEARCH
    check_search(search)
    return search


@contextlib.contextmanager
def search_mode(search):
    """Make `search` the active search mode inside the block (I18).

    `linear` then uses the choices tuned with it. The runner holds it while it tunes, traces and
    captures, because torch.compile reads the choice at trace time.
    """
    global _SEARCH
    check_search(search)
    previous = _SEARCH
    _SEARCH = search
    try:
        yield
    finally:
        _SEARCH = previous


def choice_for(device, shape, mode=None, search=None):
    """The tuned algorithm index of `shape` on `device`, TORCH_DEFAULT, or None when not tuned.

    mode / search None: the active tune mode / search mode.
    """
    return _CHOICES.get(shape_key(device, shape, mode, search=search))


def set_choice(device, shape, index, mode=None, search=None):
    """Force a choice (tests) for `mode` and `search` (None: the active tune / search mode). The shape's candidates
    must exist when index >= 0."""
    _CHOICES[shape_key(device, shape, mode, search=search)] = int(index)


def clear_choices():
    _CHOICES.clear()
    _ENTRIES.clear()
    _GELU_GATES.clear()
    _PARTIALS.clear()


def partials_key(device, m, n, k, search=None, mode=None, backends=None):
    """Key of _PARTIALS (I26) for the GEMM [m, k] x [n, k]^T: device, shape, search, tune mode, backends.

    None means the active setting. The decision compares against the shape's existing lt_gemm choice,
    which depends on all three settings, so each combination keeps its own decision.
    """
    search = resolve_search(search)
    mode = resolve_tune_mode(mode)
    backends = resolve_gemm_backends_arg(backends)
    return ('partials', device_index(device), int(m), int(n), int(k), search, mode, gemm_backends_tag(backends))


def partials_choice(device, m, n, k):
    """(splits, algorithm index) of the batched partials path (I26) in the active search mode, tune mode and backend
    set, or None when the shape was not tuned or the existing lt_gemm path was kept."""
    choice = _PARTIALS.get(partials_key(device, m, n, k))
    if choice is None:
        return None
    if not choice['chosen']:
        return None
    return choice['splits'], choice['index']


def set_partials_choice(device, m, n, k, splits, index, chosen=True):
    """Force a partials decision of the active search mode (tests). The (shape, splits) list must exist."""
    _PARTIALS[partials_key(device, m, n, k)] = dict(splits=int(splits), index=int(index), chosen=bool(chosen))


def linear(x, weight, bias=None, row_strided=False):
    """F.linear(x, weight, bias) through the tuned algorithm of its shape.

    Leading dimensions of x are flattened into the GEMM rows. Falls back to F.linear on non-CUDA
    tensors, untuned shapes and shapes where F.linear was fastest. Under torch.compile(dynamic=False)
    the dispatch happens at trace time. row_strided: use lt_linear_rows to read a row-strided view in
    place. A CUTLASS choice (index >= CUTLASS_OFFSET) calls cutlass_gemm.cutlass_linear.
    """
    width = x.shape[-1]
    rows = x.numel() // width
    shape = GemmShape(rows, weight.shape[0], width, bias is not None)
    if _RECORDING is not None:
        _RECORDING.append(shape)
        return F.linear(x, weight, bias)
    if x.device.type != 'cuda':
        return F.linear(x, weight, bias)
    index = choice_for(x.device, shape)
    if index is None or index == TORCH_DEFAULT:
        return F.linear(x, weight, bias)
    flat = x.reshape(rows, width)
    if is_cutlass_index(index):
        out = CG.cutlass_linear(flat, weight, bias, index - CUTLASS_OFFSET)
    elif row_strided:
        out = lt_linear_rows(flat, weight, bias, index)
    else:
        out = lt_linear(flat, weight, bias, index)
    return out.reshape(*x.shape[:-1], weight.shape[0])


def linear_gelu(x, weight, bias):
    """F.gelu(F.linear(x, weight, bias)) (exact erf GELU) with the tuned GELU-epilogue algorithm (I14).

    Falls back to F.gelu(F.linear(...)) on non-CUDA tensors, and to F.gelu(linear(...)) when the GELU
    shape was not tuned, the gate refused the epilogue, or the unfused path was fastest. A CUTLASS
    choice runs the CUTLASS GELU kernel index - CUTLASS_OFFSET (T10), which reads row-strided x in place.
    """
    if bias is None:
        raise ValueError('lt_gemm.linear_gelu needs a bias (CUBLASLT_EPILOGUE_GELU_BIAS)')
    width = x.shape[-1]
    rows = x.numel() // width
    shape = GemmShape(rows, weight.shape[0], width, True, True)
    if _GELU_SAMPLES is not None and shape not in _GELU_SAMPLES:
        flat_copy = x.detach().reshape(rows, width).clone()
        _GELU_SAMPLES[shape] = (flat_copy, weight.detach(), bias.detach())
    if _RECORDING is not None:
        _RECORDING.append(shape)
        return F.gelu(F.linear(x, weight, bias))
    if x.device.type != 'cuda':
        return F.gelu(F.linear(x, weight, bias))
    index = choice_for(x.device, shape)
    if index is None or index == TORCH_DEFAULT:
        return F.gelu(linear(x, weight, bias))
    flat = x.reshape(rows, width)
    if is_cutlass_index(index):
        out = CG.cutlass_linear(flat, weight, bias, index - CUTLASS_OFFSET, CG.EPILOGUE_GELU_BIAS)
    else:
        out = lt_linear(flat, weight, bias, index, EPILOGUE_GELU_BIAS)
    return out.reshape(*x.shape[:-1], weight.shape[0])


def linear_maybe_rows(x, weight, bias, row_strided):
    """linear(x, weight, bias), with row_strided=True only when asked (I17), so the default call is unchanged."""
    if row_strided:
        return linear(x, weight, bias, row_strided=True)
    return linear(x, weight, bias)


def module_linear(module, x, row_strided=False):
    """module(x) for nn.Identity, nn.Linear, and nn.Sequential(nn.Linear, nn.Dropout) (attention to_out)."""
    if isinstance(module, nn.Identity):
        return x
    if isinstance(module, nn.Linear):
        return linear_maybe_rows(x, module.weight, module.bias, row_strided)
    is_pair = isinstance(module, nn.Sequential) and len(module) == 2
    if is_pair and isinstance(module[0], nn.Linear) and isinstance(module[1], nn.Dropout):
        check_eval_mode(module)
        return linear_maybe_rows(x, module[0].weight, module[0].bias, row_strided)
    raise TypeError(f'lt_gemm.module_linear: unsupported module {type(module).__name__}')


def feedforward(ff_module, x, gelu_epilogue=False, row_strided=False):
    """Vendor FeedForward with `linear`: LayerNorm -> Linear -> exact GELU -> Linear (Dropout = identity).

    gelu_epilogue: run the first Linear and the GELU as one `linear_gelu` call (the model's GELU must
    be approximate='none'). row_strided: the plain `linear` calls use lt_linear_rows.
    """
    check_eval_mode(ff_module)
    net = ff_module.net
    norm = net[0]
    first = net[1]
    act = net[2]
    second = net[4]
    h = F.layer_norm(x, norm.normalized_shape, norm.weight, norm.bias, norm.eps)
    if gelu_epilogue:
        if act.approximate != 'none':
            raise ValueError(f'lt_gemm.feedforward: gelu_epilogue needs the exact GELU, '
                             f'got approximate={act.approximate!r}')
        h = linear_gelu(h, first.weight, first.bias)
    else:
        h = linear_maybe_rows(h, first.weight, first.bias, row_strided)
        h = F.gelu(h, approximate=act.approximate)
    return linear_maybe_rows(h, second.weight, second.bias, row_strided)


def projector(mlp_module, x, row_strided=False):
    """vendor MLP with BatchNorm1d (pred_proj) with `linear`: Linear -> BatchNorm1d (eval) -> GELU -> Linear."""
    check_eval_mode(mlp_module)
    net = mlp_module.net
    first = net[0]
    norm = net[1]
    act = net[2]
    second = net[3]
    if not isinstance(norm, nn.BatchNorm1d) or norm.running_mean is None:
        raise TypeError('lt_gemm.projector: expected a BatchNorm1d with running statistics')
    h = linear_maybe_rows(x, first.weight, first.bias, row_strided)
    h = F.batch_norm(h, norm.running_mean, norm.running_var, norm.weight, norm.bias,
                     training=False, momentum=0.0, eps=norm.eps)
    h = F.gelu(h, approximate=act.approximate)
    return linear_maybe_rows(h, second.weight, second.bias, row_strided)


# --------------------------------------------------------------------------------------------------
# Autotuning (eager, outside CUDA graph capture)
# --------------------------------------------------------------------------------------------------

def time_in_graph(call, repeats, warmups, calls=GRAPH_CALLS):
    """Median microseconds per call: `calls` calls captured in one CUDA graph, `repeats` timed replays.

    The graph removes the CPU launch cost, like the real whole-search CUDA graph.
    """
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()  # warm-up outside capture
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            call()
    for _ in range(warmups):
        graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        elapsed_us = start.elapsed_time(end) * 1000.0
        times.append(elapsed_us / calls)
    del graph
    return statistics.median(times)


def random_problem(shape, device, seed):
    """(x [M, K], w [N, K], bias [N] or None) with outputs of size about 1."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(shape.m, shape.k, device=device, generator=gen)
    w = torch.randn(shape.n, shape.k, device=device, generator=gen) * (shape.k ** -0.5)
    bias = None
    if shape.has_bias:
        bias = torch.randn(shape.n, device=device, generator=gen)
    return x, w, bias


def choose(default_us, candidate_rows, min_gain=MIN_GAIN):
    """(chosen index, chosen us): the fastest correct candidate when it beats F.linear by min_gain,
    else (TORCH_DEFAULT, default_us). candidate_rows: dicts with 'index', 'ok' and 'median_us'."""
    best = None
    for row in candidate_rows:
        if not row.get('ok') or row.get('median_us') is None:
            continue
        if best is None or row['median_us'] < best['median_us']:
            best = row
    if best is None:
        return TORCH_DEFAULT, default_us
    if best['median_us'] < default_us * (1.0 - min_gain):
        return best['index'], best['median_us']
    return TORCH_DEFAULT, default_us


# --------------------------------------------------------------------------------------------------
# T07: sustained-load timing
# --------------------------------------------------------------------------------------------------

def calls_per_graph(estimate_us, target_us=SUSTAINED_GRAPH_US, minimum=GRAPH_CALLS, maximum=SUSTAINED_MAX_CALLS):
    """GEMM calls in one sustained timing graph: max(minimum, ceil(target_us / estimate_us)), so one replay lasts
    about target_us. estimate_us is the burst time per call; without a usable estimate: minimum. Never more than
    maximum (a guard against a broken estimate)."""
    if estimate_us is None or not estimate_us > 0:
        return minimum
    calls = math.ceil(target_us / estimate_us)
    calls = max(minimum, calls)
    return min(maximum, calls)


def round_robin(keys, rounds):
    """The sustained timing order: `rounds` rounds, each one visits every key once, in the same order."""
    schedule = []
    for _ in range(rounds):
        schedule.append(list(keys))
    return schedule


def summarize_rounds(per_call_us, counts):
    """{key: dict(calls, round_us, median_us)}: the per-call times of every round and their median.

    per_call_us: {key: [us per call in round 0, round 1, ...]}; counts: {key: calls per graph}.
    """
    results = {}
    for key, times in per_call_us.items():
        results[key] = dict(calls=counts[key], round_us=list(times), median_us=statistics.median(times))
    return results


def burst_estimates(entry, rows):
    """{TORCH_DEFAULT: entry default_us, algorithm index: row median_us}: the burst us per call of the default path
    and of every timed candidate (the rows with a median_us)."""
    estimates = {TORCH_DEFAULT: entry['default_us']}
    for row in rows:
        if row.get('median_us') is not None:
            estimates[row['index']] = row['median_us']
    return estimates


def sustained_choice(entry, rows, results, min_gain=MIN_GAIN):
    """Replace an entry's burst timings with the sustained ones and choose again.

    results: {TORCH_DEFAULT or algorithm index: dict(calls, round_us, median_us)}. The burst numbers
    are kept under burst_* keys. Returns entry (changed in place, like rows).
    """
    entry['burst_default_us'] = entry['default_us']
    entry['burst_chosen_index'] = entry['chosen_index']
    entry['burst_chosen_us'] = entry['chosen_us']
    entry['burst_speedup'] = entry['speedup']
    for row in rows:
        if row.get('median_us') is None:
            continue
        timing = results[row['index']]
        row['burst_us'] = row['median_us']
        row['median_us'] = timing['median_us']
        row['sustained_calls'] = timing['calls']
        row['sustained_round_us'] = timing['round_us']
    default = results[TORCH_DEFAULT]
    entry['default_us'] = default['median_us']
    entry['default_sustained_calls'] = default['calls']
    entry['default_round_us'] = default['round_us']
    chosen_index, chosen_us = choose(entry['default_us'], rows, min_gain)
    entry['chosen_index'] = chosen_index
    entry['chosen_us'] = chosen_us
    entry['speedup'] = entry['default_us'] / chosen_us
    return entry


def capture_graph(call, calls, pool=None):
    """A CUDA graph of `calls` calls of `call` (one warm-up call outside capture, one untimed replay after it).

    pool: a graph memory pool to share (torch.cuda.graph_pool_handle()), or None for the graph's own pool.
    """
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()  # warm-up outside capture
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool):
        for _ in range(calls):
            call()
    graph.replay()  # the first replay uploads the graph; not timed
    torch.cuda.synchronize()
    return graph


def replay_us(graph):
    """Microseconds of one graph replay (CUDA events; waits for the replay)."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0


class Heater:
    """A CUDA graph of FP32 GEMMs that holds the board at its power cap (T07).

    heat(seconds) replays it until `seconds` of wall time have passed.
    """

    def __init__(self, device=None, size=HEATER_SIZE, gemms=HEATER_GEMMS):
        check_strict_fp32()
        index = device_index(device)
        self.device = torch.device(f'cuda:{index}')
        gen = torch.Generator(device=self.device).manual_seed(0)
        self.a = torch.randn(size, size, device=self.device, generator=gen)
        self.b = torch.randn(size, size, device=self.device, generator=gen)
        self.out = torch.empty(size, size, device=self.device)
        self.graph = capture_graph(self.multiply, gemms)
        self.replays = 0
        self.seconds = 0.0

    def multiply(self):
        torch.mm(self.a, self.b, out=self.out)

    def heat(self, seconds):
        """Replay the heater graph (each replay synchronized) until `seconds` have passed; at least once."""
        start = time.perf_counter()
        while True:
            self.graph.replay()
            torch.cuda.synchronize(self.device)
            self.replays += 1
            elapsed = time.perf_counter() - start
            if elapsed >= seconds:
                break
        self.seconds += elapsed


class LazyHeater:
    """A Heater that is built at the first heat() call.

    tune_shapes shares one across all shapes of a 'sustained' call, so a call whose shapes all come
    from the choice table or the cache never builds a heater.
    """

    def __init__(self, device=None):
        self.device = device
        self.heater = None

    def heat(self, seconds):
        if self.heater is None:
            self.heater = Heater(self.device)
        self.heater.heat(seconds)

    @property
    def seconds(self):
        """Seconds the heater ran (0.0 when it was never built)."""
        if self.heater is None:
            return 0.0
        return self.heater.seconds


class GpuSampler:
    """Optional SM clock (MHz) and board power (W) samples through pynvml (T07).

    Without pynvml, or after any NVML error, sample() does nothing and summary() reports None.
    """

    def __init__(self, device=None):
        self.clocks_mhz = []
        self.powers_w = []
        self.nvml = None
        self.handle = None
        try:
            import pynvml
            # torch maps the CUDA device index to the NVML index (CUDA_VISIBLE_DEVICES).
            self.handle = torch.cuda._get_pynvml_handler(device_index(device))
            self.nvml = pynvml
        except Exception:
            self.handle = None

    def sample(self):
        if self.handle is None:
            return
        try:
            clock = self.nvml.nvmlDeviceGetClockInfo(self.handle, self.nvml.NVML_CLOCK_SM)
            power_mw = self.nvml.nvmlDeviceGetPowerUsage(self.handle)
        except Exception:
            self.handle = None  # stop sampling after the first failure
            return
        self.clocks_mhz.append(float(clock))
        self.powers_w.append(power_mw / 1000.0)

    def summary(self):
        """dict(sm_clock_mhz, power_w, telemetry_samples): the means of the samples (None without samples)."""
        clock = None
        power = None
        if self.clocks_mhz:
            clock = statistics.mean(self.clocks_mhz)
            power = statistics.mean(self.powers_w)
        return dict(sm_clock_mhz=clock, power_w=power, telemetry_samples=len(self.clocks_mhz))


def time_sustained(calls, estimates, heater, sampler=None, rounds=SUSTAINED_ROUNDS, heat_seconds=HEAT_SECONDS,
                   between_seconds=BETWEEN_ROUNDS_SECONDS):
    """Per-call times of every function in `calls` ({key: function}) under sustained load (T07).

    Each function gets its own CUDA graph sized so one replay lasts about SUSTAINED_GRAPH_US. After
    heat_seconds of heating, `rounds` round-robin rounds replay every graph once, with the heater run
    between rounds so the clock stays capped. Returns summarize_rounds.
    """
    keys = list(calls)
    counts = {}
    graphs = {}
    # One shared pool: the graphs only write scratch outputs nobody reads, and they never run at the same time.
    pool = torch.cuda.graph_pool_handle()
    for key in keys:
        counts[key] = calls_per_graph(estimates.get(key))
        graphs[key] = capture_graph(calls[key], counts[key], pool)
    per_call_us = {}
    for key in keys:
        per_call_us[key] = []
    schedule = round_robin(keys, rounds)
    heater.heat(heat_seconds)
    for round_index in range(len(schedule)):
        if round_index > 0:
            heater.heat(between_seconds)
        for key in schedule[round_index]:
            elapsed_us = replay_us(graphs[key])
            per_call_us[key].append(elapsed_us / counts[key])
            if sampler is not None:
                sampler.sample()
    graphs.clear()
    return summarize_rounds(per_call_us, counts)


def sustained_settings():
    """The T07 constants, for the reports."""
    return dict(heat_seconds=HEAT_SECONDS, between_seconds=BETWEEN_ROUNDS_SECONDS, rounds=SUSTAINED_ROUNDS,
                graph_target_us=SUSTAINED_GRAPH_US, max_calls=SUSTAINED_MAX_CALLS, heater_size=HEATER_SIZE,
                heater_gemms=HEATER_GEMMS)


def sustained_retime(entry, rows, calls, device, heater=None):
    """Time the default path and every timed candidate under sustained load, then choose again (T07).

    entry / rows come from the burst tuning; their burst medians size the timing graphs.
    calls: {TORCH_DEFAULT or algorithm index: call}. heater: a Heater to reuse (None builds one).
    Adds entry['sustained'] and returns entry (changed in place).
    """
    if heater is None:
        heater = Heater(device)
    estimates = burst_estimates(entry, rows)
    sampler = GpuSampler(device)
    start = time.perf_counter()
    results = time_sustained(calls, estimates, heater, sampler)
    sustained_choice(entry, rows, results)
    info = sustained_settings()
    info['seconds'] = time.perf_counter() - start
    info.update(sampler.summary())
    entry['sustained'] = info
    return entry


# --------------------------------------------------------------------------------------------------
# T08: persisted choice table
# --------------------------------------------------------------------------------------------------

def choice_key(shape, mode, backends=None, search=None):
    """Key of a shape in a choice table: '<tune mode>|<M>x<N>x<K>|bias=<0/1>|gelu=<0/1>'.

    A non-default backend set adds '|backends=<tag>' and an exhaustive search mode adds
    '|search=<mode>', e.g. 'burst|30x192x1024|bias=1|gelu=0|search=exhaustive'.
    """
    check_tune_mode(mode)
    shape = GemmShape(*shape)
    bias = int(bool(shape.has_bias))
    gelu = int(bool(shape.gelu))
    key = f'{mode}|{int(shape.m)}x{int(shape.n)}x{int(shape.k)}|bias={bias}|gelu={gelu}'
    backends = resolve_gemm_backends_arg(backends)
    if backends != DEFAULT_GEMM_BACKENDS:
        key += f'|backends={gemm_backends_tag(backends)}'
    search = resolve_search(search)
    if search != 'heuristic':
        key += f'|search={search}'
    return key


def new_choice_table(versions):
    """An empty choice table for `versions`."""
    return dict(format=CHOICE_TABLE_FORMAT, versions=dict(versions), choices={})


def check_choice_table(table, where):
    """Raise ValueError unless `table` is a choice table of the current format (where: a name for the message)."""
    if not isinstance(table, dict) or table.get('format') != CHOICE_TABLE_FORMAT:
        raise ValueError(f'lt_gemm: {where} is not a format-{CHOICE_TABLE_FORMAT} choice table')
    if not isinstance(table.get('versions'), dict) or not isinstance(table.get('choices'), dict):
        raise ValueError(f'lt_gemm: {where} needs a "versions" and a "choices" object')
    for key, entry in table['choices'].items():
        if not isinstance(entry, dict):
            raise ValueError(f'lt_gemm: {where}: choice {key} is not an object')
        for field in CHOICE_FIELDS:
            if field not in entry:
                raise ValueError(f'lt_gemm: {where}: choice {key} has no {field!r}')


def load_choice_table(path):
    """Read and check a choice table file."""
    with open(path) as handle:
        table = json.load(handle)
    check_choice_table(table, path)
    return table


def save_choice_table(table, path):
    """Write `table` to `path` atomically (temporary file, then os.replace) with sorted keys.

    A reader never sees a half-written table, and a failed write leaves the old file in place.
    """
    check_choice_table(table, path)
    path = str(path)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    prefix = '.' + os.path.basename(path) + '.'
    handle, temporary = tempfile.mkstemp(dir=directory, prefix=prefix, suffix='.tmp')
    try:
        with os.fdopen(handle, 'w') as out:
            json.dump(table, out, indent=2, sort_keys=True)
            out.write('\n')
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise
    return path


def versions_differences(stored, current):
    """['key: stored -> current', ...] for every version that differs (empty: the versions match).
    An optional version (the driver) is compared only when both sides know it."""
    differences = []
    for key in VERSION_KEYS:
        old = stored.get(key)
        new = current.get(key)
        if key in OPTIONAL_VERSION_KEYS and (old is None or new is None):
            continue
        if old != new:
            differences.append(f'{key}: {old!r} -> {new!r}')
    return differences


def merge_choice_tables(base, new, refresh=False):
    """One table with the choices of both. A key in both keeps base's entry (new's entry with refresh=True).

    The versions must match (ValueError otherwise); a version base does not know is taken from new.
    """
    differences = versions_differences(base['versions'], new['versions'])
    if differences:
        raise ValueError('lt_gemm: cannot merge choice tables with different versions: ' + '; '.join(differences))
    versions = dict(base['versions'])
    for key, value in new['versions'].items():
        if versions.get(key) is None:
            versions[key] = value
    merged = new_choice_table(versions)
    for key, entry in base['choices'].items():
        merged['choices'][key] = copy.deepcopy(entry)
    for key, entry in new['choices'].items():
        if refresh or key not in merged['choices']:
            merged['choices'][key] = copy.deepcopy(entry)
    return merged


def driver_version():
    """The NVIDIA driver version (pynvml, else /proc/driver/nvidia/version), or None when it is unknown."""
    try:
        import pynvml
        pynvml.nvmlInit()
        version = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(version, bytes):
            version = version.decode()
        return str(version)
    except Exception:
        pass
    try:
        with open('/proc/driver/nvidia/version') as handle:
            first_line = handle.readline()
    except OSError:
        return None
    match = re.search(r'\s(\d+\.\d+(?:\.\d+)?)\s', first_line)
    if match is None:
        return None
    return match.group(1)


def current_versions(device=None):
    """The versions record of this process: the cuBLASLt library the extension runs with, the CUDA runtime torch
    was built with, the driver (None when unknown), the GPU name and torch."""
    extension = load_extension()
    index = device_index(device)
    return dict(cublaslt_version=int(extension.cublaslt_version), cuda_runtime=torch.version.cuda,
                driver=driver_version(), device_name=torch.cuda.get_device_name(index), torch=torch.__version__)


def use_choice_table(path):
    """Make the choice table file at `path` the active table (None: no table; the environment is ignored too).

    The file is read at the next tuning (a missing file starts an empty table), when the versions are checked.
    Choices already in the in-process cache (clear_choices) are not touched.
    """
    global _TABLE, _TABLE_PATHS, _TABLE_ENV_READ
    _TABLE = None
    _TABLE_ENV_READ = True
    if path is None:
        _TABLE_PATHS = None
    else:
        _TABLE_PATHS = [str(path)]


def reset_choice_table():
    """Forget the active table: the next tuning decides again from the environment (tests)."""
    global _TABLE, _TABLE_PATHS, _TABLE_ENV_READ
    _TABLE = None
    _TABLE_PATHS = None
    _TABLE_ENV_READ = False


def environment_table_paths():
    """The table files the environment asks for: $LEWM_LT_CHOICES, then $LEWM_LT_CHOICES_OUT if it exists.

    None when neither variable is set (no table).
    """
    path = os.environ.get(CHOICES_ENV)
    out_path = os.environ.get(CHOICES_OUT_ENV)
    if not path and not out_path:
        return None
    paths = []
    if path:
        paths.append(path)
    if out_path and os.path.exists(out_path):
        paths.append(out_path)
    return paths


def read_matching_table(path, versions):
    """The choice table at `path` when it exists, is readable and has `versions`; else None (with a message)."""
    if not os.path.exists(path):
        print(f'[lt_gemm] choice table {path} does not exist; it starts empty', flush=True)
        return None
    try:
        table = load_choice_table(path)
    except (OSError, ValueError) as error:
        print(f'[lt_gemm] WARNING: choice table {path} ignored: {error}', flush=True)
        return None
    differences = versions_differences(table['versions'], versions)
    if differences:
        print(f"[lt_gemm] WARNING: choice table {path} ignored: its versions differ from this process "
              f"({'; '.join(differences)})", flush=True)
        return None
    print(f"[lt_gemm] choice table {path}: {len(table['choices'])} choices", flush=True)
    return table


def active_choice_table(device=None):
    """The active choice table (read at the first call), or None when no table is active.

    Its files are merged in order, a later file winning. Files with other versions are skipped, so the
    table always matches this process's versions.
    """
    global _TABLE, _TABLE_PATHS, _TABLE_ENV_READ
    if _TABLE is not None:
        return _TABLE
    if not _TABLE_ENV_READ:
        _TABLE_PATHS = environment_table_paths()
        _TABLE_ENV_READ = True
    if _TABLE_PATHS is None:
        return None
    versions = current_versions(device)
    table = new_choice_table(versions)
    for path in _TABLE_PATHS:
        loaded = read_matching_table(path, versions)
        if loaded is not None:
            table = merge_choice_tables(table, loaded, refresh=True)
    _TABLE = table
    return table


def write_choice_table_out(table, path):
    """Save `table` to `path`, merged with the choices already in that file (the choices of `table` win).

    A file with other versions, or a broken file, is replaced (with a warning). Returns the path.
    """
    merged = table
    if os.path.exists(path):
        existing = None
        try:
            existing = load_choice_table(path)
        except (OSError, ValueError) as error:
            print(f'[lt_gemm] WARNING: choice table {path} is unreadable ({error}); it is replaced', flush=True)
        if existing is not None:
            differences = versions_differences(existing['versions'], table['versions'])
            if differences:
                print(f"[lt_gemm] WARNING: choice table {path} has other versions ({'; '.join(differences)}); "
                      f"it is replaced", flush=True)
            else:
                merged = merge_choice_tables(existing, table, refresh=True)
    return save_choice_table(merged, path)


def tolerance_of(reference):
    """lt_autotune's tolerance for a reference output: TOLERANCE * max(1, max |reference|)."""
    return TOLERANCE * max(1.0, float(reference.abs().max()))


def check_choice(shape, index, device, seed=0):
    """Run the tuner's numerical check on algorithm `index` of `shape` (with the epilogue for GELU shapes).

    Uses the same random problem (seed) and tolerance as the tuning. CUTLASS indices run the CUTLASS
    kernel. Returns (ok, max abs diff, tolerance, error); on a RuntimeError ok is False, diff is None
    and error holds its first line.
    """
    shape = GemmShape(*shape)
    x, w, bias = random_problem(bias_twin(shape), device, seed)
    reference = F.linear(x, w, bias)
    epilogue = EPILOGUE_AUTO
    if shape.gelu:
        reference = F.gelu(reference)
        epilogue = EPILOGUE_GELU_BIAS
    tolerance = tolerance_of(reference)
    try:
        out = candidate_call(x, w, bias, index, epilogue)()
        torch.cuda.synchronize()
    except RuntimeError as error:
        return False, None, tolerance, str(error).splitlines()[0]
    diff = float((out - reference).abs().max())
    ok = diff <= tolerance  # False for NaN too
    return ok, diff, tolerance, None


def verdict_refusal(verdict, shape, label):
    """(refusal, allowed) of a GELU shape from one gate verdict: refusal is why the verdict refuses the epilogue
    (None: it does not), allowed is the list of the candidates it found exact for this shape (None when refused).
    label names the epilogue in the refusal ('GELU epilogue' or 'CUTLASS GELU epilogue')."""
    if verdict is None or not verdict.get('exact'):
        refusal = f'{label} refused by the gate'
        if verdict is not None and verdict.get('reason'):
            refusal = f"{label} refused by the gate: {verdict['reason']}"
        return refusal, None
    allowed = verdict['exact_candidates'].get(shape_name(GemmShape(*shape)._asdict()))
    if allowed is None:
        return f'{label} refused: the gate did not check this shape', None
    return None, allowed


def gelu_refusal(gate, shape):
    """(refusal, allowed) of a GELU shape's cuBLASLt GELU candidates: verdict_refusal of the gate's top-level (cuBLASLt)
    verdict. allowed holds cuBLASLt algorithm indices."""
    return verdict_refusal(gate, shape, 'GELU epilogue')


def cutlass_gelu_refusal(gate, shape):
    """(refusal, allowed) of a GELU shape's CUTLASS GELU kernels, from gate['cutlass'] (T10).

    allowed holds choice indices (CUTLASS_OFFSET + GELU kernel). Refused when the gate ran without
    'cutlass' in the backend set.
    """
    if gate is None or gate.get('cutlass') is None:
        return 'CUTLASS GELU epilogue refused: the gate did not check the CUTLASS GELU kernels', None
    return verdict_refusal(gate['cutlass'], shape, 'CUTLASS GELU epilogue')


def stored_choice_problem(shape, stored, descriptions, device, refusal=None, allowed=None, seed=0, gate=None):
    """Why the stored choice of `shape` cannot be used now (None if it can), with its check (diff, tolerance).

    TORCH_DEFAULT needs no check. An algorithm index must be in range, its stored description must
    equal descriptions[index], a GELU index must be allowed by the gate, and it must pass check_choice.
    CUTLASS indices go to cutlass_choice_problem.
    """
    index = int(stored['index'])
    if index == TORCH_DEFAULT:
        return None, None, None
    if is_cutlass_index(index):
        return cutlass_choice_problem(shape, stored, device, seed, gate)
    if refusal is not None:
        return f'stored GELU candidate {index}, but {refusal}', None, None
    if index < 0 or index >= len(descriptions):
        return f'stored index {index} is not among the {len(descriptions)} current candidates', None, None
    current = dict(descriptions[index])
    if stored['candidate'] != current:
        return f"candidate {index} changed: stored {stored['candidate']}, now {current}", None, None
    if allowed is not None and index not in allowed:
        return f'candidate {index} is not exact on the GELU gate inputs', None, None
    ok, diff, tolerance, error = check_choice(shape, index, device, seed)
    if error is not None:
        return f'candidate {index} failed: {error}', diff, tolerance
    if not ok:
        return f'candidate {index} fails the check: max abs diff {diff} > {tolerance}', diff, tolerance
    return None, diff, tolerance


def cutlass_descriptions(device):
    """The CUTLASS candidates with the split-K workspace of `device` registered (T09).

    Raises RuntimeError when CUTLASS is unavailable. resolve_gemm_backends drops 'cutlass' first in
    that case, so this only runs when the extension is there.
    """
    if not CG.available():
        raise RuntimeError(f"lt_gemm: the backend set has 'cutlass' but CUTLASS is unavailable "
                           f"({CG.unavailable_reason()}); use resolve_gemm_backends")
    CG.ensure_workspace(device)
    return CG.cutlass_candidates()


def cutlass_gelu_descriptions(device):
    """T10: the CUTLASS GELU-epilogue kernels (cutlass_gemm.cutlass_gelu_candidates). Raises RuntimeError when CUTLASS
    is unavailable, like cutlass_descriptions. They need no workspace (no split-K)."""
    if not CG.available():
        raise RuntimeError(f"lt_gemm: the backend set has 'cutlass' but CUTLASS is unavailable "
                           f"({CG.unavailable_reason()}); use resolve_gemm_backends")
    return CG.cutlass_gelu_candidates()


def cutlass_call(x, w, bias, index):
    """T09: the GEMM of CUTLASS choice index `index` (>= CUTLASS_OFFSET)."""
    return CG.cutlass_linear(x, w, bias, int(index) - CUTLASS_OFFSET)


def cutlass_gelu_call(x, w, bias, index):
    """T10: y = GELU(x @ w^T + bias) with the CUTLASS GELU kernel of choice index `index` (>= CUTLASS_OFFSET)."""
    return CG.cutlass_linear(x, w, bias, int(index) - CUTLASS_OFFSET, CG.EPILOGUE_GELU_BIAS)


def candidate_call(x, w, bias, index, epilogue=EPILOGUE_AUTO):
    """A no-argument call of candidate `index`: for a CUTLASS index cutlass_call (T10: cutlass_gelu_call with
    the GELU epilogue), else lt_linear with `epilogue`."""
    if is_cutlass_index(index):
        if epilogue == EPILOGUE_GELU_BIAS:
            return functools.partial(cutlass_gelu_call, x, w, bias, index)
        return functools.partial(cutlass_call, x, w, bias, index)
    return functools.partial(lt_linear, x, w, bias, index, epilogue)


def cutlass_choice_problem(shape, stored, device, seed=0, gate=None):
    """stored_choice_problem for a stored CUTLASS choice: (reason or None, diff, tolerance).

    The active backend set must hold 'cutlass', the kernel must exist with the same description (tile,
    stages, split-K, CUTLASS version), and it must pass check_choice. On a GELU shape the gate's
    CUTLASS verdict must also allow it.
    """
    shape = GemmShape(*shape)
    index = int(stored['index'])
    kernel = index - CUTLASS_OFFSET
    label = 'CUTLASS kernel'
    if shape.gelu:
        label = 'CUTLASS GELU kernel'
    if 'cutlass' not in active_gemm_backends():
        return f'stored {label} {kernel}, but the backend set {active_gemm_backends()} has no cutlass', None, None
    allowed = None
    if shape.gelu:
        refusal, allowed = cutlass_gelu_refusal(gate, shape)
        if refusal is not None:
            return f'stored {label} {kernel}, but {refusal}', None, None
    try:
        if shape.gelu:
            descriptions = cutlass_gelu_descriptions(device)
        else:
            descriptions = cutlass_descriptions(device)
    except RuntimeError as error:
        return f'stored {label} {kernel}: {error}', None, None
    if kernel < 0 or kernel >= len(descriptions):
        return f'stored {label} {kernel} is not among the {len(descriptions)} CUTLASS candidates', None, None
    current = dict(descriptions[kernel])
    if stored['candidate'] != current:
        return f"{label} {kernel} changed: stored {stored['candidate']}, now {current}", None, None
    if allowed is not None and index not in allowed:
        return f'{label} {kernel} is not exact on the GELU gate inputs', None, None
    ok, diff, tolerance, error = check_choice(shape, index, device, seed)
    if error is not None:
        return f'{label} {kernel} failed: {error}', diff, tolerance
    if not ok:
        return f'{label} {kernel} fails the check: max abs diff {diff} > {tolerance}', diff, tolerance
    return None, diff, tolerance


def time_cutlass_rows(x, w, bias, reference, tolerance, repeats, warmups, device):
    """Check and burst-time every CUTLASS candidate, as candidate rows like the cuBLASLt ones (T09).

    Each row's index is the choice index (CUTLASS_OFFSET + kernel).
    """
    rows = []
    for description in cutlass_descriptions(device):
        row = dict(description)
        kernel = description['index']
        index = cutlass_choice_index(kernel)
        row['index'] = index
        row['kernel_index'] = kernel
        row['backend'] = 'cutlass'
        try:
            out = cutlass_call(x, w, bias, index)
            torch.cuda.synchronize()
            diff = float((out - reference).abs().max())
            row['max_abs_diff'] = diff
            row['ok'] = diff <= tolerance  # False for NaN too
            if row['ok']:
                row['median_us'] = time_in_graph(candidate_call(x, w, bias, index), repeats, warmups)
        except RuntimeError as error:
            row['ok'] = False
            row['error'] = str(error).splitlines()[0]
        rows.append(row)
    return rows


def table_lookup(shape, device, mode, gate=None, twin_entry=None, seed=0):
    """The report entry of `shape` from the active choice table, without any timing.

    Returns (entry, None) on a usable hit, (None, reason) when the stored choice fails a check (the
    caller then tunes again and replaces it), and (None, None) when there is no table or no entry.
    gate / twin_entry are for GELU shapes: the gelu_gate result and the bias twin's entry.
    """
    table = active_choice_table(device)
    if table is None:
        return None, None
    shape = GemmShape(*shape)
    if shape.gelu and twin_entry is None:
        raise ValueError(f'lt_gemm.table_lookup: the GELU shape {shape} needs its bias twin entry')
    key = choice_key(shape, mode, search='heuristic')
    stored = table['choices'].get(key)
    if stored is None:
        return None, None
    refusal = None
    allowed = None
    if shape.gelu:
        refusal, allowed = gelu_refusal(gate, shape)
    descriptions = []
    if refusal is None:
        descriptions = candidates(shape, device)  # also fills the extension's table for lt_linear
    reason, diff, tolerance = stored_choice_problem(shape, stored, descriptions, device, refusal, allowed, seed,
                                                    gate=gate)
    if reason is not None:
        print(f'[lt_gemm] choice table: {key} is tuned again: {reason}', flush=True)
        return None, reason
    default_us = float(stored['default_us'])
    chosen_us = float(stored['chosen_us'])
    entry = dict(m=shape.m, n=shape.n, k=shape.k, has_bias=shape.has_bias, default_us=default_us,
                 tolerance=tolerance, max_abs_diff=diff, candidate_count=len(descriptions), candidates=[],
                 chosen_index=int(stored['index']), chosen_us=chosen_us, speedup=default_us / chosen_us,
                 tune_mode=mode, choice_source='table', table_source=stored.get('source'),
                 backend=choice_backend(stored['index']))
    if shape.gelu:
        entry.update(gelu=True, epilogue='gelu_bias', refused=refusal is not None, refusal=refusal,
                     bias_choice=twin_entry['chosen_index'], bias_us=twin_entry['chosen_us'])
        if 'cutlass' in active_gemm_backends():
            cutlass_refusal, _ = cutlass_gelu_refusal(gate, shape)
            entry.update(cutlass_refused=cutlass_refusal is not None, cutlass_refusal=cutlass_refusal)
    cache_key = shape_key(device, shape, mode, search='heuristic')
    _CHOICES[cache_key] = entry['chosen_index']
    _ENTRIES[cache_key] = entry
    return entry, None


def record_choice(shape, device, mode, entry, descriptions, source, replace=False):
    """Put a tuned entry into the active choice table (nothing happens without a table).

    A shape already in the table keeps its stored choice unless replace=True. descriptions is
    candidates(shape); the stored candidate is the description at the chosen index (or the CUTLASS
    kernel's description). Entries of a non-default backend set also store 'backend'.
    """
    table = active_choice_table(device)
    if table is None:
        return
    key = choice_key(shape, mode, search='heuristic')
    if key in table['choices'] and not replace:
        return
    index = int(entry['chosen_index'])
    backend = choice_backend(index)
    candidate = None
    if backend == 'cublaslt':
        candidate = dict(descriptions[index])
    if backend == 'cutlass':
        kernel = index - CUTLASS_OFFSET
        if GemmShape(*shape).gelu:
            candidate = dict(cutlass_gelu_descriptions(device)[kernel])
        else:
            candidate = dict(cutlass_descriptions(device)[kernel])
    if source is None:
        source = 'direct lt_autotune / gelu_autotune call'
    stored = dict(index=index, candidate=candidate, chosen_us=float(entry['chosen_us']),
                  default_us=float(entry['default_us']), source=str(source))
    if active_gemm_backends() != DEFAULT_GEMM_BACKENDS:
        stored['backend'] = backend
    table['choices'][key] = stored


def choice_table_summary(rows, written=None):
    """The 'choice_table' record of a tune_shapes report: is a table active, its files, where it was written, and
    how many shapes came from the table, were tuned, and were tuned again after a failed check."""
    from_table = 0
    tuned = 0
    retuned = 0
    for row in rows:
        if row.get('choice_source') == 'table':
            from_table += 1
        else:
            tuned += 1
        if row.get('table_mismatch'):
            retuned += 1
    active = _TABLE is not None
    paths = []
    if active and _TABLE_PATHS:
        paths = list(_TABLE_PATHS)
    return dict(active=active, paths=paths, written=written, from_table=from_table, tuned=tuned, retuned=retuned)


def lt_autotune(shape, repeats=DEFAULT_REPEATS, warmups=DEFAULT_WARMUPS, device=None, seed=0, tune_mode=None,
                heater=None, from_table=True, source=None):
    """Check and time every candidate of `shape` and F.linear; remember the fastest.

    Returns a JSON-ready entry: default_us (F.linear), one row per candidate (description,
    max_abs_diff, ok, median_us or error), chosen_index (TORCH_DEFAULT = F.linear), chosen_us, speedup.
    tune_mode 'sustained' re-times the correct candidates at the power cap and chooses on those times.
    from_table: a shape in the active choice table uses its stored choice without timing; otherwise
    it is timed and added. from_table=False always times and never replaces a stored choice.
    With 'cutlass' in the active backend set, CUTLASS kernels are candidates too.
    """
    check_strict_fp32()
    mode = resolve_tune_mode(tune_mode)
    index = device_index(device)
    device = torch.device(f'cuda:{index}')
    mismatch = None
    if from_table:
        hit, mismatch = table_lookup(shape, device, mode, seed=seed)
        if hit is not None:
            return hit
    descriptions = candidates(shape, device)
    x, w, bias = random_problem(shape, device, seed)
    reference = F.linear(x, w, bias)
    tolerance = tolerance_of(reference)
    default_us = time_in_graph(lambda: F.linear(x, w, bias), repeats, warmups)

    rows = []
    for description in descriptions:
        row = dict(description)
        algo = description['index']
        try:
            out = lt_linear(x, w, bias, algo)
            torch.cuda.synchronize()
            diff = float((out - reference).abs().max())
            row['max_abs_diff'] = diff
            row['ok'] = diff <= tolerance  # False for NaN too
            if row['ok']:
                row['median_us'] = time_in_graph(lambda: lt_linear(x, w, bias, algo), repeats, warmups)
        except RuntimeError as error:
            row['ok'] = False
            row['error'] = str(error).splitlines()[0]
        rows.append(row)
    if 'cutlass' in active_gemm_backends():
        rows.extend(time_cutlass_rows(x, w, bias, reference, tolerance, repeats, warmups, device))

    chosen_index, chosen_us = choose(default_us, rows)
    key = shape_key(device, shape, mode, search='heuristic')
    entry = dict(m=shape.m, n=shape.n, k=shape.k, has_bias=shape.has_bias, default_us=default_us,
                 tolerance=tolerance, candidate_count=len(rows), candidates=rows,
                 chosen_index=chosen_index, chosen_us=chosen_us, speedup=default_us / chosen_us, tune_mode=mode)
    if mode == 'sustained':
        def default_call():
            return F.linear(x, w, bias)

        calls = {TORCH_DEFAULT: default_call}
        for row in rows:
            if row.get('median_us') is None:
                continue
            if is_cutlass_index(row['index']):
                calls[row['index']] = candidate_call(x, w, bias, row['index'])
            else:
                calls[row['index']] = functools.partial(lt_linear, x, w, bias, row['index'])
        sustained_retime(entry, rows, calls, device, heater)
    entry['backend'] = choice_backend(entry['chosen_index'])
    entry['choice_source'] = 'tuned'
    if mismatch is not None:
        entry['table_mismatch'] = mismatch
    _CHOICES[key] = entry['chosen_index']
    _ENTRIES[key] = entry
    record_choice(shape, device, mode, entry, descriptions, source, replace=mismatch is not None)
    return entry


# --------------------------------------------------------------------------------------------------
# I14: exactness gate and tuning of the bias + GELU epilogue
# --------------------------------------------------------------------------------------------------

def gelu_probe_problem(shape, device):
    """(x, w, bias) of `shape` whose GEMM is exact in FP32.

    Only column 0 of x and w is non-zero and w[:, 0] = 1, so every algorithm computes x[:, 0] + bias
    with one rounding. The pre-activations cover [-GELU_PROBE_RANGE, GELU_PROBE_RANGE] densely, so the
    error against exact GELU measures only the epilogue's GELU formula.
    """
    x = torch.zeros(shape.m, shape.k, device=device)
    x[:, 0] = torch.linspace(-GELU_PROBE_RANGE, GELU_PROBE_RANGE, shape.m, device=device)
    w = torch.zeros(shape.n, shape.k, device=device)
    w[:, 0] = 1.0
    step = 2.0 * GELU_PROBE_RANGE / max(shape.m - 1, 1)
    bias = torch.linspace(-0.5 * step, 0.5 * step, shape.n, device=device)
    return x, w, bias


def gelu_errors(out, reference, tanh_reference):
    """(max abs error, max relative error, max abs difference to the tanh-approximate GELU) of `out`."""
    diff = (out - reference).abs()
    max_abs = float(diff.max())
    scale = reference.abs().clamp(min=GELU_REL_FLOOR)
    max_rel = float((diff / scale).max())
    vs_tanh = float((out - tanh_reference).abs().max())
    return max_abs, max_rel, vs_tanh


def gelu_check_rows(x, w, bias, runs):
    """The gate's rows for `runs` on (x, w, bias), compared with exact F.gelu(F.linear(x, w, bias)).

    runs: [(candidate index, call that returns that candidate's output)]. One row per run: index,
    max_abs, max_rel, max_abs_vs_tanh (or error).
    """
    pre = F.linear(x, w, bias)
    reference = F.gelu(pre)                         # exact erf GELU (approximate='none')
    tanh_reference = F.gelu(pre, approximate='tanh')
    rows = []
    for index, run in runs:
        try:
            out = run()
            torch.cuda.synchronize()
        except RuntimeError as error:
            rows.append(dict(index=index, error=str(error).splitlines()[0]))
            continue
        max_abs, max_rel, vs_tanh = gelu_errors(out, reference, tanh_reference)
        rows.append(dict(index=index, max_abs=max_abs, max_rel=max_rel, max_abs_vs_tanh=vs_tanh))
    return rows


def check_gelu_candidates(shape, x, w, bias, device):
    """Every GELU-epilogue candidate of `shape` on (x, w, bias) vs the exact F.gelu(F.linear(x, w, bias)).

    Returns one row per candidate: index, max_abs, max_rel, max_abs_vs_tanh (or error).
    """
    runs = []
    for description in candidates(shape, device):
        algo = description['index']
        runs.append((algo, functools.partial(lt_linear, x, w, bias, algo, EPILOGUE_GELU_BIAS)))
    return gelu_check_rows(x, w, bias, runs)


def check_cutlass_gelu_candidates(shape, x, w, bias, device):
    """Every CUTLASS GELU kernel on (x, w, bias) vs exact F.gelu(F.linear(x, w, bias)) (T10).

    Rows like check_gelu_candidates, indexed by choice index (CUTLASS_OFFSET + GELU kernel).
    """
    runs = []
    for description in cutlass_gelu_descriptions(device):
        index = cutlass_choice_index(description['index'])
        runs.append((index, functools.partial(cutlass_gelu_call, x, w, bias, index)))
    return gelu_check_rows(x, w, bias, runs)


def check_shape_with(check, shape, sample, device):
    """(probe rows, model rows, max |x| of the model input) of one GELU shape, using `check`.

    probe: `check` on gelu_probe_problem (the GELU formula alone).
    model: `check` on the recorded model input (x, weight, bias).
    """
    x, w, bias = sample
    x = x.to(device).contiguous()
    w = w.to(device).contiguous()
    bias = bias.to(device).contiguous()
    probe_x, probe_w, probe_bias = gelu_probe_problem(shape, device)
    probe_rows = check(shape, probe_x, probe_w, probe_bias, device)
    model_rows = check(shape, x, w, bias, device)
    return probe_rows, model_rows, float(x.abs().max())


def check_gelu_shape(shape, sample, device):
    """(probe rows, model rows, max |x| of the model input) of one GELU shape's cuBLASLt candidates for gelu_gate."""
    return check_shape_with(check_gelu_candidates, shape, sample, device)


def check_cutlass_gelu_shape(shape, sample, device):
    """T10: check_gelu_shape for the CUTLASS GELU kernels."""
    return check_shape_with(check_cutlass_gelu_candidates, shape, sample, device)


def max_of(rows, key):
    """Max of row[key] over the rows that have it (None when no row has it). NaN stays NaN."""
    values = []
    for row in rows:
        if row.get(key) is not None:
            values.append(row[key])
    if not values:
        return None
    worst = values[0]
    for value in values[1:]:
        if value != value or value > worst:  # value != value: NaN
            worst = value
    return worst


def is_exact(row):
    """True when a check_gelu_candidates row ran and its max abs error is within GELU_EXACT_TOL."""
    value = row.get('max_abs')
    if value is None:
        return False
    return value <= GELU_EXACT_TOL  # False for NaN too


def gelu_verdict(checks, has_samples, what):
    """The gate's verdict on one set of GELU-epilogue candidates (cuBLASLt or CUTLASS).

    checks: [(GELU GemmShape, probe rows, model rows, max |x|)], one per sampled shape. A candidate is
    exact when both its max abs errors are <= GELU_EXACT_TOL. The verdict passes only when every
    candidate is exact on the probe and every shape has at least one candidate exact on both.
    Returns a JSON-ready dict with exact, reason, the worst errors, exact_candidates and per-shape rows.
    """
    shape_rows = []
    exact_candidates = {}
    probe_rows_all = []
    model_rows_all = []
    reasons = []
    for shape, probe_rows, model_rows, input_max_abs in checks:
        probe_rows_all.extend(probe_rows)
        model_rows_all.extend(model_rows)

        exact = []
        for probe_row, model_row in zip(probe_rows, model_rows):
            if is_exact(probe_row) and is_exact(model_row):
                exact.append(probe_row['index'])
        name = shape_name(shape._asdict())
        exact_candidates[name] = exact
        best_model_abs = None
        for row in model_rows:
            value = row.get('max_abs')
            if value is not None and (best_model_abs is None or value < best_model_abs):
                best_model_abs = value
        shape_rows.append(dict(
            shape=name,
            candidate_count=len(probe_rows),
            exact_count=len(exact),
            probe_max_abs=max_of(probe_rows, 'max_abs'),
            probe_max_abs_vs_tanh=max_of(probe_rows, 'max_abs_vs_tanh'),
            model_max_abs=max_of(model_rows, 'max_abs'),
            model_max_rel=max_of(model_rows, 'max_rel'),
            model_best_max_abs=best_model_abs,
            model_input_max_abs=input_max_abs,
            probe=probe_rows,
            model=model_rows,
        ))
        if not exact:
            reasons.append(f'{name}: no candidate within {GELU_EXACT_TOL:.0e} on the probe and the model inputs')

    probe_max_abs = max_of(probe_rows_all, 'max_abs')
    probe_vs_tanh = max_of(probe_rows_all, 'max_abs_vs_tanh')
    if not has_samples:
        reasons.insert(0, 'no model inputs to check the GELU epilogue on (gelu_sampling recorded nothing)')
    elif probe_max_abs is None:
        reasons.insert(0, f'no {what} ran')
    elif not probe_max_abs <= GELU_EXACT_TOL:
        reasons.insert(0, f'probe max abs error {probe_max_abs:.3e} > {GELU_EXACT_TOL:.0e}: the epilogue is not '
                          f'the exact erf GELU (max abs difference to the tanh approximation {probe_vs_tanh:.3e})')
    exact = not reasons
    return dict(
        exact=exact,
        reason='; '.join(reasons) if reasons else None,
        tolerance=GELU_EXACT_TOL,
        probe_range=GELU_PROBE_RANGE,
        rel_floor=GELU_REL_FLOOR,
        probe_max_abs=probe_max_abs,
        probe_max_abs_vs_tanh=probe_vs_tanh,
        max_abs=max_of(model_rows_all, 'max_abs'),
        max_rel=max_of(model_rows_all, 'max_rel'),
        exact_candidates=exact_candidates,
        shapes=shape_rows,
    )


def gelu_gate(samples, device=None):
    """Check whether fused GELU epilogues match PyTorch's exact erf GELU (I14). GPU, eager.

    samples: {GELU GemmShape: (x, weight, bias)}, real inputs recorded by gelu_sampling. Every
    candidate runs on an exact-GEMM probe (the GELU formula alone) and on the model inputs, against
    F.gelu(F.linear(x, w, b), approximate='none'). If the verdict fails, every GELU shape falls back
    to the bias GEMM plus a separate GELU. cuBLASLt's GELU_BIAS epilogue uses the tanh approximation
    and is refused. With 'cutlass' in the backend set, the CUTLASS GELU kernels get their own verdict
    in gate['cutlass']. Returns a JSON-ready dict, also kept per device for the tuning report.
    """
    check_strict_fp32()
    index = device_index(device)
    device = torch.device(f'cuda:{index}')
    checks = []
    cutlass_checks = []
    with torch.inference_mode():
        for shape in sorted(samples):
            shape = GemmShape(*shape)
            if not shape.gelu:
                raise ValueError(f'lt_gemm.gelu_gate: {shape} is not a GELU-epilogue shape')
            probe_rows, model_rows, input_max_abs = check_gelu_shape(shape, samples[shape], device)
            checks.append((shape, probe_rows, model_rows, input_max_abs))
        if 'cutlass' in active_gemm_backends():
            for shape, _, _, _ in checks:
                probe_rows, model_rows, input_max_abs = check_cutlass_gelu_shape(shape, samples[shape], device)
                cutlass_checks.append((shape, probe_rows, model_rows, input_max_abs))
    gate = gelu_verdict(checks, bool(samples), 'GELU-epilogue candidate')
    gate['cutlass'] = None
    if 'cutlass' in active_gemm_backends():
        gate['cutlass'] = gelu_verdict(cutlass_checks, bool(samples), 'CUTLASS GELU kernel')
    _GELU_GATES[index] = gate
    return gate


def gate_errors(verdict, shape):
    """{candidate index: dict(gate_probe_max_abs, gate_model_max_abs)} of `shape` in a gate verdict.

    {} when the verdict is None or has no row for the shape.
    """
    errors = {}
    if verdict is None:
        return errors
    name = shape_name(GemmShape(*shape)._asdict())
    for shape_row in verdict.get('shapes', []):
        if shape_row.get('shape') != name:
            continue
        for row in shape_row.get('probe', []):
            errors[row['index']] = dict(gate_probe_max_abs=row.get('max_abs'), gate_model_max_abs=None)
        for row in shape_row.get('model', []):
            if row['index'] not in errors:
                errors[row['index']] = dict(gate_probe_max_abs=None, gate_model_max_abs=None)
            errors[row['index']]['gate_model_max_abs'] = row.get('max_abs')
    return errors


def gelu_gate_summary(gate):
    """The headline numbers of a gelu_gate result (no per-candidate rows). T10: plus 'cutlass', the same numbers of
    the CUTLASS verdict, when the gate has one."""
    if gate is None:
        return None
    keys = ('exact', 'reason', 'tolerance', 'probe_max_abs', 'probe_max_abs_vs_tanh', 'max_abs', 'max_rel')
    summary = {}
    for key in keys:
        summary[key] = gate.get(key)
    if gate.get('cutlass') is not None:
        cutlass_summary = {}
        for key in keys:
            cutlass_summary[key] = gate['cutlass'].get(key)
        summary['cutlass'] = cutlass_summary
    return summary


def gelu_autotune(shape, gate, repeats=DEFAULT_REPEATS, warmups=DEFAULT_WARMUPS, device=None, seed=0,
                  tune_mode=None, heater=None, from_table=True, source=None):
    """lt_autotune for a GELU-epilogue shape (I14); remembers the choice.

    The default (TORCH_DEFAULT) is the unfused path: the bias twin's tuned GEMM plus a separate exact
    GELU. Only fused candidates the gate found exact are checked and timed; if the gate refused, the
    choice is the default. tune_mode, from_table and source work as in lt_autotune. With 'cutlass' in
    the backend set, the CUTLASS GELU kernels are candidates too, behind the gate's CUTLASS verdict.
    """
    mode = resolve_tune_mode(tune_mode)
    # The default path calls `linear`, which reads the bias twin's choice in the active tune mode.
    # GELU shapes are only tuned with the heuristic search.
    with using_tune_mode(mode), search_mode('heuristic'):
        return gelu_autotune_in_mode(shape, gate, repeats, warmups, device, seed, mode, heater, from_table, source)


def gelu_autotune_in_mode(shape, gate, repeats, warmups, device, seed, mode, heater, from_table=True,
                          source=None):
    """gelu_autotune with `mode` already the active tune mode."""
    check_strict_fp32()
    index = device_index(device)
    device = torch.device(f'cuda:{index}')
    shape = GemmShape(*shape)
    twin = bias_twin(shape)
    twin_entry = _ENTRIES.get(shape_key(device, twin, mode, search='heuristic'))
    if twin_entry is None:
        twin_entry = lt_autotune(twin, repeats=repeats, warmups=warmups, device=device, seed=seed, tune_mode=mode,
                                 heater=heater, from_table=from_table, source=source)
    mismatch = None
    if from_table:
        hit, mismatch = table_lookup(shape, device, mode, gate=gate, twin_entry=twin_entry, seed=seed)
        if hit is not None:
            return hit
    x, w, bias = random_problem(twin, device, seed)
    reference = F.gelu(F.linear(x, w, bias))
    tolerance = tolerance_of(reference)
    default_us = time_in_graph(lambda: F.gelu(linear(x, w, bias)), repeats, warmups)

    refusal, allowed = gelu_refusal(gate, shape)
    descriptions = []
    rows = []
    if refusal is None:
        descriptions = candidates(shape, device)
        errors = gate_errors(gate, shape)
        for description in descriptions:
            row = dict(description)
            algo = description['index']
            row.update(errors.get(algo, {}))
            if algo not in allowed:
                row['ok'] = False
                row['error'] = 'not exact on the gate inputs'
                rows.append(row)
                continue
            try:
                out = lt_linear(x, w, bias, algo, EPILOGUE_GELU_BIAS)
                torch.cuda.synchronize()
                diff = float((out - reference).abs().max())
                row['max_abs_diff'] = diff
                row['ok'] = diff <= tolerance  # False for NaN too
                if row['ok']:
                    row['median_us'] = time_in_graph(lambda: lt_linear(x, w, bias, algo, EPILOGUE_GELU_BIAS),
                                                     repeats, warmups)
            except RuntimeError as error:
                row['ok'] = False
                row['error'] = str(error).splitlines()[0]
            rows.append(row)
    cutlass_refusal = None
    if 'cutlass' in active_gemm_backends():
        cutlass_refusal, cutlass_allowed = cutlass_gelu_refusal(gate, shape)
        if cutlass_refusal is None:
            rows.extend(time_cutlass_gelu_rows(shape, gate, cutlass_allowed, x, w, bias, reference, tolerance,
                                               repeats, warmups, device))

    chosen_index, chosen_us = choose(default_us, rows)
    key = shape_key(device, shape, mode, search='heuristic')
    entry = dict(m=shape.m, n=shape.n, k=shape.k, has_bias=True, gelu=True, epilogue='gelu_bias',
                 default_us=default_us, tolerance=tolerance, candidate_count=len(rows), candidates=rows,
                 chosen_index=chosen_index, chosen_us=chosen_us, speedup=default_us / chosen_us,
                 refused=refusal is not None, refusal=refusal,
                 bias_choice=twin_entry['chosen_index'], bias_us=twin_entry['chosen_us'], tune_mode=mode)
    if 'cutlass' in active_gemm_backends():
        entry['cutlass_refused'] = cutlass_refusal is not None
        entry['cutlass_refusal'] = cutlass_refusal
    if mode == 'sustained':
        def default_call():
            return F.gelu(linear(x, w, bias))

        calls = {TORCH_DEFAULT: default_call}
        for row in rows:
            if row.get('median_us') is not None:
                calls[row['index']] = candidate_call(x, w, bias, row['index'], EPILOGUE_GELU_BIAS)
        sustained_retime(entry, rows, calls, device, heater)
    entry['backend'] = choice_backend(entry['chosen_index'])
    entry['choice_source'] = 'tuned'
    if mismatch is not None:
        entry['table_mismatch'] = mismatch
    _CHOICES[key] = entry['chosen_index']
    _ENTRIES[key] = entry
    record_choice(shape, device, mode, entry, descriptions, source, replace=mismatch is not None)
    return entry


def time_cutlass_gelu_rows(shape, gate, allowed, x, w, bias, reference, tolerance, repeats, warmups, device):
    """Check and burst-time the CUTLASS GELU kernels of a shape, as candidate rows (T10).

    Only for a shape whose CUTLASS verdict passed. A kernel the gate did not find exact gets ok False
    and is never run. The others are checked on the random problem and timed when they pass.
    """
    errors = gate_errors(gate.get('cutlass'), shape)
    rows = []
    for description in cutlass_gelu_descriptions(device):
        row = dict(description)
        kernel = description['index']
        index = cutlass_choice_index(kernel)
        row['index'] = index
        row['kernel_index'] = kernel
        row['backend'] = 'cutlass'
        row.update(errors.get(index, {}))
        if index not in allowed:
            row['ok'] = False
            row['error'] = 'not exact on the gate inputs'
            rows.append(row)
            continue
        try:
            out = cutlass_gelu_call(x, w, bias, index)
            torch.cuda.synchronize()
            diff = float((out - reference).abs().max())
            row['max_abs_diff'] = diff
            row['ok'] = diff <= tolerance  # False for NaN too
            if row['ok']:
                call = candidate_call(x, w, bias, index, EPILOGUE_GELU_BIAS)
                row['median_us'] = time_in_graph(call, repeats, warmups)
        except RuntimeError as error:
            row['ok'] = False
            row['error'] = str(error).splitlines()[0]
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------------
# I18: exhaustive search (hand-built cuBLASLt configurations, not only the heuristic's 7-8)
# --------------------------------------------------------------------------------------------------

def search_params(search, shape):
    """{max_candidates, max_checks, even} of the exhaustive list that `search` uses for `shape`.

    'exhaustive' (I18) uses EXHAUSTIVE_* limits. 'exhaustive_wide' (I19) uses the WIDE_* limits and
    even order for M <= WIDE_MAX_ROWS, and the 'exhaustive' parameters for wider shapes.
    """
    if search not in EXHAUSTIVE_SEARCHES:
        raise ValueError(f'lt_gemm: {search!r} is not an exhaustive search mode {EXHAUSTIVE_SEARCHES}')
    shape = GemmShape(*shape)
    if search == 'exhaustive_wide' and int(shape.m) <= WIDE_MAX_ROWS:
        return dict(max_candidates=WIDE_MAX_CANDIDATES, max_checks=WIDE_MAX_CHECKS, even=True)
    return dict(max_candidates=EXHAUSTIVE_MAX_CANDIDATES, max_checks=EXHAUSTIVE_MAX_CHECKS, even=False)


def exhaustive_candidates(shape, device=None, max_candidates=EXHAUSTIVE_MAX_CANDIDATES,
                          max_checks=EXHAUSTIVE_MAX_CHECKS, even=False):
    """(descriptions, heuristic_count, enumeration stats) of the exhaustive list of `shape`.

    The heuristic's descriptions come first, with the same table indices as `candidates`; a
    configuration it returns twice is listed once. Then come the hand-built configurations. Each
    description carries its table 'index', which may differ from its list position (use
    description_of). Each list is built once per process. even: algorithm ids take turns by added
    configuration instead of by check.
    """
    ensure_workspace(device)
    extension = load_extension()
    m = int(shape.m)
    n = int(shape.n)
    k = int(shape.k)
    epilogue = epilogue_of(shape)
    result = extension.lt_candidates_exhaustive(m, n, k, epilogue, int(max_candidates), int(max_checks), bool(even),
                                                device_index(device))
    descriptions = list(result['candidates'])
    heuristic_count = int(result['heuristic_count'])
    stats = dict(result['stats'])
    limit = max(int(max_candidates), heuristic_count)
    descriptions = descriptions[:limit]
    return descriptions, heuristic_count, stats


def config_of(description):
    """{algo_id, tile, stages, splitk, reduction, swizzle, custom} of a candidate description."""
    config = {}
    for field in CONFIG_FIELDS:
        config[field] = int(description[field])
    return config


def description_of(descriptions, index):
    """The description with table index `index`, or None."""
    for description in descriptions:
        if description['index'] == index:
            return description
    return None


def find_config(descriptions, config):
    """Index of the first description with this configuration, or None."""
    for description in descriptions:
        if config_of(description) == config:
            return description['index']
    return None


def config_label(config):
    """Short text of a configuration (None: F.linear)."""
    if config is None:
        return 'F.linear'
    return (f"algo {config['algo_id']} tile {config['tile']} stages {config['stages']} splitK {config['splitk']} "
            f"red {config['reduction']} swizzle {config['swizzle']} custom {config['custom']}")


def check_problem(shape, device, seed):
    """(x, w, bias, F.linear reference, tolerance) of a random problem; the tolerance rule of lt_autotune."""
    x, w, bias = random_problem(shape, device, seed)
    reference = F.linear(x, w, bias)
    tolerance = TOLERANCE * max(1.0, float(reference.abs().max()))
    return x, w, bias, reference, tolerance


def passes_check(algo, problem):
    """True when algorithm `algo` runs and max |lt_linear - F.linear| <= the problem's tolerance (False for NaN)."""
    x, w, bias, reference, tolerance = problem
    try:
        out = lt_linear(x, w, bias, algo)
        torch.cuda.synchronize()
    except RuntimeError:
        return False
    diff = float((out - reference).abs().max())
    return diff <= tolerance


def first_pass(descriptions, problem, repeats, warmups):
    """Check every candidate on `problem` and time the correct ones (first_us). One row per candidate."""
    x, w, bias, reference, tolerance = problem
    rows = []
    for description in descriptions:
        if len(rows) > 0 and len(rows) % EXHAUSTIVE_EMPTY_CACHE_EVERY == 0:
            torch.cuda.empty_cache()  # each timing graph had its own memory pool
        row = dict(description)
        algo = description['index']
        try:
            out = lt_linear(x, w, bias, algo)
            torch.cuda.synchronize()
            diff = float((out - reference).abs().max())
            row['max_abs_diff'] = diff
            row['ok'] = diff <= tolerance  # False for NaN too
            if row['ok']:
                row['first_us'] = time_in_graph(lambda: lt_linear(x, w, bias, algo), repeats, warmups)
        except RuntimeError as error:
            row['ok'] = False
            row['error'] = str(error).splitlines()[0]
        rows.append(row)
    return rows


def ranked_rows(rows):
    """The rows that passed the first check and were timed, fastest first (ties: lower index first)."""
    timed = []
    for row in rows:
        if row.get('ok') and row.get('first_us') is not None:
            timed.append(row)
    timed.sort(key=lambda row: (row['first_us'], row['index']))
    return timed


def pick_finalists(rows, heuristic_count, top, second_check):
    """The finalists of a first pass: the `top` fastest rows that also pass second_check(index), plus the fastest
    heuristic row (index < heuristic_count) that passes it. Sets row['second_ok'] on every row it checks."""
    finalists = []
    chosen = set()
    for row in ranked_rows(rows):
        if len(finalists) >= top:
            break
        row['second_ok'] = second_check(row['index'])
        if row['second_ok']:
            finalists.append(row)
            chosen.add(row['index'])
    for row in ranked_rows(rows):
        if row['index'] >= heuristic_count:
            continue
        if row['index'] in chosen:
            break  # the fastest correct heuristic row is already a finalist
        if 'second_ok' not in row:
            row['second_ok'] = second_check(row['index'])
        if row['second_ok']:
            finalists.append(row)
            break
    return finalists


def final_pass(finalists, problem, repeats, warmups):
    """Re-time the finalists (final_us) with more replays. Returns rows for `choose`: index, ok, median_us."""
    x, w, bias, _, _ = problem
    final_rows = []
    for row in finalists:
        algo = row['index']
        try:
            row['final_us'] = time_in_graph(lambda: lt_linear(x, w, bias, algo), repeats, warmups)
        except RuntimeError as error:
            row['final_error'] = str(error).splitlines()[0]
            continue
        final_rows.append(dict(index=algo, ok=True, median_us=row['final_us']))
    return final_rows


def best_final(final_rows, below=None):
    """(index, us) of the fastest final row (only indices < below when given), or (None, None)."""
    best = None
    for row in final_rows:
        if below is not None and row['index'] >= below:
            continue
        if best is None or row['median_us'] < best['median_us']:
            best = row
    if best is None:
        return None, None
    return best['index'], best['median_us']


def search_shape(shape, device, problem, second, max_candidates, first_repeats, first_warmups, top, final_repeats,
                 final_warmups, max_checks=EXHAUSTIVE_MAX_CHECKS, even=False, search='exhaustive'):
    """The exhaustive search of one shape (steps 1-4 of exhaustive_autotune) -> report entry."""
    start = time.perf_counter()
    descriptions, heuristic_count, stats = exhaustive_candidates(shape, device, max_candidates, max_checks, even)
    enumerate_seconds = time.perf_counter() - start

    rows = first_pass(descriptions, problem, first_repeats, first_warmups)
    finalists = pick_finalists(rows, heuristic_count, top, lambda algo: passes_check(algo, second))
    final_rows = final_pass(finalists, problem, final_repeats, final_warmups)
    x, w, bias, _, tolerance = problem
    default_us = time_in_graph(lambda: F.linear(x, w, bias), final_repeats, final_warmups)
    chosen_index, chosen_us = choose(default_us, final_rows)
    torch.cuda.empty_cache()  # the timing graphs' private memory pools

    best_index, best_us = best_final(final_rows)
    heuristic_best_index, heuristic_best_us = best_final(final_rows, below=heuristic_count)
    chosen_config = None
    if chosen_index != TORCH_DEFAULT:
        chosen_config = config_of(description_of(descriptions, chosen_index))
    finalist_indices = []
    for row in finalists:
        finalist_indices.append(row['index'])
    return dict(m=shape.m, n=shape.n, k=shape.k, has_bias=shape.has_bias, search=search,
                default_us=default_us, tolerance=tolerance, candidate_count=len(rows), heuristic_count=heuristic_count,
                max_candidates=max_candidates, max_checks=max_checks, even=even, enumeration=stats,
                enumerate_seconds=enumerate_seconds,
                first_repeats=first_repeats, final_repeats=final_repeats, top=top, finalists=finalist_indices,
                best_index=best_index, best_us=best_us, heuristic_best_index=heuristic_best_index,
                heuristic_best_us=heuristic_best_us, chosen_index=chosen_index, chosen_us=chosen_us,
                chosen_config=chosen_config, speedup=default_us / chosen_us, from_cache=False, candidates=rows)


# Entry fields that go into the cache file (everything but the per-candidate rows).
CACHE_FIELDS = ('default_us', 'tolerance', 'candidate_count', 'heuristic_count', 'max_candidates', 'max_checks',
                'even', 'enumeration', 'first_repeats', 'final_repeats', 'top', 'best_us', 'heuristic_best_us',
                'chosen_index', 'chosen_us', 'chosen_config', 'speedup')


def cache_record(entry):
    """The cache-file record of an exhaustive entry."""
    record = {}
    for field in CACHE_FIELDS:
        record[field] = entry.get(field)
    record['date_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return record


def entry_from_cache(shape, record, device, max_candidates, problem, second, max_checks=EXHAUSTIVE_MAX_CHECKS,
                     even=False, search='exhaustive'):
    """The exhaustive entry of `shape` from a cache record, or None when it cannot be reused.

    F.linear (TORCH_DEFAULT) is reused as it is. A cuBLASLt configuration must be in this process's exhaustive list
    of the same parameters (its index here may differ) and pass the check on both problems again.
    """
    cached_index = record.get('chosen_index')
    if cached_index is None:
        return None
    index = TORCH_DEFAULT
    if cached_index != TORCH_DEFAULT:
        config = record.get('chosen_config')
        if config is None:
            return None
        descriptions, _, _ = exhaustive_candidates(shape, device, max_candidates, max_checks, even)
        index = find_config(descriptions, config)
        if index is None:
            return None
        if not passes_check(index, problem):
            return None
        if not passes_check(index, second):
            return None
    entry = dict(record)
    entry.update(m=shape.m, n=shape.n, k=shape.k, has_bias=shape.has_bias, search=search, chosen_index=index,
                 from_cache=True, candidates=[])
    return entry


def exhaustive_cache_path():
    """The exhaustive search cache file: $LEWM_LT_REPORT_DIR/lt_exhaustive_cache.json (or ~/.cache/...)."""
    return os.path.join(report_directory(), EXHAUSTIVE_CACHE_NAME)


def exhaustive_cache_key(gpu, cublaslt_version, shape, max_candidates, max_checks=EXHAUSTIVE_MAX_CHECKS, even=False):
    """Cache key: GPU name, torch and cuBLASLt versions, shape + epilogue (shape_name) and the list parameters
    (max_candidates, max_checks and the order), so lists with different caps never share a choice."""
    shape = GemmShape(*shape)
    name = shape_name(shape._asdict())
    order = 'round_robin'
    if even:
        order = 'even'
    return (f'{gpu}|torch {torch.__version__}|cublasLt {cublaslt_version}|{name}|max {max_candidates}'
            f'|checks {max_checks}|order {order}')


def load_exhaustive_cache(path):
    """{key: record} of a cache file; {} when it is missing, unreadable or of another version."""
    try:
        with open(path) as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    if data.get('version') != EXHAUSTIVE_CACHE_VERSION:
        return {}
    entries = data.get('entries')
    if not isinstance(entries, dict):
        return {}
    return entries


def store_exhaustive_cache(path, key, record):
    """Add or replace one record of a cache file (read, update, write a temporary file, rename)."""
    entries = load_exhaustive_cache(path)
    entries[key] = record
    data = dict(version=EXHAUSTIVE_CACHE_VERSION, entries=entries)
    directory = os.path.dirname(str(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = f'{path}.{os.getpid()}.tmp'
    with open(temporary, 'w') as handle:
        json.dump(data, handle, indent=2)
        handle.write('\n')
    os.replace(temporary, path)


def exhaustive_description(description):
    """A candidate description without its table 'index' (the index depends on the order the lists were built)."""
    out = dict(description)
    out.pop('index', None)
    return out


def exhaustive_table_key(shape, search):
    """T08 key of an exhaustive choice: tune mode 'burst', the default backends and '|search=<search>'."""
    return choice_key(shape, DEFAULT_TUNE_MODE, DEFAULT_GEMM_BACKENDS, search)


def exhaustive_choice_problem(shape, stored, device, list_params, problem, second):
    """Check a stored exhaustive choice: returns (reason or None, index here, list size).

    TORCH_DEFAULT is used as it is. A cuBLASLt configuration must come from a list with the same
    parameters, be found in this process's list by its config (the index may differ), have the stored
    description and pass the check on both random problems.
    """
    index = int(stored['index'])
    if index == TORCH_DEFAULT:
        return None, TORCH_DEFAULT, 0
    if is_cutlass_index(index):
        kernel = index - CUTLASS_OFFSET
        return f'stored CUTLASS kernel {kernel}, but the search has cuBLASLt configurations only', None, 0
    if stored.get('list') != list_params:
        return f"stored from the list {stored.get('list')}, this search builds {list_params}", None, 0
    config = stored.get('config')
    if not isinstance(config, dict) or not isinstance(stored.get('candidate'), dict):
        return 'no stored configuration and description', None, 0
    descriptions, _, _ = exhaustive_candidates(shape, device, list_params['max_candidates'],
                                               list_params['max_checks'], list_params['even'])
    count = len(descriptions)
    index = find_config(descriptions, config)
    if index is None:
        return f'configuration [{config_label(config)}] is not in the current list', None, count
    current = exhaustive_description(description_of(descriptions, index))
    stored_description = exhaustive_description(stored['candidate'])
    if stored_description != current:
        reason = f'configuration [{config_label(config)}] changed: stored {stored_description}, now {current}'
        return reason, None, count
    if not passes_check(index, problem):
        return f'configuration [{config_label(config)}] fails the check', None, count
    if not passes_check(index, second):
        return f'configuration [{config_label(config)}] fails the check on the second problem', None, count
    return None, index, count


def exhaustive_table_lookup(shape, device, search, list_params, problem, second):
    """The exhaustive entry of `shape` from the active choice table, without any timing.

    Returns (entry, None) on a usable hit, (None, reason) when the stored choice cannot be used (the
    caller searches again and replaces it), and (None, None) when there is no table or no entry.
    """
    table = active_choice_table(device)
    if table is None:
        return None, None
    shape = GemmShape(*shape)
    key = exhaustive_table_key(shape, search)
    stored = table['choices'].get(key)
    if stored is None:
        return None, None
    reason, index, count = exhaustive_choice_problem(shape, stored, device, list_params, problem, second)
    if reason is not None:
        print(f'[lt_gemm] choice table: {key} is searched again: {reason}', flush=True)
        return None, reason
    default_us = float(stored['default_us'])
    chosen_us = float(stored['chosen_us'])
    config = None
    if index != TORCH_DEFAULT:
        config = dict(stored['config'])
    entry = dict(m=shape.m, n=shape.n, k=shape.k, has_bias=shape.has_bias, search=search, default_us=default_us,
                 tolerance=problem[4], candidate_count=count, heuristic_count=None,
                 max_candidates=list_params['max_candidates'], max_checks=list_params['max_checks'],
                 even=list_params['even'], chosen_index=index, chosen_us=chosen_us, chosen_config=config,
                 speedup=default_us / chosen_us, from_cache=False, candidates=[], choice_source='table',
                 table_source=stored.get('source'))
    return entry, None


def record_exhaustive_choice(shape, device, search, entry, list_params, source, replace=False):
    """Put an exhaustive entry into the active choice table (nothing happens without a table).

    A shape already in the table keeps its stored choice unless replace=True. A cuBLASLt choice stores
    its description, its configuration and the parameters of its list, which is enough to rebuild and
    re-check it in another process.
    """
    table = active_choice_table(device)
    if table is None:
        return
    key = exhaustive_table_key(shape, search)
    if key in table['choices'] and not replace:
        return
    index = int(entry['chosen_index'])
    candidate = None
    config = None
    if index != TORCH_DEFAULT:
        descriptions, _, _ = exhaustive_candidates(shape, device, list_params['max_candidates'],
                                                   list_params['max_checks'], list_params['even'])
        candidate = dict(description_of(descriptions, index))
        config = config_of(candidate)
    if source is None:
        source = 'direct exhaustive_autotune call'
    stored = dict(index=index, candidate=candidate, chosen_us=float(entry['chosen_us']),
                  default_us=float(entry['default_us']), source=str(source), search=search, config=config,
                  list=dict(list_params))
    table['choices'][key] = stored


def cutlass_passes_check(index, problem):
    """I41: True when CUTLASS choice `index` runs and max |out - F.linear| <= the problem's tolerance (passes_check
    for a CUTLASS kernel; False for NaN)."""
    x, w, bias, reference, tolerance = problem
    try:
        out = cutlass_call(x, w, bias, index)
        torch.cuda.synchronize()
    except RuntimeError:
        return False
    diff = float((out - reference).abs().max())
    return diff <= tolerance


def exhaustive_cutlass_round(entry, problem, second, repeats, warmups, device, min_gain=MIN_GAIN):
    """Compare the exhaustive search's choice with every CUTLASS kernel (I41). Changes `entry` in place.

    The search's choice is re-timed next to every CUTLASS kernel that passes the check on both random
    problems. The fastest kernel replaces it only when it wins by min_gain. entry['cutlass'] holds the
    details; a CUTLASS choice keeps the search's choice in entry['exhaustive_index' / 'exhaustive_config'].
    """
    x, w, bias, reference, tolerance = problem
    existing_index = entry['chosen_index']
    if existing_index == TORCH_DEFAULT:
        existing_call = functools.partial(F.linear, x, w, bias)
    else:
        existing_call = functools.partial(lt_linear, x, w, bias, existing_index)
    existing_us = time_in_graph(existing_call, repeats, warmups)

    rows = time_cutlass_rows(x, w, bias, reference, tolerance, repeats, warmups, device)
    usable = []
    for row in rows:
        if not row.get('ok'):
            continue
        row['second_ok'] = cutlass_passes_check(row['index'], second)
        if row['second_ok']:
            usable.append(row)
    chosen_index, chosen_us = choose(existing_us, usable, min_gain)
    torch.cuda.empty_cache()  # the timing graphs' private memory pools

    replaced = chosen_index != TORCH_DEFAULT
    entry['cutlass'] = dict(existing_index=existing_index, existing_us=existing_us, candidates=rows,
                            chosen_index=chosen_index, chosen_us=chosen_us, replaced=replaced)
    if not replaced:
        return entry
    entry['exhaustive_index'] = existing_index
    entry['exhaustive_config'] = entry.get('chosen_config')
    entry['chosen_index'] = chosen_index
    entry['chosen_us'] = chosen_us
    entry['chosen_config'] = None
    entry['speedup'] = entry['default_us'] / chosen_us
    return entry


def exhaustive_autotune(shape, device=None, max_candidates=None,
                        first_repeats=EXHAUSTIVE_FIRST_REPEATS, first_warmups=EXHAUSTIVE_FIRST_WARMUPS,
                        top=EXHAUSTIVE_TOP, final_repeats=EXHAUSTIVE_FINAL_REPEATS,
                        final_warmups=EXHAUSTIVE_FINAL_WARMUPS, seed=0, cache_path=None, read_cache=True,
                        search='exhaustive', from_table=True, source=None):
    """Exhaustive search of one non-GELU shape; remembers the choice under search mode `search` (I18).

    1. exhaustive_candidates: the heuristic's candidates plus hand-built ones (search_params limits;
       max_candidates overrides the count, for tests).
    2. First pass: check every candidate against F.linear and time the correct ones briefly.
    3. Finalists: the `top` fastest that also pass a second problem, plus the best heuristic one,
       re-timed with final_repeats replays next to F.linear.
    4. Choose the fastest finalist if it beats F.linear by MIN_GAIN, else TORCH_DEFAULT.
    The active choice table is read first, then the cache file, and results are written back to both.
    Needs tune mode 'burst'. With 'cutlass' in the backend set, the result then goes through
    exhaustive_cutlass_round. Returns a JSON-ready entry.
    """
    check_strict_fp32()
    shape = GemmShape(*shape)
    if shape.gelu:
        raise ValueError(f'lt_gemm: the exhaustive search does not support GELU-epilogue shapes: {shape}')
    check_search_setting(search, active_tune_mode(), active_gemm_backends())
    params = search_params(search, shape)
    use_table = from_table
    if max_candidates is None:
        max_candidates = params['max_candidates']
    elif int(max_candidates) != params['max_candidates']:
        use_table = False  # another list than the mode's: not a choice of this search mode
    max_checks = params['max_checks']
    even = params['even']
    list_params = dict(max_candidates=int(max_candidates), max_checks=int(max_checks), even=bool(even))
    start = time.perf_counter()
    index = device_index(device)
    device = torch.device(f'cuda:{index}')
    extension = load_extension()
    if cache_path is None:
        cache_path = exhaustive_cache_path()
    gpu = torch.cuda.get_device_name(index)
    key = exhaustive_cache_key(gpu, int(extension.cublaslt_version), shape, max_candidates, max_checks, even)
    problem = check_problem(shape, device, seed)
    second = check_problem(shape, device, seed + 1)

    entry = None
    mismatch = None
    if use_table:
        entry, mismatch = exhaustive_table_lookup(shape, device, search, list_params, problem, second)
    if entry is None and read_cache:
        record = load_exhaustive_cache(cache_path).get(key)
        if record is not None:
            entry = entry_from_cache(shape, record, device, max_candidates, problem, second, max_checks=max_checks,
                                     even=even, search=search)
    if entry is None:
        entry = search_shape(shape, device, problem, second, max_candidates, first_repeats, first_warmups, top,
                             final_repeats, final_warmups, max_checks=max_checks, even=even, search=search)
        store_exhaustive_cache(cache_path, key, cache_record(entry))
    if entry.get('choice_source') != 'table':
        entry['choice_source'] = 'tuned'
        if mismatch is not None:
            entry['table_mismatch'] = mismatch
        if use_table:
            record_exhaustive_choice(shape, device, search, entry, list_params, source, replace=mismatch is not None)
    # The cache and choice table hold the cuBLASLt-only result. CUTLASS kernels are compared against
    # it here, fresh in every process.
    if 'cutlass' in active_gemm_backends():
        exhaustive_cutlass_round(entry, problem, second, final_repeats, final_warmups, device)
    entry['tune_mode'] = active_tune_mode()
    entry['backend'] = choice_backend(entry['chosen_index'])
    entry['cache_path'] = str(cache_path)
    entry['cache_key'] = key
    entry['search_seconds'] = time.perf_counter() - start
    origin = 'search'
    if entry['choice_source'] == 'table':
        origin = 'choice table'
    elif entry['from_cache']:
        origin = 'cache'
    chosen_label = existing_label(entry['chosen_index'], entry['chosen_config'])
    print(f"[lt_gemm] {search} {shape_name(shape._asdict())} ({origin}, {entry['search_seconds']:.1f} s): "
          f"{entry['candidate_count']} candidates, F.linear {entry['default_us']:.2f} us, chosen "
          f"{entry['chosen_us']:.2f} us [{chosen_label}]", flush=True)
    choice = shape_key(device, shape, search=search)
    _CHOICES[choice] = entry['chosen_index']
    _ENTRIES[choice] = entry
    return entry


def count_shapes(shapes):
    """{GemmShape: calls} in first-seen order."""
    counts = {}
    for shape in shapes:
        shape = GemmShape(*shape)
        counts[shape] = counts.get(shape, 0) + 1
    return counts


def weighted_totals(entries_with_calls):
    """Per-round totals of [(entry, calls)]: F.linear us, chosen us and their ratio."""
    default_total = 0.0
    chosen_total = 0.0
    for entry, calls in entries_with_calls:
        default_total += calls * entry['default_us']
        chosen_total += calls * entry['chosen_us']
    speedup = None
    if chosen_total > 0:
        speedup = default_total / chosen_total
    return dict(default_us=default_total, chosen_us=chosen_total, speedup=speedup)


def report_directory():
    """$LEWM_LT_REPORT_DIR, or ~/.cache/lewm_lt_linear/reports."""
    directory = os.environ.get(REPORT_DIR_ENV)
    if not directory:
        directory = os.path.join(os.path.expanduser('~'), '.cache', 'lewm_lt_linear', 'reports')
    return directory


def default_report_path():
    directory = report_directory()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return os.path.join(directory, f'lt_tune_{stamp}_{os.getpid()}.json')


def tune_shapes(shapes, device=None, repeats=DEFAULT_REPEATS, warmups=DEFAULT_WARMUPS, report_path=None,
                gelu_samples=None, tune_mode=None, gemm_backends=None, search='heuristic'):
    """tune_shapes_in_backends with `gemm_backends` as the active backend set (None: the current one)."""
    backends = resolve_gemm_backends_arg(gemm_backends)
    with using_gemm_backends(backends):
        return tune_shapes_in_backends(shapes, device, repeats, warmups, report_path, gelu_samples, tune_mode, search)


def tune_shapes_in_backends(shapes, device=None, repeats=DEFAULT_REPEATS, warmups=DEFAULT_WARMUPS, report_path=None,
                            gelu_samples=None, tune_mode=None, search='heuristic'):
    """Tune every distinct shape of `shapes` once per process and setting, then write a JSON report.

    `shapes` is a list with repeats (one item per call). Eager only. Shapes tuned earlier with the
    same settings reuse their entry. GELU-epilogue shapes first run gelu_gate(gelu_samples) and are
    tuned by gelu_autotune. search 'exhaustive' or 'exhaustive_wide' tunes plain shapes with
    exhaustive_autotune; repeats / warmups only apply to the heuristic search. Shapes go through the
    active choice table, and the merged table is written to $LEWM_LT_CHOICES_OUT when it is set.
    The report goes to report_path (default $LEWM_LT_REPORT_DIR or ~/.cache); its 'path' field says where.
    """
    check_strict_fp32()
    check_search(search)
    mode = resolve_tune_mode(tune_mode)
    check_search_setting(search, mode, active_gemm_backends())
    if search in EXHAUSTIVE_SEARCHES:
        for shape in count_shapes(shapes):
            if shape.gelu:
                raise ValueError(f'lt_gemm: the exhaustive search does not support GELU-epilogue shapes: {shape}')
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('lt_gemm.tune_shapes must run outside CUDA graph capture')
    start = time.perf_counter()
    counts = count_shapes(shapes)
    extension = load_extension()
    index = device_index(device)
    if report_path is None:
        report_path = default_report_path()
    source = str(report_path)  # T08: the 'source' of the choices tuned here

    has_gelu = False
    needs_gate = False
    for shape in counts:
        if shape.gelu:
            has_gelu = True
            if shape_key(device, shape, mode, search='heuristic') not in _ENTRIES:
                needs_gate = True
    gate = _GELU_GATES.get(index)
    if needs_gate:
        if gelu_samples is None:
            gelu_samples = {}
        gate = gelu_gate(gelu_samples, device=device)
        if gate['exact']:
            print(f"[lt_gemm] GELU epilogue gate PASSED: probe max abs {gate['probe_max_abs']:.3e}, model max abs "
                  f"{gate['max_abs']:.3e}, max rel {gate['max_rel']:.3e}", flush=True)
        else:
            print(f"[lt_gemm] GELU epilogue REFUSED (bias GEMM + separate GELU instead): {gate['reason']}",
                  flush=True)
        cutlass_verdict = gate.get('cutlass')
        if cutlass_verdict is not None and cutlass_verdict['exact']:
            print(f"[lt_gemm] CUTLASS GELU epilogue gate PASSED: probe max abs {cutlass_verdict['probe_max_abs']:.3e}, "
                  f"model max abs {cutlass_verdict['max_abs']:.3e}, max rel {cutlass_verdict['max_rel']:.3e}",
                  flush=True)
        elif cutlass_verdict is not None:
            print(f"[lt_gemm] CUTLASS GELU epilogue REFUSED: {cutlass_verdict['reason']}", flush=True)

    rows = []
    entries_with_calls = []
    heater = None
    if mode == 'sustained':
        heater = LazyHeater(device)  # T07 / T08: the real Heater is built at the first sustained timing
    for shape, calls in counts.items():
        key = shape_key(device, shape, mode, search=search)
        entry = _ENTRIES.get(key)
        if entry is None:
            if search in EXHAUSTIVE_SEARCHES:
                entry = exhaustive_autotune(shape, device=device, search=search, source=source)
            elif shape.gelu:
                entry = gelu_autotune(shape, gate, repeats=repeats, warmups=warmups, device=device, tune_mode=mode,
                                      heater=heater, source=source)
            else:
                entry = lt_autotune(shape, repeats=repeats, warmups=warmups, device=device, tune_mode=mode,
                                    heater=heater, source=source)
        row = dict(entry)
        row['calls'] = calls
        rows.append(row)
        entries_with_calls.append((entry, calls))
    sustained = None
    if mode == 'sustained':
        sustained = sustained_settings()
        sustained['heater_seconds'] = heater.seconds
    heater = None  # frees the heater graph and its buffers

    # T08: write the merged choice table.
    written = None
    table = active_choice_table(device)
    out_path = os.environ.get(CHOICES_OUT_ENV)
    if table is not None and out_path:
        written = write_choice_table_out(table, out_path)
    choice_table = choice_table_summary(rows, written)
    if choice_table['active']:
        where = f'written to {written}'
        if written is None:
            where = f'not written (${CHOICES_OUT_ENV} is not set)'
        print(f"[lt_gemm] choice table: {choice_table['from_table']} shapes from the table, {choice_table['tuned']} "
              f"tuned ({choice_table['retuned']} after a failed check); {where}", flush=True)
    report = dict(
        date_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(index),
        compute_type=extension.compute_type,
        cublaslt_version=int(extension.cublaslt_version),
        allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        workspace_bytes=WORKSPACE_BYTES,
        tolerance=TOLERANCE,
        min_gain=MIN_GAIN,
        repeats=repeats,
        warmups=warmups,
        graph_calls=GRAPH_CALLS,
        tune_mode=mode,
        sustained=sustained,
        tune_seconds=time.perf_counter() - start,
        aligned_copies=int(extension.aligned_copies()),
        shapes=rows,
        weighted=weighted_totals(entries_with_calls),
        gelu_gate=gate if has_gelu else None,
        choice_table=choice_table,
        gemm_backends=list(active_gemm_backends()),
        backend_counts=backend_counts(rows),
    )
    if 'cutlass' in active_gemm_backends():
        report['cutlass_version'] = CG.cutlass_version()
    if search != 'heuristic':
        report['search'] = search
        report['exhaustive_cache'] = exhaustive_cache_path()
    report['path'] = str(report_path)
    directory = os.path.dirname(str(report_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(report_path, 'w') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    return report


def backend_counts(rows):
    """{'torch': n, 'cublaslt': n, 'cutlass': n}: how many shapes (report rows) chose each backend (T09)."""
    counts = dict(torch=0, cublaslt=0, cutlass=0)
    for row in rows:
        counts[choice_backend(row['chosen_index'])] += 1
    return counts


def shape_name(row):
    bias = 'bias' if row['has_bias'] else 'nobias'
    name = f"M{row['m']}_N{row['n']}_K{row['k']}_{bias}"
    if row.get('gelu'):
        name += '_gelu'
    return name


def summarize_report(report):
    """Small JSON-ready summary of a tune_shapes report (for the runner and the benchmark JSON).

    Per shape: the choice, its source ('table' or 'tuned'), its backend and, for 'sustained' entries,
    the burst choice and mean SM clock / power. Also the backend counts, separately for GELU shapes.
    """
    chosen = {}
    for row in report['shapes']:
        chosen[shape_name(row)] = dict(index=row['chosen_index'], calls=row['calls'],
                                       default_us=round(row['default_us'], 3),
                                       chosen_us=round(row['chosen_us'], 3),
                                       candidates=row['candidate_count'],
                                       source=row.get('choice_source', 'tuned'),
                                       backend=choice_backend(row['chosen_index']))
        if row.get('gelu'):
            chosen[shape_name(row)]['refused'] = row.get('refused')
            if 'cutlass_refused' in row:
                chosen[shape_name(row)]['cutlass_refused'] = row['cutlass_refused']
        if row.get('burst_chosen_index') is not None:
            item = chosen[shape_name(row)]
            item['burst_index'] = row['burst_chosen_index']
            item['burst_chosen_us'] = round(row['burst_chosen_us'], 3)
            sustained = row.get('sustained') or {}
            item['sm_clock_mhz'] = sustained.get('sm_clock_mhz')
            item['power_w'] = sustained.get('power_w')
        if row.get('search') in EXHAUSTIVE_SEARCHES:
            chosen[shape_name(row)].update(exhaustive_summary(row))
    summary = dict(path=report.get('path'), shapes=len(report['shapes']), weighted=report['weighted'],
                   tune_seconds=report.get('tune_seconds'), compute_type=report.get('compute_type'),
                   tune_mode=report.get('tune_mode', DEFAULT_TUNE_MODE), chosen=chosen,
                   gemm_backends=list(report.get('gemm_backends', DEFAULT_GEMM_BACKENDS)),
                   backend_counts=backend_counts(report['shapes']))
    if report.get('cutlass_version') is not None:
        summary['cutlass_version'] = report['cutlass_version']
    gelu_rows = []
    for row in report['shapes']:
        if row.get('gelu'):
            gelu_rows.append(row)
    if gelu_rows:
        summary['gelu_backend_counts'] = backend_counts(gelu_rows)
    if report.get('gelu_gate') is not None:
        summary['gelu_gate'] = gelu_gate_summary(report['gelu_gate'])
    if report.get('choice_table') is not None:
        summary['choice_table'] = report['choice_table']
    if report.get('search') is not None:
        summary['search'] = report['search']
        summary['exhaustive_cache'] = report.get('exhaustive_cache')
    return summary


def exhaustive_summary(row):
    """The I18 fields of an exhaustive entry for summarize_report (rounded times, the chosen configuration)."""
    summary = dict(heuristic_count=row.get('heuristic_count'), from_cache=row.get('from_cache'),
                   config=row.get('chosen_config'), max_candidates=row.get('max_candidates'))
    for name in ('heuristic_best_us', 'best_us'):
        value = row.get(name)
        if value is not None:
            value = round(value, 3)
        summary[name] = value
    return summary


# --------------------------------------------------------------------------------------------------
# T08 command line: merge two choice table files
# --------------------------------------------------------------------------------------------------

def merge_choice_files(existing_path, new_path, out_path=None, refresh=False):
    """Merge the choice table file new_path into existing_path and save the result to out_path (default:
    existing_path). Existing entries win unless refresh. A missing existing file counts as an empty table.
    Returns (merged table, number of added choices, number of replaced choices)."""
    if out_path is None:
        out_path = existing_path
    new = load_choice_table(new_path)
    if os.path.exists(existing_path):
        existing = load_choice_table(existing_path)
    else:
        existing = new_choice_table(new['versions'])
    added = 0
    replaced = 0
    for key, entry in new['choices'].items():
        if key not in existing['choices']:
            added += 1
        elif refresh and existing['choices'][key] != entry:
            replaced += 1
    merged = merge_choice_tables(existing, new, refresh=refresh)
    save_choice_table(merged, out_path)
    return merged, added, replaced


def main(argv=None):
    parser = argparse.ArgumentParser(description='lt_gemm tools (T08 cuBLASLt choice tables)')
    commands = parser.add_subparsers(dest='command', required=True)
    merge = commands.add_parser('merge-choices', help='merge a choice table into another one')
    merge.add_argument('existing', help='the table to merge into (e.g. lewm/assets/lt_choices_l4.json; may be missing)')
    merge.add_argument('new', help="a launch's merged table (results/<run>/lt_choices_l4.json)")
    merge.add_argument('--out', default=None, help='where to write the result (default: the existing file)')
    merge.add_argument('--refresh', action='store_true', help="the new table's entries replace existing ones")
    args = parser.parse_args(argv)
    merged, added, replaced = merge_choice_files(args.existing, args.new, args.out, args.refresh)
    out_path = args.out or args.existing
    print(f"[lt_gemm] {out_path}: {len(merged['choices'])} choices ({added} added, {replaced} replaced)")
    return 0


# --------------------------------------------------------------------------------------------------
# I26: tuned strided-batched K-slice partials (fast_rollout splitk_fuse='lt')
# --------------------------------------------------------------------------------------------------

def partials_splits(k):
    """The split counts of PARTIALS_SPLITS that divide K into slices of a multiple of 4 floats (16 bytes)."""
    splits = []
    for count in PARTIALS_SPLITS:
        if k % count != 0:
            continue
        if (k // count) % 4 != 0:
            continue
        splits.append(count)
    return splits


def sum_partials(partials, bias):
    """partials[0] + partials[1] + ... (fixed order) + bias: the same sum as fast_rollout.sum_partials."""
    total = partials[0]
    for index in range(1, partials.shape[0]):
        total = total + partials[index]
    if bias is not None:
        total = total + bias
    return total


def partials_candidates(shape, splits, device=None, max_candidates=PARTIALS_MAX_CANDIDATES,
                        max_checks=PARTIALS_MAX_CHECKS):
    """(descriptions, heuristic_count, enumeration stats) of the partials list of `shape` with `splits` K slices.

    The extension builds each (shape, splits) list once per process (later calls must pass the same caps); a
    description's 'index' is what lt_linear_partials runs.
    """
    ensure_workspace(device)
    extension = load_extension()
    shape = GemmShape(*shape)
    result = extension.lt_candidates_partials(int(shape.m), int(shape.n), int(shape.k), int(splits),
                                              int(max_candidates), int(max_checks), device_index(device))
    descriptions = list(result['candidates'])
    heuristic_count = int(result['heuristic_count'])
    stats = dict(result['stats'])
    stats['heuristic_splitk_skipped'] = int(result['heuristic_splitk_skipped'])
    return descriptions, heuristic_count, stats


def partials_check(splits, algo, problem):
    """(ok, max abs diff, error text) of sum_partials(lt_linear_partials(x, w, splits, algo), bias) vs F.linear,
    with the TOLERANCE rule of check_problem (ok is False for NaN and for a failed call)."""
    x, w, bias, reference, tolerance = problem
    try:
        partials = lt_linear_partials(x, w, splits, algo)
        out = sum_partials(partials, bias)
        torch.cuda.synchronize()
    except RuntimeError as error:
        return False, None, str(error).splitlines()[0]
    diff = float((out - reference).abs().max())
    ok = diff <= tolerance
    return ok, diff, None


def interleave_by_split(lists):
    """[(splits, description)] taking one description of each split count in turn, so a time cap cuts every split
    count about equally. lists: [(splits, descriptions)]."""
    longest = 0
    for _, descriptions in lists:
        longest = max(longest, len(descriptions))
    order = []
    for position in range(longest):
        for splits, descriptions in lists:
            if position < len(descriptions):
                order.append((splits, descriptions[position]))
    return order


def partials_first_pass(order, problem, repeats, warmups, budget_seconds):
    """Check every (splits, description) of `order` and time the correct ones (first_us), until budget_seconds have
    passed; later rows are marked skipped. One row per entry of `order`."""
    x, w, _, _, _ = problem
    rows = []
    start = time.perf_counter()
    for splits, description in order:
        if len(rows) > 0 and len(rows) % EXHAUSTIVE_EMPTY_CACHE_EVERY == 0:
            torch.cuda.empty_cache()  # each timing graph had its own memory pool
        row = dict(description)
        row['splits'] = splits
        algo = description['index']
        elapsed = time.perf_counter() - start
        if elapsed > budget_seconds:
            row['ok'] = False
            row['skipped'] = 'time cap'
            rows.append(row)
            continue
        ok, diff, error = partials_check(splits, algo, problem)
        row['ok'] = ok
        row['max_abs_diff'] = diff
        if error is not None:
            row['error'] = error
        if ok:
            try:
                row['first_us'] = time_in_graph(lambda: lt_linear_partials(x, w, splits, algo), repeats, warmups)
            except RuntimeError as timing_error:
                row['ok'] = False
                row['error'] = str(timing_error).splitlines()[0]
        rows.append(row)
    return rows


def ranked_partials(rows):
    """The rows that passed the first check and were timed, fastest first (ties: fewer splits, lower index)."""
    timed = []
    for row in rows:
        if row.get('ok') and row.get('first_us') is not None:
            timed.append(row)
    timed.sort(key=lambda row: (row['first_us'], row['splits'], row['index']))
    return timed


def partials_finalists(rows, top, second_check):
    """The `top` fastest timed rows that pass second_check(splits, index), plus the fastest such row of every split
    count that is not among them yet (so every split count gets a final time). Sets row['second_ok']."""
    timed = ranked_partials(rows)
    finalists = []
    for row in timed:
        if len(finalists) >= top:
            break
        row['second_ok'] = second_check(row['splits'], row['index'])
        if row['second_ok']:
            finalists.append(row)
    covered = set()
    for row in finalists:
        covered.add(row['splits'])
    for row in timed:
        if row['splits'] in covered:
            continue
        if 'second_ok' not in row:
            row['second_ok'] = second_check(row['splits'], row['index'])
        if row['second_ok']:
            finalists.append(row)
            covered.add(row['splits'])
    return finalists


def choose_partials(current_us, finalists, min_gain=MIN_GAIN):
    """(best finalist or None, chosen): the finalist with the lowest final_us; chosen when it is at least min_gain
    faster than current_us (the existing lt_gemm path of the shape, split-K GEMM + reduce)."""
    best = None
    for row in finalists:
        if row.get('final_us') is None:
            continue
        if best is None or row['final_us'] < best['final_us']:
            best = row
    if best is None:
        return None, False
    chosen = best['final_us'] < current_us * (1.0 - min_gain)
    return best, chosen


def per_split_summary(splits_list, rows, finalists):
    """Per split count: candidates checked, correct, skipped by the time cap, the best first-pass time, the best
    final time and its configuration."""
    summary = []
    for splits in splits_list:
        item = dict(splits=splits, candidates=0, ok=0, skipped=0, best_first_us=None, best_final_us=None,
                    best_config=None, best_index=None)
        for row in rows:
            if row['splits'] != splits:
                continue
            item['candidates'] += 1
            if row.get('skipped'):
                item['skipped'] += 1
            if row.get('ok'):
                item['ok'] += 1
            first = row.get('first_us')
            if first is not None and (item['best_first_us'] is None or first < item['best_first_us']):
                item['best_first_us'] = first
        for row in finalists:
            if row['splits'] != splits:
                continue
            final = row.get('final_us')
            if final is None:
                continue
            if item['best_final_us'] is None or final < item['best_final_us']:
                item['best_final_us'] = final
                item['best_config'] = config_of(row)
                item['best_index'] = row['index']
        summary.append(item)
    return summary


def partials_cache_key(gpu, cublaslt_version, shape, splits_list, max_candidates, max_checks):
    """Cache key of a partials search: GPU, torch and cuBLASLt versions, 'partials' + M/N/K, the split counts and the
    list caps. It never equals an exhaustive_cache_key (those end with the epilogue name and the order)."""
    shape = GemmShape(*shape)
    split_text = ','.join(str(count) for count in splits_list)
    return (f'{gpu}|torch {torch.__version__}|cublasLt {cublaslt_version}|partials M{shape.m}_N{shape.n}_K{shape.k}'
            f'|splits {split_text}|max {max_candidates}|checks {max_checks}')


def partials_cache_record(entry):
    """The cache-file record of a partials entry: its finalists' configurations (re-checked and re-timed on reuse)
    and the times of this search (information only; a reuse decides again with fresh times)."""
    finalists = []
    for item in entry['finalists']:
        finalists.append(dict(splits=item['splits'], config=item['config'], first_us=item.get('first_us'),
                              final_us=item.get('final_us')))
    return dict(kind='partials', finalists=finalists, per_split=entry['per_split'], current_us=entry['current_us'],
                best_us=entry['best_us'], best_splits=entry['best_splits'], best_config=entry['best_config'],
                chosen=entry['chosen'], min_gain=entry['min_gain'],
                date_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())


def partials_finalists_from_cache(shape, record, device, max_candidates, max_checks, problem, second):
    """Finalist rows rebuilt from a cache record, or None. Each cached configuration must be in this process's list
    of its split count and pass the check on both problems again."""
    cached = record.get('finalists')
    if not isinstance(cached, list) or len(cached) == 0:
        return None
    rows = []
    for item in cached:
        splits = int(item['splits'])
        descriptions, _, _ = partials_candidates(shape, splits, device, max_candidates, max_checks)
        index = find_config(descriptions, item['config'])
        if index is None:
            continue
        if not partials_check(splits, index, problem)[0]:
            continue
        if not partials_check(splits, index, second)[0]:
            continue
        row = dict(description_of(descriptions, index))
        row['splits'] = splits
        row['ok'] = True
        row['second_ok'] = True
        row['first_us'] = item.get('first_us')
        rows.append(row)
    if len(rows) == 0:
        return None
    return rows


def existing_config(device, shape, search, index):
    """The configuration of the existing lt_gemm choice `index` of `shape` (None for F.linear, a CUTLASS kernel (T09)
    or unknown). The entry is the one of the active tune mode and backend set (shape_key)."""
    if index is None or index == TORCH_DEFAULT:
        return None
    if is_cutlass_index(index):
        return None
    entry = _ENTRIES.get(shape_key(device, shape, search=search))
    if entry is not None and entry.get('chosen_config') is not None:
        return entry['chosen_config']
    description = description_of(candidates(shape, device), index)
    if description is None:
        return None
    return config_of(description)


def existing_label(index, config):
    """Short text of the existing lt_gemm path of a shape: a CUTLASS kernel (T09), F.linear or a cuBLASLt config."""
    if index is not None and is_cutlass_index(index):
        return f'CUTLASS kernel {index - CUTLASS_OFFSET}'
    return config_label(config)


def partials_autotune(shape, device=None, search=None, max_candidates=PARTIALS_MAX_CANDIDATES,
                      max_checks=PARTIALS_MAX_CHECKS, first_repeats=EXHAUSTIVE_FIRST_REPEATS,
                      first_warmups=EXHAUSTIVE_FIRST_WARMUPS, top=EXHAUSTIVE_TOP,
                      final_repeats=EXHAUSTIVE_FINAL_REPEATS, final_warmups=EXHAUSTIVE_FINAL_WARMUPS,
                      budget_seconds=PARTIALS_FIRST_SECONDS, min_gain=MIN_GAIN, seed=0, cache_path=None,
                      read_cache=True):
    """Choose between batched K-slice partials and the existing path for one bias GEMM `shape` (I26).

    1. Time the existing path: the tuned row-strided linear (a split-K GEMM and its reduce kernel).
       The shape must be tuned first.
    2. For every S in partials_splits(K), check each candidate's sum of partials + bias against F.linear
       and time the correct ones, split counts taking turns, until budget_seconds have passed.
    3. Re-time the finalists: the `top` fastest that pass a second problem, plus the best per S. The
       partials GEMM is timed alone because Inductor fuses the sum + bias into the consumer kernel.
    4. Choose the batched path only when it is at least min_gain faster.
    Cached finalists are re-checked and re-timed, so the decision always uses fresh times.
    Returns a JSON-ready entry.
    """
    check_strict_fp32()
    shape = GemmShape(*shape)
    if search is None:
        search = _SEARCH
    check_search(search)
    if shape.gelu or not shape.has_bias:
        raise ValueError(f'lt_gemm: the partials search needs a bias GEMM without GELU, got {shape}')
    splits_list = partials_splits(int(shape.k))
    if len(splits_list) == 0:
        raise ValueError(f'lt_gemm: no split count of {PARTIALS_SPLITS} fits K = {shape.k}')
    start = time.perf_counter()
    index = device_index(device)
    device = torch.device(f'cuda:{index}')
    extension = load_extension()
    if cache_path is None:
        cache_path = exhaustive_cache_path()
    gpu = torch.cuda.get_device_name(index)
    key = partials_cache_key(gpu, int(extension.cublaslt_version), shape, splits_list, max_candidates, max_checks)
    problem = check_problem(shape, device, seed)
    second = check_problem(shape, device, seed + 1)
    x, w, bias, _, tolerance = problem

    # 1. The existing path of this shape in this search mode.
    with search_mode(search):
        current_index = choice_for(device, shape)
        if current_index is None:
            raise RuntimeError(f'lt_gemm: tune {shape} (search {search!r}) before its partials search')
        current_us = time_in_graph(lambda: linear(x, w, bias, row_strided=True), final_repeats, final_warmups)
    current_config = existing_config(device, shape, search, current_index)

    # 2-3. Finalists from the cache, or from a first pass over every split count.
    rows = []
    finalists = None
    if read_cache:
        record = load_exhaustive_cache(cache_path).get(key)
        if record is not None:
            finalists = partials_finalists_from_cache(shape, record, device, max_candidates, max_checks, problem,
                                                      second)
    from_cache = finalists is not None
    if finalists is None:
        lists = []
        for splits in splits_list:
            descriptions, _, _ = partials_candidates(shape, splits, device, max_candidates, max_checks)
            lists.append((splits, descriptions))
        order = interleave_by_split(lists)
        rows = partials_first_pass(order, problem, first_repeats, first_warmups, budget_seconds)
        finalists = partials_finalists(rows, top,
                                       lambda splits, algo: partials_check(splits, algo, second)[0])
    for row in finalists:
        splits = row['splits']
        algo = row['index']
        try:
            row['final_us'] = time_in_graph(lambda: lt_linear_partials(x, w, splits, algo), final_repeats,
                                            final_warmups)
        except RuntimeError as error:
            row['final_error'] = str(error).splitlines()[0]
    torch.cuda.empty_cache()  # the timing graphs' private memory pools

    # 4. The decision.
    best, chosen = choose_partials(current_us, finalists, min_gain)
    best_splits = None
    best_index = None
    best_config = None
    best_us = None
    speedup = None
    if best is not None:
        best_splits = best['splits']
        best_index = best['index']
        best_config = config_of(best)
        best_us = best['final_us']
        speedup = current_us / best_us
    finalist_rows = []
    for row in finalists:
        finalist_rows.append(dict(splits=row['splits'], index=row['index'], config=config_of(row),
                                  first_us=row.get('first_us'), final_us=row.get('final_us')))
    current_splitk = None
    if current_config is not None:
        current_splitk = current_config.get('splitk')
    entry = dict(m=shape.m, n=shape.n, k=shape.k, has_bias=shape.has_bias, search=search, splits_tried=splits_list,
                 tune_mode=active_tune_mode(), gemm_backends=list(active_gemm_backends()),
                 current_index=current_index, current_backend=choice_backend(current_index), current_us=current_us,
                 current_config=current_config,
                 current_splitk=current_splitk, per_split=per_split_summary(splits_list, rows, finalists),
                 finalists=finalist_rows, best_splits=best_splits, best_index=best_index, best_config=best_config,
                 best_us=best_us, chosen=chosen, min_gain=min_gain, speedup=speedup, tolerance=tolerance,
                 first_repeats=first_repeats, final_repeats=final_repeats, top=top, max_candidates=max_candidates,
                 max_checks=max_checks, budget_seconds=budget_seconds, from_cache=from_cache,
                 cache_path=str(cache_path), cache_key=key, candidates=rows)
    if not from_cache and best is not None:
        store_exhaustive_cache(cache_path, key, partials_cache_record(entry))
    entry['search_seconds'] = time.perf_counter() - start

    choice = dict(splits=0, index=-1, chosen=False, entry=entry)
    if chosen:
        choice = dict(splits=best_splits, index=best_index, chosen=True, entry=entry)
    _PARTIALS[partials_key(device, shape.m, shape.n, shape.k, search)] = choice
    source = 'cache' if from_cache else 'search'
    decision = 'BATCHED' if chosen else 'keep lt_gemm'
    best_text = 'none'
    if best is not None:
        best_text = f'{best_us:.2f} us (S={best_splits}) [{config_label(best_config)}]'
    print(f"[lt_gemm] partials M{shape.m}_N{shape.n}_K{shape.k} ({source}, {entry['search_seconds']:.1f} s): "
          f"existing {current_us:.2f} us [{existing_label(current_index, current_config)}], best batched {best_text} -> {decision}",
          flush=True)
    return entry


def partials_weighted(rows):
    """Per-round totals of partials report rows (each with 'calls'): the existing path, the chosen mix, and the best
    batched time of every shape (where one exists)."""
    current_total = 0.0
    chosen_total = 0.0
    batched_total = 0.0
    chosen_calls = 0
    for row in rows:
        calls = row['calls']
        current_total += calls * row['current_us']
        if row.get('chosen'):
            chosen_total += calls * row['best_us']
            chosen_calls += calls
        else:
            chosen_total += calls * row['current_us']
        if row.get('best_us') is not None:
            batched_total += calls * row['best_us']
        else:
            batched_total += calls * row['current_us']
    speedup = None
    if chosen_total > 0:
        speedup = current_total / chosen_total
    return dict(current_us=current_total, chosen_us=chosen_total, all_batched_us=batched_total,
                chosen_calls=chosen_calls, speedup=speedup)


def tune_partials(shapes, device=None, search=None, report_path=None, **options):
    """partials_autotune for every distinct shape of `shapes` (a list with repeats = calls).

    A shape decided earlier in this process under the same search mode reuses its entry. Eager only.
    options go to partials_autotune. Writes a JSON report (default $LEWM_LT_REPORT_DIR) and returns it.
    """
    check_strict_fp32()
    if search is None:
        search = _SEARCH
    check_search(search)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('lt_gemm.tune_partials must run outside CUDA graph capture')
    start = time.perf_counter()
    counts = count_shapes(shapes)
    extension = load_extension()
    index = device_index(device)
    rows = []
    for shape, calls in counts.items():
        known = _PARTIALS.get(partials_key(device, shape.m, shape.n, shape.k, search))
        if known is not None and known.get('entry') is not None:
            entry = known['entry']
        else:
            entry = partials_autotune(shape, device=device, search=search, **options)
        row = dict(entry)
        row['calls'] = calls
        rows.append(row)
    report = dict(
        date_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(index),
        compute_type=extension.compute_type,
        cublaslt_version=int(extension.cublaslt_version),
        allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        search=search,
        tune_mode=active_tune_mode(),
        gemm_backends=list(active_gemm_backends()),
        tolerance=TOLERANCE,
        min_gain=options.get('min_gain', MIN_GAIN),
        splits=list(PARTIALS_SPLITS),
        tune_seconds=time.perf_counter() - start,
        exhaustive_cache=exhaustive_cache_path(),
        shapes=rows,
        weighted=partials_weighted(rows),
    )
    if report_path is None:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        report_path = os.path.join(report_directory(), f'lt_partials_{stamp}_{os.getpid()}.json')
    report['path'] = str(report_path)
    directory = os.path.dirname(str(report_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(report_path, 'w') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    return report


def summarize_partials(report):
    """Small JSON-ready summary of a tune_partials report (for the runner's lt_report and the benchmark JSON)."""
    shapes = {}
    for row in report['shapes']:
        name = f"M{row['m']}_N{row['n']}_K{row['k']}"
        item = dict(calls=row['calls'], chosen=row['chosen'], splits=row['best_splits'],
                    current_us=round(row['current_us'], 3), current_splitk=row.get('current_splitk'),
                    from_cache=row.get('from_cache'))
        best_us = row.get('best_us')
        if best_us is not None:
            best_us = round(best_us, 3)
        item['best_us'] = best_us
        shapes[name] = item
    return dict(path=report.get('path'), search=report.get('search'), min_gain=report.get('min_gain'),
                weighted=report['weighted'], tune_seconds=report.get('tune_seconds'), shapes=shapes)


if __name__ == '__main__':
    raise SystemExit(main())
