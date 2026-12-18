"""CUTLASS 2.x FP32 SIMT GEMM candidates for lt_gemm's per-shape tuner (T09, T10).

The large predictor GEMMs (M = 720 to 6720 rows) run cuBLASLt SIMT kernels at 60-72% of FP32 peak, and cuBLASLt's
heuristic offers only 7-8 algorithms per shape. csrc/cutlass_simt.cu instantiates a fixed list of CUTLASS
`cutlass::gemm::device::Gemm` FP32 SIMT kernels (sm80 SIMT SGEMM tiles, 4-5 stages, some with serial split-K) so
lt_gemm can time them next to cuBLASLt and F.linear (gemm_backends=('cublaslt', 'cutlass')).

All kernels are strict FP32: float inputs, outputs and accumulator, plain multiply-add, no fast math (static_asserts
in the .cu file, check_build_flags here). Only the summation order differs from F.linear, so lt_gemm checks every
candidate against F.linear with its usual tolerance.

KERNEL_TABLE lists the bias-only kernels. GELU_KERNEL_TABLE (T10) repeats six of those tiles with CUTLASS's exact erf
GELU epilogue, so one kernel computes GELU(x @ w^T + bias) and the 2048-wide MLP hidden is written once. GELU kernels
have no split-K, because a nonlinear epilogue must run once on the full sum.

cutlass_linear is the custom op ('lewm::cutlass_linear', with a fake implementation for torch.compile and graph
capture). The extension is built lazily; if CUDA, an sm80+ GPU, the headers or the build are missing, available()
returns False and lt_gemm simply has no CUTLASS candidates. tools/aws/get_cutlass.sh fetches the headers.
"""
import contextlib
import importlib.util
import os
from typing import Optional

import torch

import persistent_prefix as PP

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csrc', 'cutlass_simt.cu')
EXTENSION_NAME = 'lewm_cutlass_simt'
CXX_FLAGS = ('-O3',)
# -U...: torch's build adds -D__CUDA_NO_HALF_OPERATORS__ etc., which CUTLASS's (unused here) half types dislike.
CUDA_FLAGS = ('-O3', '-arch=sm_89', '-std=c++17', '-U__CUDA_NO_HALF_OPERATORS__', '-U__CUDA_NO_HALF_CONVERSIONS__',
              '-U__CUDA_NO_HALF2_OPERATORS__', '-U__CUDA_NO_BFLOAT16_CONVERSIONS__')
FORBIDDEN_FLAGS = PP.FORBIDDEN_FLAGS + ('-ffast-math', '-Ofast')

CUTLASS_HOME_ENV = 'CUTLASS_HOME'
KNOWN_CUTLASS_HOMES = ('~/cutlass', '/opt/cutlass')
CHECK_HEADER = os.path.join('cutlass', 'gemm', 'device', 'gemm.h')
MIN_CAPABILITY = (8, 0)   # the sm80 multistage SIMT kernels use cp.async

WORKSPACE_BYTES = 1024 * 1024   # split-K semaphores: 4 bytes per output tile (6720 x 6912 with 64x64 tiles: 45 KB)

# The candidate table: ((tile M, N, K), (warp M, N, K), stages, split-K slices). Index order = csrc/cutlass_simt.cu
# table() (load_extension checks). M is the row count of y, N its width.
KERNEL_TABLE = (
    ((256, 128, 8), (64, 64, 8), 4, 1),
    ((128, 256, 8), (64, 64, 8), 4, 1),
    ((128, 128, 8), (32, 64, 8), 4, 1),
    ((128, 128, 8), (32, 64, 8), 5, 1),
    ((64, 128, 8), (32, 64, 8), 5, 1),
    ((128, 64, 8), (64, 32, 8), 5, 1),
    ((64, 64, 8), (32, 64, 8), 5, 1),
    ((128, 32, 8), (64, 32, 8), 5, 1),
    ((128, 128, 8), (32, 64, 8), 4, 2),
    ((128, 64, 8), (64, 32, 8), 5, 2),
    ((64, 64, 8), (32, 64, 8), 5, 2),
    ((64, 64, 8), (32, 64, 8), 5, 4),
)
DESCRIPTION_KEYS = ('index', 'name', 'tile', 'warp', 'stages', 'split_k')

# T10: the epilogue argument of cutlass_linear. The same values as lt_gemm's EPILOGUE_AUTO and EPILOGUE_GELU_BIAS
# (lt_gemm imports this module, so it cannot be imported here; a test checks they match).
EPILOGUE_AUTO = -1
EPILOGUE_GELU_BIAS = 2
EPILOGUES = (EPILOGUE_AUTO, EPILOGUE_GELU_BIAS)
GELU_EPILOGUE_NAME = 'gelu_bias'                   # the 'epilogue' of a GELU kernel description
GELU_FUNCTOR = 'cutlass::epilogue::thread::GELU'   # the extension's gelu_functor (the exact erf GELU)

# T10: the GELU-epilogue kernels: ((tile M, N, K), (warp M, N, K), stages), no split-K. Index order =
# csrc/cutlass_simt.cu gelu_table() (load_extension checks). The tiles of KERNEL_TABLE rows 0, 1, 2, 4, 5 and 6.
GELU_KERNEL_TABLE = (
    ((256, 128, 8), (64, 64, 8), 4),
    ((128, 256, 8), (64, 64, 8), 4),
    ((128, 128, 8), (32, 64, 8), 4),
    ((64, 128, 8), (32, 64, 8), 5),
    ((128, 64, 8), (64, 32, 8), 5),
    ((64, 64, 8), (32, 64, 8), 5),
)
GELU_DESCRIPTION_KEYS = ('index', 'name', 'tile', 'warp', 'stages', 'split_k', 'epilogue')

_EXTENSION = None
_UNAVAILABLE = None   # the reason (a string) once load_extension failed in this process
_WORKSPACES = {}      # device index -> uint8 split-K workspace (kept alive for the whole process)


class CutlassUnavailable(RuntimeError):
    """CUTLASS candidates cannot be used in this process (no CUDA, no sm80+ GPU, no headers, or a failed build)."""


# --------------------------------------------------------------------------------------------------
# The candidate table
# --------------------------------------------------------------------------------------------------

def kernel_name(tile, stages, split_k):
    """'simt_sgemm_<tile M>x<tile N>_<tile K>x<stages>' (CUTLASS's naming), plus '_splitk<n>' for split-K."""
    name = f'simt_sgemm_{tile[0]}x{tile[1]}_{tile[2]}x{stages}'
    if split_k > 1:
        name += f'_splitk{split_k}'
    return name


def describe(index, row):
    """The description dict of KERNEL_TABLE row `index` (lists, not tuples: it must equal its JSON round trip)."""
    tile, warp, stages, split_k = row
    return dict(index=index, name=kernel_name(tile, stages, split_k), tile=list(tile), warp=list(warp),
                stages=stages, split_k=split_k)


def registry():
    """The descriptions of every candidate, in index order (no CUDA needed)."""
    rows = []
    for index in range(len(KERNEL_TABLE)):
        rows.append(describe(index, KERNEL_TABLE[index]))
    return rows


def check_table(rows):
    """Raise ValueError unless every KERNEL_TABLE-like row is a valid CUTLASS SIMT configuration of this file:
    the tile is a whole number of warp tiles, at most 8 warps, K = 8, 3-5 stages, split-K 1, 2 or 4."""
    for row in rows:
        tile, warp, stages, split_k = row
        for axis in range(3):
            if tile[axis] % warp[axis] != 0:
                raise ValueError(f'cutlass_gemm: tile {tile} is not a whole number of warp tiles {warp}')
        warps = (tile[0] // warp[0]) * (tile[1] // warp[1]) * (tile[2] // warp[2])
        if warps < 1 or warps > 8:
            raise ValueError(f'cutlass_gemm: tile {tile} / warp {warp} gives {warps} warps')
        if tile[2] != 8 or warp[2] != 8:
            raise ValueError(f'cutlass_gemm: tile K must be 8, got {tile} / {warp}')
        if stages < 3 or stages > 5:
            raise ValueError(f'cutlass_gemm: stages must be 3-5, got {stages}')
        if split_k not in (1, 2, 4):
            raise ValueError(f'cutlass_gemm: split_k must be 1, 2 or 4, got {split_k}')


def gelu_kernel_name(tile, stages):
    """'simt_sgemm_<tile M>x<tile N>_<tile K>x<stages>_gelu': kernel_name of the tile + '_gelu' (T10)."""
    return kernel_name(tile, stages, 1) + '_gelu'


def describe_gelu(index, row):
    """The description dict of GELU_KERNEL_TABLE row `index` (equal to its JSON round trip). The
    'epilogue' field keeps it distinct from every KERNEL_TABLE description.
    """
    tile, warp, stages = row
    return dict(index=index, name=gelu_kernel_name(tile, stages), tile=list(tile), warp=list(warp), stages=stages,
                split_k=1, epilogue=GELU_EPILOGUE_NAME)


def gelu_registry():
    """The descriptions of every GELU kernel, in index order (no CUDA needed)."""
    rows = []
    for index in range(len(GELU_KERNEL_TABLE)):
        rows.append(describe_gelu(index, GELU_KERNEL_TABLE[index]))
    return rows


def check_gelu_table(rows):
    """Raise ValueError unless every GELU_KERNEL_TABLE-like row is a valid configuration (check_table with split-K
    1) whose kernel is also in KERNEL_TABLE (the same tile, warp tile and stages, split_k 1)."""
    for row in rows:
        tile, warp, stages = row
        check_table([(tile, warp, stages, 1)])
        if (tuple(tile), tuple(warp), stages, 1) not in KERNEL_TABLE:
            raise ValueError(f'cutlass_gemm: the GELU kernel {row} has no split_k = 1 row in KERNEL_TABLE')


def check_epilogue(epilogue, bias):
    """Raise ValueError unless `epilogue` is EPILOGUE_AUTO or EPILOGUE_GELU_BIAS (which needs a bias)."""
    if epilogue not in EPILOGUES:
        raise ValueError(f'cutlass_gemm: epilogue must be one of {EPILOGUES}, got {epilogue!r}')
    if epilogue == EPILOGUE_GELU_BIAS and bias is None:
        raise ValueError('cutlass_gemm: the GELU epilogue needs a bias')


def check_build_flags(flags):
    for flag in flags:
        if flag in FORBIDDEN_FLAGS:
            raise ValueError(f'cutlass_gemm: {flag} breaks strict FP32')


# --------------------------------------------------------------------------------------------------
# Loader
# --------------------------------------------------------------------------------------------------

def pip_cutlass_include():
    """The include directory of the pip package nvidia-cutlass (cutlass_library/source/include), or None.
    find_spec only locates the package; nothing is imported."""
    try:
        spec = importlib.util.find_spec('cutlass_library')
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    package = list(spec.submodule_search_locations)[0]
    return os.path.join(package, 'source', 'include')


def include_candidates():
    """The directories find_cutlass_include tries, in order."""
    directories = []
    home = os.environ.get(CUTLASS_HOME_ENV)
    if home:
        directories.append(os.path.join(home, 'include'))
        directories.append(home)  # CUTLASS_HOME may point at the include directory itself
    for path in KNOWN_CUTLASS_HOMES:
        directories.append(os.path.join(os.path.expanduser(path), 'include'))
    pip_include = pip_cutlass_include()
    if pip_include is not None:
        directories.append(pip_include)
    return directories


def find_cutlass_include():
    """The first include_candidates() directory that has the CUTLASS headers, or None."""
    for directory in include_candidates():
        if os.path.isfile(os.path.join(directory, CHECK_HEADER)):
            return directory
    return None


def build_directory():
    """Build directory in ~/.cache (not the repository), one per torch version."""
    version = torch.__version__.replace('+', '_')
    return os.path.join(os.path.expanduser('~'), '.cache', 'lewm_cutlass_simt', f'torch-{version}')


def check_extension(extension):
    """The built extension must be strict FP32 SIMT and have the candidates of KERNEL_TABLE, in the same order."""
    if extension.operator_class != 'OpClassSimt' or extension.math_operator != 'OpMultiplyAdd':
        raise CutlassUnavailable(f'cutlass_gemm: the extension uses {extension.operator_class} / '
                                 f'{extension.math_operator}, expected OpClassSimt / OpMultiplyAdd')
    if extension.element != 'float32':
        raise CutlassUnavailable(f'cutlass_gemm: the extension computes in {extension.element}, expected float32')
    built = []
    for row in extension.candidates():
        built.append((tuple(row['tile']), tuple(row['warp']), row['stages'], row['split_k']))
    if tuple(built) != KERNEL_TABLE:
        raise CutlassUnavailable(f'cutlass_gemm: the extension has candidates {built}, KERNEL_TABLE is {KERNEL_TABLE}')
    # T10: the GELU-epilogue kernels, with the exact erf GELU functor.
    functor = getattr(extension, 'gelu_functor', None)
    if functor != GELU_FUNCTOR:
        raise CutlassUnavailable(f'cutlass_gemm: the extension has the GELU functor {functor!r}, expected '
                                 f'{GELU_FUNCTOR!r}')
    built_gelu = []
    for row in extension.gelu_candidates():
        if row['split_k'] != 1:
            raise CutlassUnavailable(f'cutlass_gemm: GELU kernel {row} has split-K')
        built_gelu.append((tuple(row['tile']), tuple(row['warp']), row['stages']))
    if tuple(built_gelu) != GELU_KERNEL_TABLE:
        raise CutlassUnavailable(f'cutlass_gemm: the extension has GELU kernels {built_gelu}, GELU_KERNEL_TABLE is '
                                 f'{GELU_KERNEL_TABLE}')


def unavailable(reason):
    """Remember why CUTLASS is unavailable in this process and raise CutlassUnavailable."""
    global _UNAVAILABLE
    _UNAVAILABLE = reason
    raise CutlassUnavailable(reason)


def load_extension():
    """Build (first call only; a few minutes) and load the CUTLASS extension. Raises CutlassUnavailable when it
    cannot (the reason is kept: later calls raise at once, the build is not retried)."""
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    if _UNAVAILABLE is not None:
        raise CutlassUnavailable(_UNAVAILABLE)
    if not torch.cuda.is_available():
        unavailable('CUTLASS candidates need CUDA')
    capability = torch.cuda.get_device_capability()
    if tuple(capability) < MIN_CAPABILITY:
        unavailable(f'CUTLASS sm80 SIMT kernels need compute capability >= 8.0, got {capability}')
    include = find_cutlass_include()
    if include is None:
        unavailable(f'CUTLASS headers not found (tried {include_candidates()}); set ${CUTLASS_HOME_ENV} or run '
                    f'tools/aws/get_cutlass.sh')
    check_build_flags(CXX_FLAGS)
    check_build_flags(CUDA_FLAGS)
    check_table(KERNEL_TABLE)
    check_gelu_table(GELU_KERNEL_TABLE)
    PP.prepare_build_environment()  # CUDA_HOME and ninja, like the other extensions
    from torch.utils import cpp_extension
    if cpp_extension.CUDA_HOME is None and os.path.isdir(PP.DEFAULT_CUDA_HOME):
        cpp_extension.CUDA_HOME = PP.DEFAULT_CUDA_HOME
    directory = build_directory()
    os.makedirs(directory, exist_ok=True)
    print(f'[cutlass_gemm] building {SOURCE} with CUTLASS headers from {include}', flush=True)
    try:
        extension = cpp_extension.load(name=EXTENSION_NAME, sources=[SOURCE], extra_cflags=list(CXX_FLAGS),
                                       extra_cuda_cflags=list(CUDA_FLAGS), extra_include_paths=[include],
                                       build_directory=directory, verbose=True)
    except Exception as error:  # a compiler error, a missing nvcc, ...: CUTLASS is simply unavailable
        lines = str(error).strip().splitlines()
        first = lines[0] if lines else type(error).__name__
        unavailable(f'the CUTLASS extension did not build: {first}')
    try:
        check_extension(extension)
    except CutlassUnavailable as error:
        unavailable(str(error))
    _EXTENSION = extension
    print(f'[cutlass_gemm] CUTLASS {extension.cutlass_version}: {len(KERNEL_TABLE)} FP32 SIMT candidates, '
          f'{len(GELU_KERNEL_TABLE)} GELU-epilogue kernels', flush=True)
    return _EXTENSION


def available():
    """True when the CUTLASS extension is loaded (building it at the first call); False with a warning otherwise."""
    if _EXTENSION is not None:
        return True
    if _UNAVAILABLE is not None:
        return False
    try:
        load_extension()
    except CutlassUnavailable as error:
        print(f'[cutlass_gemm] WARNING: CUTLASS candidates unavailable: {error}', flush=True)
        return False
    return True


def is_loaded():
    """True when the extension is already loaded (never builds it)."""
    return _EXTENSION is not None


def unavailable_reason():
    """Why CUTLASS is unavailable in this process (None: it is available, or it was never tried)."""
    return _UNAVAILABLE


def reset_for_tests():
    """Forget the loaded extension and a remembered failure (tests only)."""
    global _EXTENSION, _UNAVAILABLE
    _EXTENSION = None
    _UNAVAILABLE = None
    _WORKSPACES.clear()


def cutlass_version():
    """The CUTLASS version the extension was built with ('3.5.1'), or None when it is not loaded."""
    if _EXTENSION is None:
        return None
    return str(_EXTENSION.cutlass_version)


def cutlass_candidates():
    """The descriptions of the candidates (index, name, tile, warp, stages, split_k,
    cutlass_version), in index order; [] when CUTLASS is unavailable. Including the version means a saved choice made
    with another CUTLASS version fails lt_gemm's description check and is tuned again.
    """
    if not available():
        return []
    rows = registry()
    version = cutlass_version()
    for row in rows:
        row['cutlass_version'] = version
    return rows


def cutlass_gelu_candidates():
    """T10: descriptions of the GELU-epilogue kernels (gelu_registry + cutlass_version), in
    index order; [] when CUTLASS is unavailable.
    """
    if not available():
        return []
    rows = gelu_registry()
    version = cutlass_version()
    for row in rows:
        row['cutlass_version'] = version
    return rows


# --------------------------------------------------------------------------------------------------
# Split-K workspace
# --------------------------------------------------------------------------------------------------

def device_index(device):
    """CUDA device index of a device (None or no index: the current device)."""
    if device is None:
        return torch.cuda.current_device()
    device = torch.device(device)
    if device.index is None:
        return torch.cuda.current_device()
    return device.index


def new_workspace(device=None):
    """A new WORKSPACE_BYTES uint8 buffer on `device` (not registered). Call it eagerly (not in capture)."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('cutlass_gemm: a workspace must be allocated before CUDA graph capture')
    index = device_index(device)
    return torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=f'cuda:{index}')


def ensure_workspace(device=None):
    """Allocate and register the split-K workspace of `device` once. Call it eagerly (not in capture)."""
    index = device_index(device)
    if index in _WORKSPACES:
        return _WORKSPACES[index]
    extension = load_extension()
    workspace = new_workspace(index)
    extension.set_workspace(index, workspace)
    _WORKSPACES[index] = workspace
    return workspace


@contextlib.contextmanager
def private_workspace(device=None, workspace=None):
    """T06: cutlass_linear calls inside the block (and graphs captured in it) use `workspace` for
    split-K.

    The extension reads its per-device workspace pointer on the host at every call, so two graphs captured with
    different workspaces can replay at the same time on two streams. workspace: a buffer from new_workspace (None: one
    is allocated here); the caller keeps it alive as long as its graphs. On exit the default workspace is registered
    again. Enter it outside capture.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('cutlass_gemm.private_workspace must be entered outside CUDA graph capture')
    index = device_index(device)
    default = ensure_workspace(index)
    extension = load_extension()
    if workspace is None:
        workspace = new_workspace(index)
    extension.set_workspace(index, workspace)
    try:
        yield workspace
    finally:
        extension.set_workspace(index, default)


# --------------------------------------------------------------------------------------------------
# Custom op
# --------------------------------------------------------------------------------------------------

def row_strided_ok(x):
    """True when cutlass_linear reads a 2-D FP32 x in place: contiguous inner dimension and row stride >= K
    (the kernels load single floats, so the row stride needs no alignment)."""
    if x.dim() != 2 or x.dtype != torch.float32:
        return False
    rows, width = x.shape
    if x.stride(1) != 1 and width != 1:
        return False
    if rows == 1:
        return True
    return x.stride(0) >= width


@torch.library.custom_op('lewm::cutlass_linear', mutates_args=())
def cutlass_linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor],
                   kernel_index: int, epilogue: int = -1) -> torch.Tensor:
    """y [M, N] = x [M, K] @ weight [N, K]^T (+ bias [N]) with CUTLASS candidate `kernel_index` (FP32 SIMT).

    epilogue: EPILOGUE_AUTO (-1, default) runs KERNEL_TABLE kernel `kernel_index`, bias optional. EPILOGUE_GELU_BIAS (2)
    runs GELU_KERNEL_TABLE kernel `kernel_index` with the exact erf GELU and needs a bias.
    x is read in place when x.stride(1) == 1 and x.stride(0) >= K, otherwise copied first. kernel_index and epilogue are
    Python ints, so they are constants under torch.compile. Split-K kernels use the registered workspace
    (ensure_workspace must run eagerly first).
    """
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::cutlass_linear runs on CUDA only, got {x.device}')
    check_epilogue(epilogue, bias)
    extension = load_extension()
    if bias is None:
        bias_arg = x.new_empty(0)
    else:
        bias_arg = bias.contiguous()
    if not row_strided_ok(x):
        x = x.contiguous()
    return extension.cutlass_linear(x, weight.contiguous(), bias_arg, kernel_index, epilogue)


@cutlass_linear.register_fake
def _cutlass_linear_fake(x, weight, bias, kernel_index, epilogue=-1):
    return x.new_empty((x.shape[0], weight.shape[0]))
