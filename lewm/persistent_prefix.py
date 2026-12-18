"""Persistent cooperative CUDA kernel for the narrow prefix steps (I07).

A prefix step (fast_rollout.fast_prefix_step, positions 0-2) runs the 6 predictor blocks on only 30 to 60
rows. Natively that is about 90 small dependent kernels, so launch latency dominates even inside one CUDA
graph. Here the whole block stack of one step is one cooperative kernel launch (csrc/persistent_prefix.cu):
the thread blocks stay resident and meet at grid-wide barriers between dependent phases. Per layer:

  A  t = LN_attn(LN1(x) * (1 + scale) + shift)        (every block, all rows)
  B  q, k, v = t @ Wqkv^T                             (column tiles over the blocks)   | sync
  C  attention of the new query over the p + 1 keys   (one warp per row and head)      | sync
  D  x += gate * (value @ Wout^T + bout)              (output tiles, full K)           | sync
  E  u = gelu(LN_ff(LN2(x) * (1 + scale_ff) + shift_ff) @ W1^T + b1)                   | sync
  F  x += gate_ff * (u @ W2^T + b2)                   (output tiles, full K)           | sync

Strict FP32: no TF32, no fast math (see CUDA_FLAGS), accurate expf / erff / rsqrtf, and a fixed
summation order, so results are deterministic.

Pieces:
  PackedPrefixWeights     the 6 blocks' weights in 8 contiguous FP32 buffers (built once per model)
  persistent_prefix_step  custom op 'lewm::persistent_prefix_step' (the CUDA kernel) with a fake impl,
                          so torch.compile and CUDA graph capture trace through it
  reference_blocks        the same phases A-F in plain PyTorch (any device; CPU tests of the math)
  load_extension          lazy JIT build with torch.utils.cpp_extension (ninja + nvcc) into ~/.cache
  VARIANT_NAMES           the kernel variants compiled into the extension (tile shapes, threads,
                          split-K, LayerNorm once, vector loads)
  profile_phases          per-phase timing of one kernel launch (debug only, %globaltimer stamps)

fast_rollout.rollout_fast(prefix_impl=...) picks the prefix path: 'native' (fast_prefix_step),
'persistent' (this kernel for prefix steps with at most MAX_ROWS rows, native otherwise) or
'reference' (reference_blocks with the same row rule). Both non-native paths need hoisted conditioning.
rollout_fast(prefix_variant=...) picks the kernel variant (default 'default').
"""
import os
from pathlib import Path
import shutil
import statistics
import sys
import weakref

import torch
import torch.nn.functional as F

PREFIX_IMPLS = ('native', 'persistent', 'reference')
MAX_ROWS = 64      # the kernel keeps all rows of a block's activations in shared memory
MAX_POSITION = 2   # prefix positions 0, 1, 2

# Model sizes; check_model compares the model against them.
LAYERS = 6
DIM = 192
HEADS = 16
HEAD_DIM = 64
INNER = HEADS * HEAD_DIM   # 1024
QKV = 3 * INNER            # 3072
HIDDEN = 2048
CHUNKS = 6                 # shift, scale, gate, shift_ff, scale_ff, gate_ff
NORM_EPS = 1e-6            # norm1 / norm2: LayerNorm without affine
AFFINE_EPS = 1e-5          # attn.norm and the FeedForward LayerNorm (affine)
ATTN_SCALE = 0.125         # dim_head ** -0.5

# Build settings. torch.utils.cpp_extension adds no fast-math flags of its own.
SOURCE = Path(__file__).resolve().parent / 'csrc' / 'persistent_prefix.cu'
EXTENSION_NAME = 'lewm_persistent_prefix'
CUDA_FLAGS = ('-O3', '-arch=sm_89', '-lineinfo')
FORBIDDEN_FLAGS = ('--use_fast_math', '-use_fast_math', '-ftz=true', '--ftz=true',
                   '-prec-div=false', '--prec-div=false', '-prec-sqrt=false', '--prec-sqrt=false')
DEFAULT_CUDA_HOME = '/usr/local/cuda-12.8'  # the L4 instance's toolkit (matches torch 2.8.0+cu128)

# Kernel variants, in the order of VARIANT_NAMES in csrc/persistent_prefix.cu (the extension's
# variant index is the position in this tuple). Knobs per variant:
#   name          threads  blocks/SM  B/E tile  D/F tile  split-K  LN once  float4 weights
#   default       256      1          32        16x16     1        no       yes
#   df8x16        256      1          32        8x16      1        no       yes
#   df4x32        256      1          32        4x32      1        no       yes
#   splitk2       256      1          32        16x16     2        no       yes
#   splitk4       256      1          32        16x16     4        no       yes
#   t128x2        128      2          16        8x16      1        no       yes
#   t512          512      1          32        16x16     1        no       yes
#   be16          256      1          16        16x16     1        no       yes
#   be64          256      1          64        16x16     1        no       yes
#   lnonce        256      1          32        16x16     1        yes      yes
#   scalar        256      1          32        16x16     1        no       no
#   be16_df8x16   256      1          16        8x16      1        no       yes
VARIANT_NAMES = ('default', 'df8x16', 'df4x32', 'splitk2', 'splitk4', 't128x2', 't512', 'be16', 'be64',
                 'lnonce', 'scalar', 'be16_df8x16')
DEFAULT_VARIANT = 'default'
VARIANT_ENV = 'LEWM_PERSIST_VARIANT'
ENV_VARIANT = 'env'  # option value: take the variant name from the VARIANT_ENV environment variable

# Timing buffer layout (see csrc/persistent_prefix.cu): per layer one stamp at the end of each phase,
# then the kernel start and end, then per (layer, phase, block) the grid.sync wait in ns.
PHASE_NAMES = ('A', 'B', 'C', 'D', 'E_norm', 'E', 'F')
STAMPS = len(PHASE_NAMES)
TIMING_START = LAYERS * STAMPS
TIMING_END = LAYERS * STAMPS + 1
TIMING_WAITS = LAYERS * STAMPS + 2

_VARIANT = DEFAULT_VARIANT  # module-level choice for persistent_blocks(variant=None)


def check_prefix_impl(prefix_impl):
    if prefix_impl not in PREFIX_IMPLS:
        raise ValueError(f'prefix_impl must be one of {PREFIX_IMPLS}, got {prefix_impl!r}')


def uses_kernel(rows, position):
    """True when a prefix step of `rows` rows at `position` runs the kernel (or its reference twin).

    Under torch.compile(dynamic=False) rows is a static Python int, so this is decided at trace time.
    """
    if position > MAX_POSITION:
        return False
    return rows <= MAX_ROWS


def check_step_shapes(rows, position):
    if position < 0 or position > MAX_POSITION:
        raise ValueError(f'persistent prefix step: position must be 0, 1 or 2, got {position}')
    if rows < 1 or rows > MAX_ROWS:
        raise ValueError(f'persistent prefix step: needs 1 <= M <= {MAX_ROWS} rows, got {rows}')


# --------------------------------------------------------------------------------------------------
# Kernel variants
# --------------------------------------------------------------------------------------------------

def check_variant(name):
    """`name` must be one of VARIANT_NAMES."""
    if name not in VARIANT_NAMES:
        raise ValueError(f'persistent prefix variant must be one of {VARIANT_NAMES}, got {name!r}')


def check_variant_option(name):
    """A variant option: a name in VARIANT_NAMES or ENV_VARIANT. Never reads the environment."""
    if name == ENV_VARIANT:
        return
    if name not in VARIANT_NAMES:
        raise ValueError(f'persistent prefix variant must be one of {VARIANT_NAMES} or '
                         f'{ENV_VARIANT!r} (read ${VARIANT_ENV}), got {name!r}')


def variant_index(name):
    """Index of variant `name` in the extension (its position in VARIANT_NAMES)."""
    check_variant(name)
    return VARIANT_NAMES.index(name)


def set_variant(name):
    """Choose the variant persistent_blocks uses when it gets variant=None."""
    global _VARIANT
    check_variant(name)
    _VARIANT = name


def get_variant():
    return _VARIANT


def resolve_variant(name):
    """A variant option -> a name in VARIANT_NAMES.

    ENV_VARIANT ('env') reads the VARIANT_ENV environment variable (surrounding spaces are ignored);
    it must be set to a known name. Any other value must already be a known name.
    """
    if name != ENV_VARIANT:
        check_variant(name)
        return name
    value = os.environ.get(VARIANT_ENV)
    if value is None:
        raise ValueError(f'persistent prefix variant {ENV_VARIANT!r} needs the environment variable '
                         f'{VARIANT_ENV} (one of {VARIANT_NAMES}), but it is not set')
    value = value.strip()
    if not value:
        raise ValueError(f'persistent prefix variant {ENV_VARIANT!r}: the environment variable {VARIANT_ENV} '
                         f'is empty; set it to one of {VARIANT_NAMES}')
    if value not in VARIANT_NAMES:
        raise ValueError(f'persistent prefix variant {ENV_VARIANT!r}: {VARIANT_ENV}={value!r} is not one of '
                         f'{VARIANT_NAMES}')
    return value


def timing_numel(grid):
    """Number of int64 values in the timing buffer of a launch with `grid` blocks."""
    return TIMING_WAITS + LAYERS * STAMPS * grid


# --------------------------------------------------------------------------------------------------
# Weight packing
# --------------------------------------------------------------------------------------------------

def require(condition, message):
    if not condition:
        raise ValueError(f'persistent prefix: {message}')


def check_model(model):
    """The kernel hard-codes the predictor's sizes, LayerNorm eps values and bias layout: check them."""
    # The kernel skips every Dropout (p = 0.1 in to_out and the MLP), which is only exact in eval mode.
    require(not model.training, 'the model must be in eval mode (dropout off)')
    layers = model.predictor.transformer.layers
    require(len(layers) == LAYERS, f'expected {LAYERS} predictor blocks, got {len(layers)}')
    for index, block in enumerate(layers):
        where = f'block {index}'
        for norm in (block.norm1, block.norm2):
            require(norm.eps == NORM_EPS and not norm.elementwise_affine,
                    f'{where}: norm1 / norm2 must be LayerNorm(eps=1e-6) without affine')
        attn = block.attn
        require(attn.heads == HEADS and attn.scale == ATTN_SCALE, f'{where}: expected 16 heads of 64')
        require(attn.norm.eps == AFFINE_EPS and attn.norm.weight is not None and attn.norm.bias is not None,
                f'{where}: attn.norm must be LayerNorm(eps=1e-5) with weight and bias')
        require(tuple(attn.to_qkv.weight.shape) == (QKV, DIM) and attn.to_qkv.bias is None,
                f'{where}: to_qkv must be Linear(192, 3072) without bias')
        to_out = attn.to_out[0]
        require(tuple(to_out.weight.shape) == (DIM, INNER) and to_out.bias is not None,
                f'{where}: to_out must be Linear(1024, 192) with bias')
        norm = block.mlp.net[0]
        first = block.mlp.net[1]
        gelu = block.mlp.net[2]
        second = block.mlp.net[4]
        require(norm.eps == AFFINE_EPS and norm.weight is not None and norm.bias is not None,
                f'{where}: the FeedForward LayerNorm must have eps=1e-5 with weight and bias')
        require(tuple(first.weight.shape) == (HIDDEN, DIM) and first.bias is not None,
                f'{where}: the first MLP layer must be Linear(192, 2048)')
        require(isinstance(gelu, torch.nn.GELU) and gelu.approximate == 'none',
                f'{where}: the MLP activation must be the exact (erf) GELU')
        require(tuple(second.weight.shape) == (DIM, HIDDEN) and second.bias is not None,
                f'{where}: the second MLP layer must be Linear(2048, 192)')


def stack_layers(tensors, device):
    """Stack per-layer parameters into one contiguous FP32 buffer on `device` (a copy)."""
    stacked = torch.stack([tensor.detach() for tensor in tensors])
    return stacked.to(device=device, dtype=torch.float32).contiguous()


class PackedPrefixWeights:
    """The predictor blocks' weights packed for the kernel (a copy; the weights are fixed).

    ln [6, 4, 192]: attn.norm weight, attn.norm bias, FeedForward LayerNorm weight, bias.
    wqkv [6, 3072, 192], wout [6, 192, 1024], bout [6, 192],
    w1 [6, 2048, 192], b1 [6, 2048], w2 [6, 192, 2048], b2 [6, 192].
    """

    def __init__(self, model, device):
        check_model(model)
        layers = model.predictor.transformer.layers
        with torch.no_grad():
            ln_rows = []
            for block in layers:
                norm = block.mlp.net[0]
                rows = (block.attn.norm.weight, block.attn.norm.bias, norm.weight, norm.bias)
                ln_rows.append(torch.stack(rows))
            self.ln = stack_layers(ln_rows, device)
            self.wqkv = stack_layers([block.attn.to_qkv.weight for block in layers], device)
            self.wout = stack_layers([block.attn.to_out[0].weight for block in layers], device)
            self.bout = stack_layers([block.attn.to_out[0].bias for block in layers], device)
            self.w1 = stack_layers([block.mlp.net[1].weight for block in layers], device)
            self.b1 = stack_layers([block.mlp.net[1].bias for block in layers], device)
            self.w2 = stack_layers([block.mlp.net[4].weight for block in layers], device)
            self.b2 = stack_layers([block.mlp.net[4].bias for block in layers], device)

    def tensors(self):
        """The buffers in the custom op's argument order."""
        return (self.ln, self.wqkv, self.wout, self.bout, self.w1, self.b1, self.w2, self.b2)


# model -> {device string: PackedPrefixWeights}
_PACKED_CACHE = weakref.WeakKeyDictionary()


def get_packed_weights(model, device):
    """Cached PackedPrefixWeights of `model` on `device`. Call it eagerly, outside torch.compile."""
    per_model = _PACKED_CACHE.get(model)
    if per_model is None:
        per_model = {}
        _PACKED_CACHE[model] = per_model
    key = str(torch.device(device))
    packed = per_model.get(key)
    if packed is None:
        packed = PackedPrefixWeights(model, device)
        per_model[key] = packed
    return packed


# --------------------------------------------------------------------------------------------------
# K/V cache layout: fast_prefix_step's per-layer list <-> the kernel's packed [6, M, 16, p, 64]
# --------------------------------------------------------------------------------------------------

def pack_cache(cache, x0, position):
    """Per-layer cache [(k, v) of [M, 16, p, 64]] -> (k_cache, v_cache) of [6, M, 16, p, 64].

    Position 0 has no cache: empty [6, M, 16, 0, 64] tensors.
    """
    rows = x0.shape[0]
    if position == 0:
        k_cache = x0.new_empty((LAYERS, rows, HEADS, 0, HEAD_DIM))
        v_cache = x0.new_empty((LAYERS, rows, HEADS, 0, HEAD_DIM))
        return k_cache, v_cache
    keys = [k for k, v in cache]
    values = [v for k, v in cache]
    return torch.stack(keys), torch.stack(values)


def unpack_cache(k_full, v_full):
    """[6, M, 16, p + 1, 64] -> per-layer list of (k, v) views, the layout fast_prefix_step returns."""
    cache = []
    for layer in range(k_full.shape[0]):
        cache.append((k_full[layer], v_full[layer]))
    return cache


# --------------------------------------------------------------------------------------------------
# CUDA extension (lazy JIT build)
# --------------------------------------------------------------------------------------------------

_EXTENSION = None


def check_build_flags(flags):
    for flag in flags:
        if flag in FORBIDDEN_FLAGS:
            raise ValueError(f'persistent prefix: {flag} breaks strict FP32')


def build_directory():
    """Build directory in ~/.cache (not the repository), one per torch version."""
    version = torch.__version__.replace('+', '_')
    return os.path.join(os.path.expanduser('~'), '.cache', 'lewm_persistent_prefix', f'torch-{version}')


def prepare_build_environment():
    """CUDA_HOME and ninja for torch.utils.cpp_extension.

    The venv python may run without the venv being activated, so the `ninja` that pip installed next to
    it may not be on PATH, where cpp_extension looks for it.
    """
    if not os.environ.get('CUDA_HOME') and os.path.isdir(DEFAULT_CUDA_HOME):
        os.environ['CUDA_HOME'] = DEFAULT_CUDA_HOME
    if shutil.which('ninja') is None:
        python_bin = os.path.dirname(sys.executable)
        if os.path.exists(os.path.join(python_bin, 'ninja')):
            os.environ['PATH'] = python_bin + os.pathsep + os.environ.get('PATH', '')


def load_extension():
    """Build (first call only, about a minute) and load the CUDA extension."""
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    if not torch.cuda.is_available():
        raise RuntimeError('lewm::persistent_prefix_step needs CUDA (use prefix_impl="reference" here)')
    check_build_flags(CUDA_FLAGS)
    prepare_build_environment()
    from torch.utils import cpp_extension
    # cpp_extension reads CUDA_HOME once, when it is first imported (possibly before this call).
    if cpp_extension.CUDA_HOME is None and os.path.isdir(DEFAULT_CUDA_HOME):
        cpp_extension.CUDA_HOME = DEFAULT_CUDA_HOME
    directory = build_directory()
    os.makedirs(directory, exist_ok=True)
    extension = cpp_extension.load(name=EXTENSION_NAME, sources=[str(SOURCE)],
                                   extra_cuda_cflags=list(CUDA_FLAGS), build_directory=directory,
                                   verbose=True)
    check_extension(extension)
    _EXTENSION = extension
    return _EXTENSION


def check_extension(extension):
    """The built extension must have the same variants (same order) and timing layout as this module."""
    names = tuple(extension.variant_names)
    if names != VARIANT_NAMES:
        raise RuntimeError(f'persistent prefix: the extension has variants {names}, '
                           f'persistent_prefix.VARIANT_NAMES is {VARIANT_NAMES}')
    if extension.timing_stamps != STAMPS:
        raise RuntimeError(f'persistent prefix: the extension has {extension.timing_stamps} timing stamps '
                           f'per layer, expected {STAMPS}')


def cuda_device_index(device=None):
    """CUDA device index of `device` (None or a device without an index: the current device)."""
    if device is None:
        return torch.cuda.current_device()
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError(f'persistent prefix: needs a CUDA device, got {device}')
    if device.index is None:
        return torch.cuda.current_device()
    return device.index


def launch_info(variant, rows, device=None):
    """dict(grid, threads, smem_bytes) of a kernel launch of `variant` with `rows` rows on `device`."""
    check_variant(variant)
    check_step_shapes(rows, 0)
    extension = load_extension()
    grid, threads, smem_bytes = extension.launch_info(variant_index(variant), rows, cuda_device_index(device))
    return dict(grid=int(grid), threads=int(threads), smem_bytes=int(smem_bytes))


# --------------------------------------------------------------------------------------------------
# Custom op
# --------------------------------------------------------------------------------------------------

@torch.library.custom_op('lewm::persistent_prefix_step', mutates_args=())
def persistent_prefix_step(x0: torch.Tensor, mods: torch.Tensor, k_cache: torch.Tensor,
                           v_cache: torch.Tensor, ln: torch.Tensor, wqkv: torch.Tensor,
                           wout: torch.Tensor, bout: torch.Tensor, w1: torch.Tensor,
                           b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor,
                           position: int, variant: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All 6 blocks of one prefix step in one cooperative kernel launch.

    x0 [M, 192] block-stack input, mods [M, 6, 6, 192], k_cache / v_cache [6, M, 16, p, 64], then the
    PackedPrefixWeights buffers, the position and the kernel variant (a name in VARIANT_NAMES; static
    under torch.compile). Returns (x_out [M, 192], k_full, v_full [6, M, 16, p + 1, 64]). Timing is off.
    """
    if x0.device.type != 'cuda':
        raise RuntimeError(f'lewm::persistent_prefix_step runs on CUDA only, got {x0.device}')
    check_step_shapes(x0.shape[0], position)
    index = variant_index(variant)
    extension = load_extension()
    inputs = [x0, mods, k_cache, v_cache, ln, wqkv, wout, bout, w1, b1, w2, b2]
    contiguous = [tensor.contiguous() for tensor in inputs]
    no_timing = torch.empty(0, dtype=torch.int64, device=x0.device)
    x_out, k_full, v_full = extension.forward(*contiguous, position, index, no_timing)
    return x_out, k_full, v_full


@persistent_prefix_step.register_fake
def _persistent_prefix_step_fake(x0, mods, k_cache, v_cache, ln, wqkv, wout, bout, w1, b1, w2, b2,
                                 position, variant):
    rows = x0.shape[0]
    check_step_shapes(rows, position)
    check_variant(variant)
    x_out = x0.new_empty((rows, DIM))
    k_full = x0.new_empty((LAYERS, rows, HEADS, position + 1, HEAD_DIM))
    v_full = x0.new_empty((LAYERS, rows, HEADS, position + 1, HEAD_DIM))
    return x_out, k_full, v_full


def persistent_blocks(x0, mods_rows, k_cache, v_cache, packed, position, variant=None):
    """The 6 blocks of one prefix step with the CUDA kernel: (x_out, k_full, v_full).

    variant: a name in VARIANT_NAMES, or None for the module-level choice (set_variant / get_variant).
    """
    if variant is None:
        variant = get_variant()
    return persistent_prefix_step(x0, mods_rows, k_cache, v_cache, *packed.tensors(), position, variant)


# --------------------------------------------------------------------------------------------------
# Per-phase timing (debug only)
# --------------------------------------------------------------------------------------------------

def summarize_timing(raw_buffers, grid):
    """Medians (ns) of raw timing buffers of a kernel with `grid` blocks; a pure function (no CUDA).

    raw_buffers: one flat sequence of timing_numel(grid) ints per kernel call (layout in
    csrc/persistent_prefix.cu). Phase durations walk the stamps in order (start, A0, B0, ..., F0,
    A1, ..., F5, end): each phase lasts from the previous stamp to its own stamp, and 'final' is
    end - F5. Sync waits: per call, the MAX over blocks of the wait in the grid.sync that ends a
    phase (0 for phases without one). Totals over layers are summed per call first, then the median
    over calls is taken.
    """
    if len(raw_buffers) == 0:
        raise ValueError('summarize_timing needs at least one timing buffer')
    expected = timing_numel(grid)
    durations = {name: [[] for _ in range(LAYERS)] for name in PHASE_NAMES}
    duration_totals = {name: [] for name in PHASE_NAMES}
    waits = {name: [[] for _ in range(LAYERS)] for name in PHASE_NAMES}
    wait_totals = {name: [] for name in PHASE_NAMES}
    finals = []
    kernels = []
    for raw in raw_buffers:
        values = [int(value) for value in raw]
        if len(values) != expected:
            raise ValueError(f'a timing buffer for a grid of {grid} blocks has {expected} values, '
                             f'got {len(values)}')
        start = values[TIMING_START]
        end = values[TIMING_END]
        call_durations = {name: 0 for name in PHASE_NAMES}
        call_waits = {name: 0 for name in PHASE_NAMES}
        previous = start
        for layer in range(LAYERS):
            for stamp, name in enumerate(PHASE_NAMES):
                slot = layer * STAMPS + stamp
                duration = values[slot] - previous
                previous = values[slot]
                durations[name][layer].append(duration)
                call_durations[name] += duration
                first = TIMING_WAITS + slot * grid
                wait = max(values[first:first + grid])
                waits[name][layer].append(wait)
                call_waits[name] += wait
        for name in PHASE_NAMES:
            duration_totals[name].append(call_durations[name])
            wait_totals[name].append(call_waits[name])
        finals.append(end - previous)
        kernels.append(end - start)

    phase_ns = {}
    phase_total_ns = {}
    sync_wait_max_ns = {}
    sync_wait_max_total_ns = {}
    for name in PHASE_NAMES:
        phase_ns[name] = [statistics.median(samples) for samples in durations[name]]
        phase_total_ns[name] = statistics.median(duration_totals[name])
        sync_wait_max_ns[name] = [statistics.median(samples) for samples in waits[name]]
        sync_wait_max_total_ns[name] = statistics.median(wait_totals[name])
    return dict(
        calls=len(raw_buffers),
        phases=list(PHASE_NAMES),
        phase_ns=phase_ns,
        phase_total_ns=phase_total_ns,
        final_ns=statistics.median(finals),
        kernel_ns=statistics.median(kernels),
        sync_wait_max_ns=sync_wait_max_ns,
        sync_wait_max_total_ns=sync_wait_max_total_ns,
    )


def random_step_inputs(rows, position, device, seed):
    """Seeded random (x0, mods, k_cache, v_cache) of one prefix step on `device`."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x0 = torch.randn(rows, DIM, device=device, generator=gen)
    mods = torch.randn(rows, LAYERS, CHUNKS, DIM, device=device, generator=gen)
    k_cache = torch.randn(LAYERS, rows, HEADS, position, HEAD_DIM, device=device, generator=gen)
    v_cache = torch.randn(LAYERS, rows, HEADS, position, HEAD_DIM, device=device, generator=gen)
    return x0, mods, k_cache, v_cache


@torch.inference_mode()
def profile_phases(model, rows, position, repeats=20, variant=DEFAULT_VARIANT, warmups=3, seed=0):
    """Per-phase timing of the kernel on seeded random inputs (CUDA, debug only).

    Calls the extension directly (no custom op, CUDA graph or torch.compile) with timing on; the
    timing buffer is zero-filled before every call, and the first `warmups` calls are not counted.
    Returns a JSON-able dict: the launch (variant, rows, position, grid, threads, smem_bytes, repeats)
    plus summarize_timing's medians.
    """
    check_variant(variant)
    check_step_shapes(rows, position)
    if repeats < 1:
        raise ValueError(f'profile_phases needs repeats >= 1, got {repeats}')
    extension = load_extension()
    device = torch.device('cuda', torch.cuda.current_device())
    packed = get_packed_weights(model, device)
    info = launch_info(variant, rows, device)
    inputs = random_step_inputs(rows, position, device, seed)
    index = variant_index(variant)
    timing = torch.zeros(timing_numel(info['grid']), dtype=torch.int64, device=device)
    raw_buffers = []
    for call in range(warmups + repeats):
        timing.zero_()
        extension.forward(*inputs, *packed.tensors(), position, index, timing)
        if call >= warmups:
            raw_buffers.append(timing.tolist())  # waits for the kernel
    record = dict(variant=variant, rows=rows, position=position, grid=info['grid'],
                  threads=info['threads'], smem_bytes=info['smem_bytes'], repeats=repeats,
                  warmups=warmups, seed=seed)
    record.update(summarize_timing(raw_buffers, info['grid']))
    return record


# --------------------------------------------------------------------------------------------------
# Reference: the same phases in plain PyTorch
# --------------------------------------------------------------------------------------------------

def modulated_norm(x, shift, scale, weight, bias):
    """Phases A / E: LN_affine(LN_plain(x) * (1 + scale) + shift)."""
    normed = F.layer_norm(x, (DIM,), eps=NORM_EPS)
    modulated = normed * (1 + scale) + shift
    return F.layer_norm(modulated, (DIM,), weight, bias, eps=AFFINE_EPS)


def reference_blocks(x0, mods_rows, k_cache, v_cache, packed, position):
    """persistent_blocks in plain PyTorch (any device), phase by phase like the kernel.

    Same inputs and outputs: (x_out [M, 192], k_full, v_full [6, M, 16, p + 1, 64]).
    """
    rows = x0.shape[0]
    x = x0
    keys = []
    values = []
    for layer in range(LAYERS):
        m = mods_rows[:, layer]  # [M, 6, 192] in fast_rollout.CHUNKS order
        shift = m[:, 0]
        scale = m[:, 1]
        gate = m[:, 2]
        shift_ff = m[:, 3]
        scale_ff = m[:, 4]
        gate_ff = m[:, 5]
        ln = packed.ln[layer]

        # A: attention input.
        t = modulated_norm(x, shift, scale, ln[0], ln[1])
        # B: q, k, v; the new k / v are appended to the cache as slot `position`.
        qkv = F.linear(t, packed.wqkv[layer])
        q, k, v = qkv.split(INNER, dim=1)
        k = k.reshape(rows, HEADS, 1, HEAD_DIM)
        v = v.reshape(rows, HEADS, 1, HEAD_DIM)
        k_full = torch.cat((k_cache[layer], k), dim=2)
        v_full = torch.cat((v_cache[layer], v), dim=2)
        # C: the new query over the position + 1 keys (optimized.explicit_attention with one query).
        q = q.reshape(rows, HEADS, 1, HEAD_DIM)
        scores = (q * k_full).sum(-1) * ATTN_SCALE  # [M, 16, keys]
        weights = scores.softmax(-1)
        value = (weights.unsqueeze(-1) * v_full).sum(-2)  # [M, 16, 64]
        value = value.reshape(rows, INNER)
        # D: x += gate * to_out(value).
        out = F.linear(value, packed.wout[layer], packed.bout[layer])
        x = x + gate * out
        # E: MLP input and hidden layer.
        h = modulated_norm(x, shift_ff, scale_ff, ln[2], ln[3])
        u = F.gelu(F.linear(h, packed.w1[layer], packed.b1[layer]))
        # F: x += gate_ff * mlp_out.
        y = F.linear(u, packed.w2[layer], packed.b2[layer])
        x = x + gate_ff * y

        keys.append(k_full)
        values.append(v_full)
    return x, torch.stack(keys), torch.stack(values)
