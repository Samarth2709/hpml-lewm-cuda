"""Drop dead intermediates from L2 without writing them back to DRAM (T26).

Large FP32 intermediates (the QKV output, the attention output, the MLP hidden) are dead after
their last read, but L2 still writes them back to DRAM. `discard.global.L2` (sm_80+) invalidates a
128-byte line without a write-back, which saves DRAM traffic on the power-capped L4.

Only whole lines inside a tensor are dropped. A partial line at either end can hold live bytes of
a neighbouring tensor.

The op signature is `(x, after, token) -> ()` so that torch.compile keeps it and orders it:
  - x is read-only, so functionalization does not clone it.
  - `after` holds tensors that exist only once every reader of x has finished. The op reads them,
    so Inductor schedules it after their producers. They must be tensors the compiled round
    materializes anyway, otherwise the op forces an extra buffer.
  - token is a small per-device tensor the op declares as mutated (it never writes it). Mutating a
    graph input keeps the op from being removed as dead code. The token is made eagerly by
    prepare() before torch.compile traces the rollout.

Test hooks (eager): poison_mode() fills x with NaN instead of dropping it, spying() records every
call, site_log() records the label of every discard() call.
"""
import contextlib
import os
from pathlib import Path
import warnings

import torch

import persistent_prefix as PP

SOURCE = Path(__file__).resolve().parent / 'csrc' / 'l2_discard.cu'
EXTENSION_NAME = 'lewm_l2_discard'
CUDA_FLAGS = ('-O3', '-arch=sm_89', '-lineinfo')

# Rollout option values: None = off (default), 'd4' = the depth-4 merged stream step only,
# 'all' = every step of the rollout and the hoisted conditioning.
MODES = (None, 'd4', 'all')
LINE_BYTES = 128
THREADS = 256
MAX_BLOCKS = 1024
DEBUG_ENV = 'LEWM_L2_DISCARD_DEBUG'

_EXTENSION = None
_TOKENS = {}          # device string -> the token tensor of that device
_POISON = False       # poison_mode(): fill x with NaN instead of dropping it
_SPY = None           # spying(): list of (data_ptr, nbytes, shape)
_SITE_LOG = None      # site_log(): list of (label, shape) of the discard() calls
_WARNED = set()       # debug warnings already given


# --------------------------------------------------------------------------------------------------
# Extension (lazy JIT build, like l2_prefetch.py)
# --------------------------------------------------------------------------------------------------

def check_build_flags(flags):
    for flag in flags:
        if flag in PP.FORBIDDEN_FLAGS:
            raise ValueError(f'l2_discard: {flag} is not allowed')


def build_directory():
    """Build directory in ~/.cache (not the repository), one per torch version."""
    version = torch.__version__.replace('+', '_')
    return os.path.join(os.path.expanduser('~'), '.cache', 'lewm_l2_discard', f'torch-{version}')


def load_extension():
    """Build (first call only) and load the discard kernel."""
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    if not torch.cuda.is_available():
        raise RuntimeError('l2_discard needs CUDA')
    check_build_flags(CUDA_FLAGS)
    PP.prepare_build_environment()  # CUDA_HOME and ninja, like the other extensions
    from torch.utils import cpp_extension
    # cpp_extension reads CUDA_HOME once, when it is first imported (possibly before this call).
    if cpp_extension.CUDA_HOME is None and os.path.isdir(PP.DEFAULT_CUDA_HOME):
        cpp_extension.CUDA_HOME = PP.DEFAULT_CUDA_HOME
    directory = build_directory()
    os.makedirs(directory, exist_ok=True)
    extension = cpp_extension.load(name=EXTENSION_NAME, sources=[str(SOURCE)],
                                   extra_cuda_cflags=list(CUDA_FLAGS), build_directory=directory, verbose=True)
    if int(extension.line_bytes) != LINE_BYTES:
        raise RuntimeError(f'l2_discard: the extension has {extension.line_bytes}-byte lines, expected {LINE_BYTES}')
    _EXTENSION = extension
    return _EXTENSION


# --------------------------------------------------------------------------------------------------
# Options and line arithmetic
# --------------------------------------------------------------------------------------------------

def check_mode(mode):
    if mode not in MODES:
        raise ValueError(f'l2_discard must be one of {MODES}, got {mode!r}')


def whole_line_range(start, nbytes):
    """(first line address, number of lines) of the 128-byte lines entirely inside [start, start + nbytes).

    Rounds start up and the end down to a line boundary. Count is 0 when no whole line fits.
    """
    if nbytes <= 0:
        return start, 0
    first = (start + LINE_BYTES - 1) // LINE_BYTES * LINE_BYTES
    end = (start + nbytes) // LINE_BYTES * LINE_BYTES
    if end <= first:
        return first, 0
    return first, (end - first) // LINE_BYTES


def tensor_lines(x):
    """whole_line_range of a contiguous tensor's bytes, or None if x is not contiguous."""
    if not x.is_contiguous():
        return None
    nbytes = x.numel() * x.element_size()
    return whole_line_range(x.data_ptr(), nbytes)


def debug_enabled():
    return os.environ.get(DEBUG_ENV) == '1'


def warn_once(key, message):
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(message, stacklevel=3)


def launch_blocks(lines):
    """Blocks of THREADS threads for `lines` lines: one line per thread, at most MAX_BLOCKS (then grid-stride)."""
    blocks = (lines + THREADS - 1) // THREADS
    if blocks < 1:
        blocks = 1
    if blocks > MAX_BLOCKS:
        blocks = MAX_BLOCKS
    return blocks


# --------------------------------------------------------------------------------------------------
# Token (one per device, made eagerly before torch.compile traces a rollout)
# --------------------------------------------------------------------------------------------------

def device_key(device):
    """'cuda:0' for torch.device('cuda') too (the current device), so a key names one device."""
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    return str(device)


def prepare(device):
    """Return the token of `device`, creating it if missing.

    Call this eagerly before torch.compile traces the rollout. A token created inside a trace would
    be a graph intermediate, and the op would be removed.
    """
    key = device_key(device)
    token = _TOKENS.get(key)
    if token is None:
        if torch.compiler.is_compiling():
            raise RuntimeError(f'l2_discard: no token for {key}; call l2_discard.prepare(device) before torch.compile '
                               'traces the rollout')
        with torch.inference_mode(False):
            token = torch.zeros(1, dtype=torch.int32, device=key)
        _TOKENS[key] = token
    return token


# --------------------------------------------------------------------------------------------------
# The op
# --------------------------------------------------------------------------------------------------

@torch.library.custom_op('lewm::l2_discard', mutates_args=('token',))
def _discard_op(x: torch.Tensor, after: list[torch.Tensor], token: torch.Tensor) -> None:
    run_discard(x)


@_discard_op.register_fake
def _discard_fake(x, after, token):
    return None


def run_discard(x):
    """Drop x's whole L2 lines on CUDA; do nothing on other devices (unless a test hook is active)."""
    if _SPY is not None:
        _SPY.append((x.data_ptr(), x.numel() * x.element_size(), tuple(x.shape)))
    lines = tensor_lines(x)
    if lines is None:
        if debug_enabled():
            warn_once(('contiguous', tuple(x.shape)), f'l2_discard: a non-contiguous tensor {tuple(x.shape)} with '
                      f'strides {tuple(x.stride())} is not dropped')
        return
    if _POISON:
        x.fill_(float('nan'))
        return
    if x.device.type != 'cuda':
        return
    first, count = lines
    if count == 0:
        return
    extension = load_extension()
    extension.discard(first, count, x.device.index, launch_blocks(count), THREADS)


def discard(x, after, label=''):
    """Drop x's whole L2 lines once every tensor in `after` exists.

    Call it right after the last reader of x, with `after` = tensors made from that reader's result.
    x must be a fresh intermediate that nothing reads later, not a view of a live tensor.
    """
    if len(after) == 0:
        raise ValueError('l2_discard.discard needs at least one `after` tensor (it orders the discard)')
    if _SITE_LOG is not None and not torch.compiler.is_compiling():
        _SITE_LOG.append((label, tuple(x.shape)))
    token = prepare(x.device)
    torch.ops.lewm.l2_discard(x, list(after), token)


# --------------------------------------------------------------------------------------------------
# Test hooks
# --------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def poison_mode():
    """Inside: the op fills x with NaN instead of dropping it, on any device.

    If the rollout output stays finite and unchanged, no tensor was read after its discard.
    """
    global _POISON
    previous = _POISON
    _POISON = True
    try:
        yield
    finally:
        _POISON = previous


@contextlib.contextmanager
def spying():
    """Inside: every op call appends (data_ptr, nbytes, shape) to the yielded list."""
    global _SPY
    previous = _SPY
    calls = []
    _SPY = calls
    try:
        yield calls
    finally:
        _SPY = previous


@contextlib.contextmanager
def site_log():
    """Inside: every discard() call made outside torch.compile appends (label, shape) to the yielded list."""
    global _SITE_LOG
    previous = _SITE_LOG
    labels = []
    _SITE_LOG = labels
    try:
        yield labels
    finally:
        _SITE_LOG = previous
