"""Prefetch the depth-0 predictor weights into L2 on a side stream (I34).

Depth 0 is the first use of about 36 MB of predictor weights in each CEM round, and depth 4 evicts
them from the 48 MB L2. The conditioning stage that runs just before depth 0 is compute-bound, so
this module asks for the depth-0 weights on a second stream while the conditioning runs.

PrefetchRound forks the side stream before the compiled round and joins it after the round. The
prefetch writes nothing the round reads, so the join point does not affect correctness, and the
compiled round stays unchanged (bitwise equal results). A captured fork must be joined before the
CUDA graph capture ends. On CPU (plan None) the round runs alone.

The kernel (csrc/l2_prefetch.cu) supports 'prefetch', 'evict_last', 'load' and 'demote' hints.
The runner only uses 'prefetch': evict_last priority outlives the request and would bias the next
config in an interleaved benchmark. 'demote' resets evict_last lines to normal priority.
"""
import os
from pathlib import Path

import torch

import persistent_prefix as PP

SOURCE = Path(__file__).resolve().parent / 'csrc' / 'l2_prefetch.cu'
EXTENSION_NAME = 'lewm_l2_prefetch'
CUDA_FLAGS = ('-O3', '-arch=sm_89', '-lineinfo')

# Runner modes. 'cond': plain prefetch.global.L2 during the conditioning.
MODES = ('off', 'cond')
MODE_HINTS = {'cond': 'prefetch'}
# Kernel hints, in the order of the kernel's hint codes. 'demote' needs step LINE_BYTES.
HINTS = ('prefetch', 'evict_last', 'load', 'demote')
# Bytes between two requests. 32 = one request per 32-byte L2 sector, so every sector is requested
# even if a prefetch only fills the sector it names.
STEPS = (32, 64, 128)
DEFAULT_STEP = 32
LINE_BYTES = 128   # range starts are aligned down to an L2 line
BLOCKS_PER_SM = 2
THREADS = 256

_EXTENSION = None


# --------------------------------------------------------------------------------------------------
# Extension (lazy JIT build, like narrow_gemm.py)
# --------------------------------------------------------------------------------------------------

def check_build_flags(flags):
    for flag in flags:
        if flag in PP.FORBIDDEN_FLAGS:
            raise ValueError(f'l2_prefetch: {flag} is not allowed')


def build_directory():
    """Build directory in ~/.cache (not the repository), one per torch version."""
    version = torch.__version__.replace('+', '_')
    return os.path.join(os.path.expanduser('~'), '.cache', 'lewm_l2_prefetch', f'torch-{version}')


def load_extension():
    """Build (first call only) and load the prefetch kernel."""
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    if not torch.cuda.is_available():
        raise RuntimeError('l2_prefetch needs CUDA')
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
    names = tuple(extension.hint_names)
    if names != HINTS:
        raise RuntimeError(f'l2_prefetch: the extension has hints {names}, expected {HINTS}')
    _EXTENSION = extension
    return _EXTENSION


# --------------------------------------------------------------------------------------------------
# Options
# --------------------------------------------------------------------------------------------------

def check_mode(mode):
    if mode not in MODES:
        raise ValueError(f'l2_prefetch must be one of {MODES}, got {mode!r}')


def check_hint(hint):
    if hint not in HINTS:
        raise ValueError(f'l2_prefetch hint must be one of {HINTS}, got {hint!r}')


def check_step(step):
    if step not in STEPS:
        raise ValueError(f'l2_prefetch step must be one of {STEPS}, got {step!r}')


def mode_hint(mode):
    """The kernel hint of a runner mode ('cond' -> 'prefetch')."""
    check_mode(mode)
    if mode == 'off':
        raise ValueError("l2_prefetch 'off' has no hint")
    return MODE_HINTS[mode]


# --------------------------------------------------------------------------------------------------
# What depth 0 reads
# --------------------------------------------------------------------------------------------------

def module_tensors(prefix, module):
    """[(name, tensor)] of the module's own floating-point parameters and buffers (not its children)."""
    out = []
    for name, tensor in module.named_parameters(recurse=False):
        out.append((f'{prefix}.{name}', tensor))
    for name, tensor in module.named_buffers(recurse=False):
        if tensor.is_floating_point():
            out.append((f'{prefix}.{name}', tensor))
    return out


def qkv_tensors(prefix, to_qkv, d0_shortcut):
    """The to_qkv rows depth 0 reads: only the K/V rows [inner:] with d0_shortcut (I20), else all of it."""
    if not d0_shortcut:
        return module_tensors(prefix, to_qkv)
    inner = to_qkv.weight.shape[0] // 3
    out = [(f'{prefix}.weight[{inner}:]', to_qkv.weight[inner:])]
    if to_qkv.bias is not None:
        out.append((f'{prefix}.bias[{inner}:]', to_qkv.bias[inner:]))
    return out


def depth0_tensors(model, d0_shortcut=True):
    """[(name, tensor)] read by the depth-0 prefix step, in use order.

    The adaLN modulation weights are left out: the conditioning stage reads them before depth 0.
    """
    p = model.predictor
    tf = p.transformer
    out = [('predictor.pos_embedding', p.pos_embedding)]
    out += module_tensors('transformer.input_proj', tf.input_proj)
    for i, block in enumerate(tf.layers):
        attn = block.attn
        mlp = block.mlp.net
        prefix = f'layers.{i}'
        out += module_tensors(f'{prefix}.norm1', block.norm1)
        out += module_tensors(f'{prefix}.attn.norm', attn.norm)
        out += qkv_tensors(f'{prefix}.attn.to_qkv', attn.to_qkv, d0_shortcut)
        out += module_tensors(f'{prefix}.attn.to_out.0', attn.to_out[0])
        out += module_tensors(f'{prefix}.norm2', block.norm2)
        out += module_tensors(f'{prefix}.mlp.net.0', mlp[0])
        out += module_tensors(f'{prefix}.mlp.net.1', mlp[1])
        out += module_tensors(f'{prefix}.mlp.net.4', mlp[4])
    out += module_tensors('transformer.norm', tf.norm)
    out += module_tensors('transformer.output_proj', tf.output_proj)
    for index, layer in enumerate(model.pred_proj.net):
        out += module_tensors(f'pred_proj.net.{index}', layer)
    return out


def tensor_range(tensor):
    """(start aligned down to LINE_BYTES, bytes from there to the tensor's end) of a contiguous tensor.

    Allocations are at least 512-byte aligned, so the aligned start stays inside the allocation.
    """
    if not tensor.is_contiguous():
        raise ValueError('l2_prefetch: only contiguous tensors can be prefetched')
    start = tensor.data_ptr()
    nbytes = tensor.numel() * tensor.element_size()
    offset = start % LINE_BYTES
    return start - offset, nbytes + offset


# --------------------------------------------------------------------------------------------------
# Plan and round driver
# --------------------------------------------------------------------------------------------------

class PrefetchPlan:
    """The depth-0 tensors as a device range table [n, 2] int64 (address, bytes), built once.

    The addresses are fixed when the plan is built, so the plan must be built after anything that moves the
    weights (l2_persist packing) and kept alive as long as a graph that launches it.
    """

    def __init__(self, tensors, device, hint='prefetch', step=DEFAULT_STEP, blocks=None, threads=THREADS):
        check_hint(hint)
        check_step(step)
        self.device = full_device(device)
        self.hint = hint
        self.step = step
        self.threads = threads
        self.names = []
        rows = []
        self.tensor_bytes = 0
        for name, tensor in tensors:
            if tensor.device != self.device:
                raise ValueError(f'l2_prefetch: {name} is on {tensor.device}, the plan is for {self.device}')
            start, nbytes = tensor_range(tensor)
            rows.append([start, nbytes])
            self.names.append(name)
            self.tensor_bytes += tensor.numel() * tensor.element_size()
        self.range_bytes = 0
        for _, nbytes in rows:
            self.range_bytes += nbytes
        self.ranges = torch.tensor(rows, dtype=torch.int64, device=self.device).reshape(-1, 2)
        if blocks is None:
            blocks = BLOCKS_PER_SM * sm_count(self.device)
        self.blocks = blocks

    def launch(self, hint=None, step=None):
        """Launch the prefetch kernel on the current CUDA stream (the plan's hint / step unless given)."""
        if hint is None:
            hint = self.hint
        if step is None:
            step = self.step
        check_hint(hint)
        check_step(step)
        if hint == 'demote' and step != LINE_BYTES:
            raise ValueError(f'l2_prefetch: the demote hint needs step {LINE_BYTES}, got {step}')
        extension = load_extension()
        extension.prefetch(self.ranges, HINTS.index(hint), step, self.blocks, self.threads)

    def demote(self):
        """Put every line of the plan back to the normal eviction priority (after an evict_last prefetch)."""
        self.launch(hint='demote', step=LINE_BYTES)

    def summary(self):
        return dict(tensors=len(self.names), tensor_bytes=self.tensor_bytes, range_bytes=self.range_bytes,
                    hint=self.hint, step=self.step, blocks=self.blocks, threads=self.threads,
                    first=self.names[:3], last=self.names[-3:])


def full_device(device):
    """torch.device with an index for CUDA ('cuda' -> 'cuda:<current>'), so it compares equal to a tensor's device."""
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    return device


def sm_count(device):
    if device.type != 'cuda':
        return 1
    return torch.cuda.get_device_properties(device).multi_processor_count


def build_plan(model, device, d0_shortcut=True, hint='prefetch', step=DEFAULT_STEP):
    """PrefetchPlan of the model's depth-0 tensors on `device`."""
    return PrefetchPlan(depth0_tensors(model, d0_shortcut), device, hint=hint, step=step)


class PrefetchRound:
    """A CEM round with the depth-0 prefetch on a side stream (fork before, join after).

    round_fn gets the same arguments and its result is returned unchanged. With plan None (CPU) only
    the round runs. stream_log counts prefetch launches, including those made during capture.
    """

    def __init__(self, round_fn, plan, side_stream):
        if plan is not None and side_stream is None:
            raise ValueError('PrefetchRound: a plan needs a side stream')
        self.round_fn = round_fn
        self.plan = plan
        self.side_stream = side_stream
        self.stream_log = dict(side_calls=0, captured_side_calls=0, main_stream_id=None, side_stream_id=None)

    def __call__(self, *args):
        if self.plan is None:
            return self.round_fn(*args)
        main = torch.cuda.current_stream(self.plan.device)
        # Fork: the prefetch starts when the main stream reaches this round.
        self.side_stream.wait_stream(main)
        with torch.cuda.stream(self.side_stream):
            capturing = torch.cuda.is_current_stream_capturing()
            self.plan.launch()
        self.note_side_call(main, capturing)
        out = self.round_fn(*args)
        # Join: needed for a valid capture; nothing reads the prefetch output.
        main.wait_stream(self.side_stream)
        return out

    def note_side_call(self, main, capturing):
        log = self.stream_log
        log['side_calls'] += 1
        if capturing:
            log['captured_side_calls'] += 1
        log['main_stream_id'] = main.stream_id
        log['side_stream_id'] = self.side_stream.stream_id
