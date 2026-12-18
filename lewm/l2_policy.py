"""L2 persistence controls for the predictor weights (I12, I45).

CUDA can reserve a "persisting" part of L2 and mark an address range (an access policy window) as
persisting, so the marked weights stay in L2 between depths and CEM rounds. Configs either pin all
predictor weights (l2_persist, I12) or a MiB budget of the weights depth 0 reads first
(l2_persist0=<MiB>, I45; 27 MiB was best).

Graph capture: we do not rely on stream capture copying the stream's window into kernel nodes.
capture() records with CUDAGraph(keep_graph=True), sets the window on every kernel node of the
captured graph, then instantiates it.

The persisting limit is device-global and outlives a request. benchmark.run calls
apply_for_config before every request so that each config starts from the right L2 state: modes
are 'normal' (limit 0, or the limit from before a budget), 'persist' (device maximum) and
'budget_<MiB>[w<MiB>][v]'. Every switch resets the persisting lines. CUDA is only called when the
mode changes.
"""
import contextlib
import os
import struct

import torch

import l2_resident as L2R
import persistent_prefix as PP

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csrc', 'l2_policy.cpp')
EXTENSION_NAME = 'lewm_l2_policy'
CXX_FLAGS = ('-O3',)

MODE_NORMAL = 'normal'     # persisting limit 0 (the CUDA default at process start)
MODE_PERSIST = 'persist'   # persisting limit = the device maximum
BUDGET_PREFIX = 'budget_'  # 'budget_<MiB>' = persisting limit of exactly <MiB> MiB (budget_mode)
MIB = 1024 * 1024

_EXTENSION = None
_MODES = {}  # device index -> the mode this module applied last; missing = MODE_NORMAL (CUDA default)
_NORMAL_LIMITS = {}  # device index -> the MODE_NORMAL limit before the last switch to a budget mode


# --------------------------------------------------------------------------------------------------
# Extension (lazy JIT build)
# --------------------------------------------------------------------------------------------------

def build_directory():
    """Build directory in ~/.cache (not the repository), one per torch version."""
    version = torch.__version__.replace('+', '_')
    return os.path.join(os.path.expanduser('~'), '.cache', 'lewm_l2_policy', f'torch-{version}')


def load_extension():
    """Build (first call only) and load the L2 policy extension."""
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    if not torch.cuda.is_available():
        raise RuntimeError('l2_policy needs CUDA')
    PP.prepare_build_environment()  # CUDA_HOME and ninja, like the other extensions
    from torch.utils import cpp_extension
    # cpp_extension reads CUDA_HOME once, when it is first imported (possibly before this call).
    if cpp_extension.CUDA_HOME is None and os.path.isdir(PP.DEFAULT_CUDA_HOME):
        cpp_extension.CUDA_HOME = PP.DEFAULT_CUDA_HOME
    directory = build_directory()
    os.makedirs(directory, exist_ok=True)
    _EXTENSION = cpp_extension.load(name=EXTENSION_NAME, sources=[SOURCE], extra_cflags=list(CXX_FLAGS),
                                    with_cuda=True, build_directory=directory, verbose=True)
    return _EXTENSION


def device_index(device=None):
    """CUDA device index of `device` (None or no index: the current device)."""
    if device is None:
        return torch.cuda.current_device()
    device = torch.device(device)
    if device.index is None:
        return torch.cuda.current_device()
    return device.index


def is_cuda(device):
    return torch.device(device).type == 'cuda'


# --------------------------------------------------------------------------------------------------
# Queries and the window of a buffer
# --------------------------------------------------------------------------------------------------

def info(device=None):
    """dict: l2_cache_bytes, max_persisting_l2_bytes, max_access_policy_window_bytes,
    persisting_l2_limit_bytes (current), cuda_runtime_version, device."""
    extension = load_extension()
    return dict(extension.l2_info(device_index(device)))


def window_for(buffer, l2_info, limit_bytes, start_bytes=0):
    """The access policy window of a packed weight buffer, starting start_bytes into it.

    num_bytes = min(buffer bytes - start_bytes, max window size) and
    hit_ratio = min(1, limit / num_bytes), so the persisting lines fit in the persisting part of L2.
    Returns dict(ptr, num_bytes, hit_ratio, buffer_bytes).
    """
    buffer_bytes = buffer.numel() * buffer.element_size()
    if start_bytes < 0 or start_bytes > buffer_bytes:
        raise ValueError(f'l2_policy: start_bytes must be in [0, {buffer_bytes}], got {start_bytes}')
    num_bytes = min(buffer_bytes - start_bytes, int(l2_info['max_access_policy_window_bytes']))
    hit_ratio = 0.0
    if num_bytes > 0:
        hit_ratio = min(1.0, float(limit_bytes) / float(num_bytes))
    return dict(ptr=int(buffer.data_ptr()) + int(start_bytes), num_bytes=int(num_bytes), hit_ratio=hit_ratio,
                buffer_bytes=int(buffer_bytes))


# --------------------------------------------------------------------------------------------------
# Stream windows (current torch CUDA stream)
# --------------------------------------------------------------------------------------------------

def set_stream_window(window):
    """Set `window` (a window_for dict) on the current torch CUDA stream."""
    load_extension().set_stream_window(window['ptr'], window['num_bytes'], window['hit_ratio'])


def clear_stream_window():
    load_extension().clear_stream_window()


def stream_window():
    """The current stream's window: dict(base_ptr, num_bytes, hit_ratio, hit_prop, miss_prop) (debug)."""
    return dict(load_extension().stream_window())


# --------------------------------------------------------------------------------------------------
# CUDA graph capture with a window
# --------------------------------------------------------------------------------------------------

def new_graph():
    """(graph, editable): CUDAGraph(keep_graph=True) when torch supports it, else a plain CUDAGraph.

    A non-editable graph can only rely on the capture stream's window.
    """
    try:
        return torch.cuda.CUDAGraph(keep_graph=True), True
    except TypeError:
        return torch.cuda.CUDAGraph(), False


@contextlib.contextmanager
def window_stream(device, window, priority=None):
    """Yield a new CUDA stream that carries `window`; the window is cleared on exit.

    priority: the stream priority (None for torch's default).
    """
    if priority is None:
        stream = torch.cuda.Stream(device=device)
    else:
        stream = torch.cuda.Stream(device=device, priority=priority)
    with torch.cuda.stream(stream):
        set_stream_window(window)
    try:
        yield stream
    finally:
        with torch.cuda.stream(stream):
            clear_stream_window()


def finish_graph(graph, window, editable):
    """Set the window on every kernel node, read it back, then instantiate the graph.

    Returns dict(set=..., readback=...) with node counts, or a note when the graph is not editable.
    """
    if not editable:
        return dict(note='torch without CUDAGraph(keep_graph=True): relying on the capture stream window')
    extension = load_extension()
    handle = int(graph.raw_cuda_graph())
    counts = dict(extension.set_graph_kernel_windows(handle, window['ptr'], window['num_bytes'],
                                                     window['hit_ratio']))
    readback = dict(extension.graph_kernel_windows(handle, window['ptr']))
    graph.instantiate()
    return dict(set=counts, readback=readback)


def stream_capture_inheritance(device, window, record):
    """Debug: count the kernel nodes that get the window from stream capture alone (no finish_graph)."""
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with window_stream(device, window) as stream:
        with torch.cuda.graph(graph, stream=stream):
            record()
    counts = dict(load_extension().graph_kernel_windows(int(graph.raw_cuda_graph()), window['ptr']))
    del graph
    return counts


def capture(device, window, record, priority=None):
    """Capture `record()` into a new CUDA graph whose kernel nodes all carry `window`.

    Returns (graph, node report). The capture runs on a private stream so no other capture inherits
    the window. Kernels from forked side streams are nodes of the same graph and get the window too.
    """
    graph, editable = new_graph()
    with window_stream(device, window, priority) as stream:
        with torch.cuda.graph(graph, stream=stream):
            record()
    nodes = finish_graph(graph, window, editable)
    return graph, nodes


# --------------------------------------------------------------------------------------------------
# Device-global persisting limit
# --------------------------------------------------------------------------------------------------

def current_mode(device):
    if not _MODES:
        return MODE_NORMAL  # nothing applied yet: the CUDA default
    return _MODES.get(device_index(device), MODE_NORMAL)


def enable_persisting(device=None):
    """Persisting limit = the device maximum. Returns the limit read back (bytes)."""
    extension = load_extension()
    index = device_index(device)
    maximum = int(extension.l2_info(index)['max_persisting_l2_bytes'])
    limit = int(extension.set_persisting_limit(index, maximum))
    _MODES[index] = MODE_PERSIST
    return limit


def disable_persisting(device=None):
    """Persisting limit 0 and every persisting line back to normal. Returns the limit read back."""
    extension = load_extension()
    index = device_index(device)
    extension.reset_persisting_lines()
    limit = int(extension.set_persisting_limit(index, 0))
    _MODES[index] = MODE_NORMAL
    return limit


def budget_mode(megabytes, window_mb=0, order=L2R.DEFAULT_DEPTH0_ORDER):
    """Mode name of a persisting budget of `megabytes` MiB, e.g. 'budget_27'.

    A larger window adds 'w<MiB>' ('budget_27w33'); order='value' adds 'v' ('budget_27v').
    Different names force a reset of the persisting lines when switching configs.
    """
    L2R.check_depth0_order(order)
    name = f'{BUDGET_PREFIX}{int(megabytes)}'
    if window_mb > megabytes:
        name = f'{name}w{int(window_mb)}'
    if order == 'value':
        name = f'{name}v'
    return name


def is_budget_mode(mode):
    return mode.startswith(BUDGET_PREFIX)


def check_budget(megabytes):
    """l2_persist0's value: an int >= 0 (0 = off)."""
    if isinstance(megabytes, bool) or not isinstance(megabytes, int) or megabytes < 0:
        raise ValueError(f'l2_persist0 must be an int >= 0 (MiB), got {megabytes!r}')


def check_window(window_mb, megabytes):
    """l2_persist0_window's value: an int >= 0 (0 = same as the budget). Nonzero needs a budget <= it."""
    if isinstance(window_mb, bool) or not isinstance(window_mb, int) or window_mb < 0:
        raise ValueError(f'l2_persist0_window must be an int >= 0 (MiB), got {window_mb!r}')
    if window_mb == 0:
        return
    if megabytes <= 0:
        raise ValueError('l2_persist0_window needs l2_persist0 > 0')
    if window_mb < megabytes:
        raise ValueError(f'l2_persist0_window ({window_mb} MiB) must be >= l2_persist0 ({megabytes} MiB)')


def clamp_budget_bytes(megabytes, maximum):
    """The persisting limit to request: `megabytes` MiB, capped at the device maximum (bytes)."""
    wanted = int(megabytes) * MIB
    if wanted > maximum:
        return int(maximum)
    return wanted


def float32_value(value):
    """`value` as the float32 that C++ static_cast<float> gives (round to nearest), back as a Python float."""
    packed = struct.pack('f', value)
    return struct.unpack('f', packed)[0]


def float32_below(value):
    """The next float32 below a positive float32 `value` (one step down)."""
    bits = struct.unpack('I', struct.pack('f', value))[0]
    lower = struct.pack('I', bits - 1)
    return struct.unpack('f', lower)[0]


def hit_ratio_within(limit_bytes, num_bytes):
    """Hit ratio of a window of `num_bytes` under a persisting limit of `limit_bytes`.

    1.0 when the window fits. Otherwise limit / num_bytes as the float32 CUDA stores, rounded down
    so that num_bytes * hitRatio <= limit_bytes. 0.0 for an empty window or no limit.
    """
    if num_bytes <= 0 or limit_bytes <= 0:
        return 0.0
    if num_bytes <= limit_bytes:
        return 1.0
    ratio = float32_value(float(limit_bytes) / float(num_bytes))
    while ratio > 0.0 and ratio * num_bytes > limit_bytes:
        ratio = float32_below(ratio)
    return ratio


def set_persisting_budget(megabytes, device=None, window_mb=0, order=L2R.DEFAULT_DEPTH0_ORDER):
    """Reset the persisting lines, then set the persisting limit to `megabytes` MiB.

    The budget is capped at the device maximum (33 MiB on the L4). window_mb and order only affect
    the mode name. Coming from MODE_NORMAL, the previous limit is saved for restore_normal_limit.
    Returns the limit read back (the driver may round it).
    """
    check_budget(megabytes)
    check_window(window_mb, megabytes)
    L2R.check_depth0_order(order)
    extension = load_extension()
    index = device_index(device)
    info_now = extension.l2_info(index)
    maximum = int(info_now['max_persisting_l2_bytes'])
    wanted = clamp_budget_bytes(megabytes, maximum)
    if current_mode(device) == MODE_NORMAL:
        _NORMAL_LIMITS[index] = int(info_now['persisting_l2_limit_bytes'])
    extension.reset_persisting_lines()
    limit = int(extension.set_persisting_limit(index, wanted))
    _MODES[index] = budget_mode(megabytes, window_mb, order)
    return limit


def restore_normal_limit(device=None):
    """Reset the persisting lines and restore the limit saved by set_persisting_budget (default 0).

    Returns the limit read back.
    """
    extension = load_extension()
    index = device_index(device)
    extension.reset_persisting_lines()
    limit = int(extension.set_persisting_limit(index, _NORMAL_LIMITS.get(index, 0)))
    _MODES[index] = MODE_NORMAL
    return limit


def apply_mode(persist, device, budget_mb=0, window_mb=0, order=L2R.DEFAULT_DEPTH0_ORDER):
    """Put the device in MODE_PERSIST (persist=True), a budget mode (budget_mb > 0) or MODE_NORMAL.

    Calls CUDA only when the mode changes and returns True in that case. Going back to MODE_NORMAL
    from a budget mode restores the earlier limit; from MODE_PERSIST it sets limit 0.
    A non-CUDA device is left alone.
    """
    if not is_cuda(device):
        return False
    wanted = MODE_NORMAL
    if persist:
        wanted = MODE_PERSIST
    elif budget_mb > 0:
        wanted = budget_mode(budget_mb, window_mb, order)
    current = current_mode(device)
    if current == wanted:
        return False
    if wanted == MODE_PERSIST:
        enable_persisting(device)
    elif wanted != MODE_NORMAL:
        set_persisting_budget(budget_mb, device, window_mb, order)
    elif is_budget_mode(current):
        restore_normal_limit(device)
    else:
        disable_persisting(device)
    return True


def check_max_r(max_r, megabytes):
    """l2_persist0_max_r's value: an int >= 0 (0 = budget at every R). Nonzero needs a budget."""
    if isinstance(max_r, bool) or not isinstance(max_r, int) or max_r < 0:
        raise ValueError(f'l2_persist0_max_r must be an int >= 0 (batch size R), got {max_r!r}')
    if max_r > 0 and megabytes <= 0:
        raise ValueError('l2_persist0_max_r needs l2_persist0 > 0')


def check_batch_size(batch_size):
    """The batch size R of a request: an int >= 1."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f'the batch size R must be an int >= 1, got {batch_size!r}')


def budget_applies(max_r, batch_size):
    """True if a budget with l2_persist0_max_r = max_r applies at batch_size (max_r 0 = always)."""
    if max_r == 0:
        return True
    return batch_size <= max_r


def budget_at(megabytes, max_r, batch_size):
    """The budget in MiB at batch_size: `megabytes` when it applies, else 0."""
    if budget_applies(max_r, batch_size):
        return megabytes
    return 0


def config_uses_l2(name, runner_options):
    options = runner_options.get(name, {})
    return bool(options.get('l2_persist', False))


def config_budget(name, runner_options):
    """The config's l2_persist0 budget in MiB (0 = none), ignoring batch size."""
    options = runner_options.get(name, {})
    return int(options.get('l2_persist0', 0))


def config_window(name, runner_options):
    """The config's l2_persist0_window in MiB (0 = same as the budget)."""
    options = runner_options.get(name, {})
    return int(options.get('l2_persist0_window', 0))


def config_max_r(name, runner_options):
    """The config's l2_persist0_max_r (0 = budget at every batch size R)."""
    options = runner_options.get(name, {})
    return int(options.get('l2_persist0_max_r', 0))


def config_budget_at(name, runner_options, batch_size):
    """The config's budget in MiB for a request of batch size R.

    Returns l2_persist0 when l2_persist0_max_r is 0 or R <= l2_persist0_max_r, else 0.
    batch_size None is allowed only for configs without l2_persist0_max_r; otherwise it raises so
    a missing R never silently gets the budget.
    """
    budget = config_budget(name, runner_options)
    max_r = config_max_r(name, runner_options)
    if max_r == 0:
        return budget
    if batch_size is None:
        raise ValueError(f'{name} has l2_persist0_max_r={max_r}: the L2 switch needs the batch size R of the request')
    check_batch_size(batch_size)
    return budget_at(budget, max_r, batch_size)


def config_order(name, runner_options):
    """The config's l2_persist0_order ('program' by default)."""
    options = runner_options.get(name, {})
    return options.get('l2_persist0_order', L2R.DEFAULT_DEPTH0_ORDER)


def apply_for_config(name, runner_options, device, batch_size=None):
    """Set the L2 mode for the next request of config `name` (called by benchmark.run).

    runner_options is benchmark.RUNNER_OPTIONS and batch_size is the request's R. A config whose
    budget does not apply at that R is treated like a config without a budget.
    """
    persist = config_uses_l2(name, runner_options)
    budget_mb = config_budget_at(name, runner_options, batch_size)
    window_mb = 0
    order = L2R.DEFAULT_DEPTH0_ORDER
    if budget_mb > 0:
        window_mb = config_window(name, runner_options)
        order = config_order(name, runner_options)
    return apply_mode(persist, device, budget_mb, window_mb, order)
