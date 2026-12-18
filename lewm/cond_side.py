"""Compute part of the adaLN conditioning table on a side CUDA stream inside one compiled CEM round (I53).

The hoisted conditioning builds one adaLN table [480, 6912] before depth 0. Depth 0 reads only the 30
timestep-0 rows, and the other 450 rows are first read by depth 1. Depth 0 leaves most SMs idle, so those
450 rows are computed on a low-priority side stream while depth 0 runs. Two custom ops do this:

  side_fork_linear  allocates the table, computes the timestep-0 rows on the main stream, then forks the
                    remaining rows to the side stream (as one GEMM, or one GEMM per layer).
  side_join         makes the main stream wait for the side GEMMs.

The fork returns the whole table so that depth 0 uses it, which stops Inductor from moving the fork next to
the join. The join takes depth 0's output and the fork's input as extra arguments, and declares the table
mutated, so Inductor orders all later reads after it and keeps the input buffer alive. On CPU, while
recording shapes for lt_gemm, or for an untuned shape, the fork computes everything directly and the join
does nothing. CUTLASS GEMMs are not used on the side stream because their split-K workspace is shared.
"""
import torch
import torch.nn.functional as F

import lt_gemm as LT

MODES = ('off', 'one', 'layers')
DEFAULT_SLOT = 0

_STATES = {}  # CUDA device index -> SideState


def check_mode(mode):
    if mode not in MODES:
        raise ValueError(f'cond_side must be one of {MODES}, got {mode!r}')


def chunk_count(mode, num_layers):
    """The side GEMM's column blocks: 'one' -> 1 (one GEMM), 'layers' -> one per layer."""
    check_mode(mode)
    if mode == 'off':
        raise ValueError("cond_side='off' has no side GEMM")
    if mode == 'one':
        return 1
    return int(num_layers)


def priority_range():
    """(lowest, highest) stream priority torch supports here (a lower number is a higher priority)."""
    try:
        least, greatest = torch.cuda.Stream.priority_range()
    except (AttributeError, RuntimeError):
        least, greatest = 0, -1
    return int(least), int(greatest)


class SideState:
    """The side stream (lowest priority), the event pairs per slot and the side cuBLASLt workspace of one device."""

    def __init__(self, index):
        self.index = index
        lowest, _ = priority_range()
        self.stream = torch.cuda.Stream(device=index, priority=lowest)
        self.events = {}
        self.pending = {}
        self.workspace = None
        self.add_slot(DEFAULT_SLOT)

    def add_slot(self, slot):
        fork_event = torch.cuda.Event()
        done_event = torch.cuda.Event()
        self.events[slot] = (fork_event, done_event)
        self.pending[slot] = False

    def side_workspace(self):
        """The side GEMMs' own cuBLASLt workspace (allocated at the first need, outside capture)."""
        if self.workspace is None:
            self.workspace = LT.new_workspace(self.index)
        return self.workspace


def ensure_state(device, use_lt=True):
    """The SideState of `device`, created once outside graph capture. If use_lt, also allocate the side
    cuBLASLt workspace now."""
    index = LT.device_index(device)
    state = _STATES.get(index)
    if state is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('cond_side: the side stream must be created before CUDA graph capture')
        state = SideState(index)
        _STATES[index] = state
    if use_lt and state.workspace is None:
        state.side_workspace()
    return state


def state_for(device):
    """The existing SideState of a device, else a new one (outside capture only)."""
    index = LT.device_index(device)
    state = _STATES.get(index)
    if state is not None:
        return state
    return ensure_state(index, use_lt=False)


# --------------------------------------------------------------------------------------------------
# One part of the table
# --------------------------------------------------------------------------------------------------

def column_block(tensor, chunk, chunks):
    """Columns (or rows of a 1-D bias) of block `chunk` out of `chunks` equal blocks of the last dimension."""
    width = tensor.shape[-1] // chunks
    start = chunk * width
    return tensor[..., start:start + width]


def weight_block(weight, chunk, chunks):
    """Output rows of block `chunk` of weight [N, K] (a contiguous row block)."""
    width = weight.shape[0] // chunks
    start = chunk * width
    return weight[start:start + width]


def part_choice(x, weight):
    """The tuned lt_gemm choice of the GEMM x [M, K] @ weight [N, K]^T + bias, or None (not tuned)."""
    shape = LT.GemmShape(x.shape[0], weight.shape[0], x.shape[1], True)
    return LT.choice_for(x.device, shape)


def run_part(x, weight, bias, out):
    """out = x @ weight^T + bias on the current CUDA stream, in place: the tuned cuBLASLt algorithm of the shape, or
    torch.addmm (F.linear's own call) for TORCH_DEFAULT / an untuned shape."""
    index = part_choice(x, weight)
    if index is None or index == LT.TORCH_DEFAULT:
        torch.addmm(bias, x, weight.t(), out=out)
        return
    if LT.is_cutlass_index(index):
        raise RuntimeError(f'cond_side: a CUTLASS choice ({index}) cannot run on the side stream (its split-K '
                           f'workspace is shared); shape {tuple(x.shape)} x {tuple(weight.shape)}')
    LT.lt_linear_out(x, weight, bias, out, index)


def fill_direct(table, x, weight, bias, main_rows, chunks):
    """CPU / recording / no-fork path: every part with lt_gemm.linear (F.linear on CPU and while recording, so the
    tuner records each part's shape), copied into the table."""
    main_part = LT.linear(x[:main_rows], weight, bias)
    table[:main_rows].copy_(main_part)
    side_x = x[main_rows:]
    for chunk in range(chunks):
        w = weight_block(weight, chunk, chunks)
        b = column_block(bias, chunk, chunks)
        part = LT.linear(side_x, w, b)
        column_block(table[main_rows:], chunk, chunks).copy_(part)


def uses_lt(index):
    """True when a choice index runs through the cuBLASLt extension."""
    if index is None or index == LT.TORCH_DEFAULT:
        return False
    return not LT.is_cutlass_index(index)


def launch_side_parts(x, weight, bias, table, main_rows, chunks):
    """The side GEMMs (rows main_rows.. of the table), one per column block, on the current stream."""
    side_x = x[main_rows:]
    side_table = table[main_rows:]
    for chunk in range(chunks):
        w = weight_block(weight, chunk, chunks)
        b = column_block(bias, chunk, chunks)
        out = column_block(side_table, chunk, chunks)
        run_part(side_x, w, b, out)


def run_side_parts(state, x, weight, bias, table, main_rows, chunks):
    """launch_side_parts with the side cuBLASLt workspace swapped in, so the side GEMMs never share scratch
    memory with the main stream. Nothing is swapped when no part uses cuBLASLt."""
    side_x = x[main_rows:]
    first_weight = weight_block(weight, 0, chunks)
    if not uses_lt(part_choice(side_x, first_weight)):
        launch_side_parts(x, weight, bias, table, main_rows, chunks)
        return
    extension = LT.load_extension()
    default = LT.ensure_workspace(state.index)
    extension.set_workspace(state.index, state.side_workspace())
    try:
        launch_side_parts(x, weight, bias, table, main_rows, chunks)
    finally:
        extension.set_workspace(state.index, default)


def check_fork_arguments(x, weight, bias, main_rows, chunks):
    if x.dim() != 2 or weight.dim() != 2 or bias.dim() != 1:
        raise ValueError(f'side_fork_linear: expected x [M, K], weight [N, K], bias [N], got {tuple(x.shape)}, '
                         f'{tuple(weight.shape)}, {tuple(bias.shape)}')
    if main_rows <= 0 or main_rows >= x.shape[0]:
        raise ValueError(f'side_fork_linear: main_rows must be in (0, {x.shape[0]}), got {main_rows}')
    if chunks <= 0 or weight.shape[0] % chunks != 0:
        raise ValueError(f'side_fork_linear: {chunks} chunks do not divide N = {weight.shape[0]}')


# --------------------------------------------------------------------------------------------------
# Custom ops
# --------------------------------------------------------------------------------------------------

@torch.library.custom_op('lewm::side_fork_linear', mutates_args=())
def side_fork_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, main_rows: int, chunks: int,
                     slot: int) -> torch.Tensor:
    """table [M, N] = x [M, K] @ weight [N, K]^T + bias: rows [0, main_rows) on the current stream, the rest forked
    to the side stream in `chunks` column blocks (see the module docstring). Read the rows >= main_rows only after
    side_join(table, ...)."""
    check_fork_arguments(x, weight, bias, main_rows, chunks)
    x = x.contiguous()
    table = x.new_empty((x.shape[0], weight.shape[0]))
    recording = LT._RECORDING is not None
    if x.device.type != 'cuda' or recording:
        fill_direct(table, x, weight, bias, main_rows, chunks)
        return table
    state = state_for(x.device)
    if slot not in state.events:
        state.add_slot(slot)
    fork_event, done_event = state.events[slot]
    # Part A on the current stream first: the side GEMM must not delay depth 0's rows.
    run_part(x[:main_rows], weight, bias, table[:main_rows])
    current = torch.cuda.current_stream(x.device)
    fork_event.record(current)
    with torch.cuda.stream(state.stream):
        state.stream.wait_event(fork_event)
        run_side_parts(state, x, weight, bias, table, main_rows, chunks)
        done_event.record(state.stream)
    state.pending[slot] = True
    return table


@side_fork_linear.register_fake
def _side_fork_linear_fake(x, weight, bias, main_rows, chunks, slot):
    return x.new_empty((x.shape[0], weight.shape[0]))


@torch.library.custom_op('lewm::side_join', mutates_args=('table',))
def side_join(table: torch.Tensor, after: torch.Tensor, keep: torch.Tensor, slot: int) -> None:
    """Make the current stream wait for the side GEMMs of `slot`.

    `after` and `keep` are passed only to fix the op order and buffer lifetime under Inductor. The table is
    declared mutated so later reads come after the join. Does nothing on CPU or when nothing was forked."""
    if table.device.type != 'cuda':
        return
    index = LT.device_index(table.device)
    state = _STATES.get(index)
    if state is None:
        return
    if not state.pending.get(slot, False):
        return
    _, done_event = state.events[slot]
    torch.cuda.current_stream(table.device).wait_event(done_event)
    state.pending[slot] = False


@side_join.register_fake
def _side_join_fake(table, after, keep, slot):
    return None


def fork_table(x, weight, bias, main_rows, chunks, slot=DEFAULT_SLOT):
    """side_fork_linear with Python defaults (the call fast_rollout makes)."""
    return side_fork_linear(x, weight, bias, int(main_rows), int(chunks), int(slot))


def join_table(table, after, keep, slot=DEFAULT_SLOT):
    """side_join with Python defaults (the call fast_rollout makes)."""
    side_join(table, after, keep, int(slot))
