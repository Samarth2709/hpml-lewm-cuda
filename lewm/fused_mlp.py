"""Split-hidden strict-FP32 predictor MLP (I03).

FeedForward = LayerNorm -> Linear(192, 2048) -> GELU (exact erf) -> Dropout -> Linear(2048, 192) -> Dropout.
The hidden layer is split into S chunks of BH units. For chunk s:

    P[s] = gelu(h @ W1[chunk_s].T + b1[chunk_s]) @ W2[:, chunk_s].T        (shape [M, 192])

and the MLP output is y = P.sum(0) + b2. The Triton kernel computes every P[s] in one launch and keeps
the [BM, BH] GELU tile in registers, so the [M, 2048] hidden activations never go to global memory.
The sum over chunks is done in PyTorch (fixed-order reduction that Inductor fuses with the residual).

Every tl.dot uses input_precision="ieee" (no TF32). The kernel is a torch.library custom op, so
torch.compile and CUDA graphs trace through it without graph breaks.

MLP implementations (`mlp_impl`):
  'native'         block.mlp(x) (the original module)
  'fused_triton'   LayerNorm + the Triton custom op + chunk sum + bias (CUDA only)
  'blocked_torch'  the same split-hidden algorithm in plain PyTorch (CPU/MPS test of the decomposition)
  'fused_narrow'   'fused_triton' for calls with <= NARROW_ROWS rows, 'native' otherwise (I05)
  'blocked_narrow' 'blocked_torch' for calls with <= NARROW_ROWS rows, 'native' otherwise (CPU test of I05)
"""
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

MLP_IMPLS = ('native', 'fused_triton', 'blocked_torch', 'fused_narrow', 'blocked_narrow')
DIM = 192            # model width (MLP input and output)
NARROW_ROWS = 128    # the *_narrow impls use the split-hidden path only for calls with at most this many rows
HIDDEN = 2048        # MLP hidden width
OUT_TILE = 64        # 192 output columns = 3 tiles of 64
BLOCK_H_CHOICES = (64, 128, 256)
SHARED_MEMORY_BUDGET = 96 * 1024  # bytes; the L4 (sm_89) allows about 99 KB per block


def hidden_chunk(rows):
    """Hidden chunk size BH for an MLP call on `rows` rows.

    BH sets the output shape [2048 // BH, M, 192], which register_fake must know at trace time,
    so it is chosen by this fixed rule instead of by the autotuner. Small M gets small chunks so
    the grid (cdiv(M, BM), 2048 // BH) still has enough programs for the L4's 58 SMs.
    """
    if rows <= 128:
        return 64
    if rows <= 1024:
        return 128
    return 256


def check_mlp_impl(mlp_impl):
    if mlp_impl not in MLP_IMPLS:
        raise ValueError(f'mlp_impl must be one of {MLP_IMPLS}, got {mlp_impl!r}')


def check_block_h(block_h):
    if block_h not in BLOCK_H_CHOICES:
        raise ValueError(f'block_h must be one of {BLOCK_H_CHOICES}, got {block_h!r}')


def check_eval_mode(ff_module):
    # The split paths skip the two Dropout layers, which is only exact in eval mode.
    if ff_module.training:
        raise ValueError('The split-hidden MLP paths need the FeedForward module in eval mode')


# --------------------------------------------------------------------------------------------------
# Triton kernel (CUDA)
# --------------------------------------------------------------------------------------------------

def autotune_configs():
    """Small explicit search space over BM, BK, warps and stages (BH is a launch argument)."""
    configs = []
    for block_m in (16, 32, 64):
        for block_k in (32, 64):
            for warps in (2, 4, 8):
                for stages in (2, 3):
                    if block_m == 64 and warps == 2:
                        continue  # too much work per thread
                    if block_m == 16 and warps == 8:
                        continue  # too little work per warp
                    if block_k == 64 and stages == 3:
                        continue  # K=192 is only 3 steps of 64; a third buffer only costs shared memory
                    configs.append(triton.Config({'BM': block_m, 'BK': block_k},
                                                 num_warps=warps, num_stages=stages))
    return configs


def shared_memory_estimate(block_m, block_k, block_h, stages):
    """Rough FP32 shared-memory bytes of one program.

    First GEMM: `stages` buffers of an h tile [BM, BK] and a W1 tile [BK, BH].
    Second GEMM: the GELU tile [BM, BH] as a dot operand plus one W2 tile [BH, 64].
    The two phases do not overlap in time, so the larger one counts.
    """
    first_gemm = stages * (block_m * block_k + block_k * block_h)
    second_gemm = block_m * block_h + block_h * OUT_TILE
    return 4 * max(first_gemm, second_gemm)


def prune_configs(configs, named_args, **kwargs):
    """Drop configs that obviously do not fit in shared memory for this launch's BH.

    Triton's autotuner also skips configs that fail with OutOfResources; this only avoids compiling
    most of them. Always keeps at least the smallest config.
    """
    block_h = kwargs.get('BH')
    if block_h is None:
        block_h = named_args.get('BH', max(BLOCK_H_CHOICES))
    kept = []
    for config in configs:
        size = shared_memory_estimate(config.kwargs['BM'], config.kwargs['BK'], block_h, config.num_stages)
        if size <= SHARED_MEMORY_BUDGET:
            kept.append(config)
    if not kept:
        smallest = min(configs, key=lambda c: shared_memory_estimate(
            c.kwargs['BM'], c.kwargs['BK'], block_h, c.num_stages))
        kept.append(smallest)
    return kept


if HAS_TRITON:
    @triton.autotune(configs=autotune_configs(), key=['M', 'BH'],
                     prune_configs_by={'early_config_prune': prune_configs})
    @triton.jit(do_not_specialize=['M'])
    def _fused_mlp_partials_kernel(
        h_ptr, w1_ptr, b1_ptr, w2_ptr, p_ptr,
        M,
        D: tl.constexpr,     # 192: input width = output width
        HID: tl.constexpr,   # 2048: hidden width
        BH: tl.constexpr,    # hidden units per program (one chunk s)
        BN: tl.constexpr,    # 64: output columns per tile
        BM: tl.constexpr,    # rows per program
        BK: tl.constexpr,    # K step of the first GEMM
    ):
        # Program (pid_m, pid_s): rows [pid_m*BM, +BM) and hidden chunk s = pid_s.
        pid_m = tl.program_id(0)
        pid_s = tl.program_id(1)
        rows = pid_m * BM + tl.arange(0, BM)        # [BM]
        row_mask = rows < M                          # only the M dimension needs a mask
        hcols = pid_s * BH + tl.arange(0, BH)        # [BH] hidden units of this chunk

        # First GEMM: acc[m, j] = sum_k h[m, k] * W1[hcols[j], k].
        # h is [M, 192] row-major; W1 is [2048, 192] row-major (nn.Linear weight).
        acc = tl.zeros((BM, BH), dtype=tl.float32)
        for k0 in range(0, D, BK):
            ks = k0 + tl.arange(0, BK)                                   # [BK]
            h_offsets = rows[:, None] * D + ks[None, :]                  # [BM, BK]
            h_tile = tl.load(h_ptr + h_offsets, mask=row_mask[:, None], other=0.0)
            w1_offsets = hcols[None, :] * D + ks[:, None]                # [BK, BH] = W1[hcols, ks].T
            w1_tile = tl.load(w1_ptr + w1_offsets)
            acc += tl.dot(h_tile, w1_tile, input_precision="ieee")

        # Bias and exact GELU (erf form, same as torch.nn.functional.gelu's default).
        b1 = tl.load(b1_ptr + hcols)                                     # [BH]
        a = acc + b1[None, :]
        g = 0.5 * a * (1.0 + tl.erf(a * 0.7071067811865476))            # [BM, BH], stays in registers

        # Second GEMM over this chunk's BH hidden units, 3 output tiles of 64 columns:
        # out[m, n] = sum_j g[m, j] * W2[ncols[n], hcols[j]], W2 is [192, 2048] row-major.
        # P is [S, M, 192] contiguous: P[s, m, n] is at s*M*192 + m*192 + n.
        p_base = p_ptr + pid_s * M * D
        for tile in tl.static_range(D // BN):
            ncols = tile * BN + tl.arange(0, BN)                         # [BN]
            w2_offsets = ncols[None, :] * HID + hcols[:, None]           # [BH, BN] = W2[ncols, hcols].T
            w2_tile = tl.load(w2_ptr + w2_offsets)
            out = tl.dot(g, w2_tile, input_precision="ieee")             # [BM, BN]
            p_offsets = rows[:, None] * D + ncols[None, :]               # [BM, BN]
            tl.store(p_base + p_offsets, out, mask=row_mask[:, None])


def check_partials_inputs(h, w1, b1, w2, block_h):
    check_block_h(block_h)
    tensors = {'h': h, 'w1': w1, 'b1': b1, 'w2': w2}
    for name, tensor in tensors.items():
        if tensor.dtype != torch.float32:
            raise ValueError(f'fused_mlp_partials: {name} must be float32, got {tensor.dtype}')
        if not tensor.is_contiguous():
            raise ValueError(f'fused_mlp_partials: {name} must be contiguous')
        if tensor.device != h.device:
            raise ValueError(f'fused_mlp_partials: {name} is on {tensor.device}, h is on {h.device}')
    if h.ndim != 2 or h.shape[1] != DIM or h.shape[0] < 1:
        raise ValueError(f'fused_mlp_partials: h must be [M >= 1, {DIM}], got {tuple(h.shape)}')
    if tuple(w1.shape) != (HIDDEN, DIM):
        raise ValueError(f'fused_mlp_partials: w1 must be [{HIDDEN}, {DIM}], got {tuple(w1.shape)}')
    if tuple(b1.shape) != (HIDDEN,):
        raise ValueError(f'fused_mlp_partials: b1 must be [{HIDDEN}], got {tuple(b1.shape)}')
    if tuple(w2.shape) != (DIM, HIDDEN):
        raise ValueError(f'fused_mlp_partials: w2 must be [{DIM}, {HIDDEN}], got {tuple(w2.shape)}')


@torch.library.custom_op('lewm::fused_mlp_partials', mutates_args=())
def fused_mlp_partials(h: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor,
                       block_h: int) -> torch.Tensor:
    """P[s] = gelu(h @ w1[chunk_s].T + b1[chunk_s]) @ w2[:, chunk_s].T, returned as [2048 // block_h, M, 192]."""
    if not HAS_TRITON:
        raise RuntimeError('Triton is required for lewm::fused_mlp_partials (use mlp_impl="blocked_torch" here)')
    if h.device.type != 'cuda':
        raise RuntimeError(f'lewm::fused_mlp_partials runs on CUDA only, got {h.device}')
    check_partials_inputs(h, w1, b1, w2, block_h)
    rows = h.shape[0]
    chunks = HIDDEN // block_h
    partials = torch.empty((chunks, rows, DIM), device=h.device, dtype=torch.float32)

    def grid(meta):
        return (triton.cdiv(rows, meta['BM']), chunks)

    _fused_mlp_partials_kernel[grid](
        h, w1, b1, w2, partials,
        rows,
        D=DIM,
        HID=HIDDEN,
        BH=block_h,
        BN=OUT_TILE,
    )
    return partials


@fused_mlp_partials.register_fake
def _fused_mlp_partials_fake(h: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor,
                             block_h: int) -> torch.Tensor:
    check_block_h(block_h)
    chunks = HIDDEN // block_h
    return h.new_empty((chunks, h.shape[0], DIM))


# --------------------------------------------------------------------------------------------------
# FeedForward replacements
# --------------------------------------------------------------------------------------------------

def mlp_parts(ff_module):
    """(LayerNorm, first Linear, second Linear) of a vendor FeedForward module."""
    norm = ff_module.net[0]
    first = ff_module.net[1]
    second = ff_module.net[4]
    return norm, first, second


def fused_feedforward(ff_module, x_mod):
    """ff_module(x_mod) with LayerNorm in PyTorch and both Linear layers + GELU in the Triton op."""
    check_eval_mode(ff_module)
    norm, first, second = mlp_parts(ff_module)
    h = norm(x_mod)
    h = h.reshape(-1, DIM).contiguous()
    block_h = hidden_chunk(h.shape[0])
    partials = fused_mlp_partials(h, first.weight, first.bias, second.weight, block_h)
    y = partials.sum(0) + second.bias
    return y.reshape(x_mod.shape)


def blocked_feedforward(ff_module, x_mod, block_h=None):
    """The same split-hidden algorithm in plain PyTorch (any device): loop over hidden chunks."""
    check_eval_mode(ff_module)
    norm, first, second = mlp_parts(ff_module)
    h = norm(x_mod)
    h = h.reshape(-1, DIM)
    if block_h is None:
        block_h = hidden_chunk(h.shape[0])
    check_block_h(block_h)
    partials = []
    for start in range(0, HIDDEN, block_h):
        end = start + block_h
        hidden = F.linear(h, first.weight[start:end], first.bias[start:end])
        hidden = F.gelu(hidden)
        partials.append(F.linear(hidden, second.weight[:, start:end]))
    y = torch.stack(partials).sum(0) + second.bias
    return y.reshape(x_mod.shape)


def mlp_rows(x_mod):
    """Number of MLP rows of x_mod after flattening it to [rows, 192]."""
    return x_mod.numel() // DIM


def feedforward(ff_module, x_mod, mlp_impl):
    """Dispatch one predictor-block MLP call to the selected implementation."""
    if mlp_impl == 'native':
        return ff_module(x_mod)
    if mlp_impl == 'fused_triton':
        return fused_feedforward(ff_module, x_mod)
    if mlp_impl == 'blocked_torch':
        return blocked_feedforward(ff_module, x_mod)
    # The *_narrow impls choose by row count. Under torch.compile(dynamic=False) the row count is a
    # static Python int, so this if is resolved once at trace time (no branch in the graph).
    if mlp_impl == 'fused_narrow':
        rows = mlp_rows(x_mod)
        if rows <= NARROW_ROWS:
            return fused_feedforward(ff_module, x_mod)
        return ff_module(x_mod)
    if mlp_impl == 'blocked_narrow':
        rows = mlp_rows(x_mod)
        if rows <= NARROW_ROWS:
            return blocked_feedforward(ff_module, x_mod)
        return ff_module(x_mod)
    raise ValueError(f'mlp_impl must be one of {MLP_IMPLS}, got {mlp_impl!r}')
