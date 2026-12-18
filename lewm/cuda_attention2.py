"""Strict-FP32 Triton attention that reads keys/values from two or three separate tensors (CUDA).

The kernel in cuda_attention.py needs one contiguous K/V tensor, so callers had to torch.cat the cached
and new keys first, which costs an extra copy kernel. These kernels read each part in place (I16):

  attend_split(q [B,H,Q,64], ka [Ba,H,Pa,64] or None, va, a_rows [B] int64 or None, kb [B,H,Pb,64], vb, causal)

Row b attends to ka[a_rows[b]] (or ka[b]) followed by kb[b], at most 3 keys in total. This is the same key
order as torch.cat((ka.index_select(0, a_rows), kb), dim=2). The math matches optimized.py in FP32: scores
scaled by 0.125, max-subtracted softmax with IEEE exp and IEEE division, then the weighted V sum in key order.
The output is written as contiguous [B, Q, H, 64] and returned as a [B, H, Q, 64] view, so the reshape
before to_out is free.

attend_split3 (I25) reads three parts: ka[a_rows], kb[a_rows], kc. attend_merged (I17) runs the parents'
causal attention and the children's attention in one launch and writes both into one [P*2 + N, H*64] matrix
in fast_rollout.merge_rows order. attend_groups (I38) does single-query attention for two row groups.

Each program handles HEADS heads of one query row. All ops are torch.library custom ops with fake impls, so
torch.compile and CUDA graph capture can trace them. On CPU or without Triton they run a PyTorch reference.
"""
from typing import Optional

import torch

import optimized as O

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

if HAS_TRITON:
    try:
        from triton.language.extra import libdevice
    except ImportError:  # older Triton layout
        from triton.language.extra.cuda import libdevice

HEAD_DIM = 64
MAX_KEYS = 3
DEFAULT_HEADS = 16          # heads per program (static default)
HEADS_CHOICES = (1, 2, 4, 8, 16)


def warps_for(heads):
    """num_warps for a [heads, 64] tile: 1 warp up to 2 heads, 2 warps for 4 heads, 4 warps above."""
    if heads <= 2:
        return 1
    if heads <= 4:
        return 2
    return 4


if HAS_TRITON:
    @triton.jit
    def _attend_tile(out_ptr, out_row, b, a_row, qi, h, d,
                     q_ptr, sq_b, sq_h, sq_t,
                     ka_ptr, ska_b, ska_h, ska_t,
                     va_ptr, sva_b, sva_h, sva_t,
                     kb_ptr, skb_b, skb_h, skb_t,
                     vb_ptr, svb_b, svb_h, svb_t,
                     H,
                     PA: tl.constexpr, PB: tl.constexpr, CAUSAL: tl.constexpr,
                     HEADS: tl.constexpr, BLOCK_D: tl.constexpr):
        """Query qi of row b for the heads h: keys ka[a_row] (PA of them) then kb[b] (PB). Writes out[out_row, h]."""
        q = tl.load(q_ptr + b * sq_b + qi * sq_t + h[:, None] * sq_h + d[None, :])
        cols = tl.arange(0, 4)

        # Scores of the (up to 3) keys, kept in columns 0..2 of a [HEADS, 4] tile; unused columns stay -inf.
        scores = tl.full([HEADS, 4], float('-inf'), tl.float32)
        for j in tl.static_range(PA + PB):
            if j < PA:
                key = tl.load(ka_ptr + a_row * ska_b + j * ska_t + h[:, None] * ska_h + d[None, :])
            else:
                key = tl.load(kb_ptr + b * skb_b + (j - PA) * skb_t + h[:, None] * skb_h + d[None, :])
            s = tl.sum(q * key, axis=1) * 0.125  # 64 ** -0.5
            if CAUSAL:
                s = tl.where(qi >= j, s, float('-inf'))
            scores = tl.where(cols[None, :] == j, s[:, None], scores)

        # Max-subtracted softmax with IEEE exp; masked and unused columns give exp(-inf) = 0.
        m = tl.max(scores, axis=1)
        e = libdevice.exp(scores - m[:, None])
        total = tl.sum(e, axis=1)

        # Weighted V sum in key order.
        acc = tl.zeros([HEADS, BLOCK_D], dtype=tl.float32)
        for j in tl.static_range(PA + PB):
            e_j = tl.sum(tl.where(cols[None, :] == j, e, 0.0), axis=1)
            w = tl.math.div_rn(e_j, total)
            if j < PA:
                value = tl.load(va_ptr + a_row * sva_b + j * sva_t + h[:, None] * sva_h + d[None, :])
            else:
                value = tl.load(vb_ptr + b * svb_b + (j - PA) * svb_t + h[:, None] * svb_h + d[None, :])
            acc += w[:, None] * value

        out_off = out_row * (H * BLOCK_D) + h[:, None] * BLOCK_D + d[None, :]
        tl.store(out_ptr + out_off, acc)

    @triton.jit
    def _split_attention_kernel(
            out_ptr, q_ptr, ka_ptr, va_ptr, rows_ptr, kb_ptr, vb_ptr,
            sq_b, sq_h, sq_t,
            ska_b, ska_h, ska_t,
            sva_b, sva_h, sva_t,
            skb_b, skb_h, skb_t,
            svb_b, svb_h, svb_t,
            H,
            Q: tl.constexpr, PA: tl.constexpr, PB: tl.constexpr,
            HAS_ROWS: tl.constexpr, CAUSAL: tl.constexpr,
            HEADS: tl.constexpr, BLOCK_D: tl.constexpr):
        pid = tl.program_id(0)
        groups = H // HEADS
        group = pid % groups
        row = pid // groups  # output row of [B * Q, H, 64] = b * Q + qi
        qi = row % Q
        b = row // Q
        h = group * HEADS + tl.arange(0, HEADS)
        d = tl.arange(0, BLOCK_D)
        if HAS_ROWS:
            a_row = tl.load(rows_ptr + b)
        else:
            a_row = b
        _attend_tile(out_ptr, row, b, a_row, qi, h, d,
                     q_ptr, sq_b, sq_h, sq_t,
                     ka_ptr, ska_b, ska_h, ska_t,
                     va_ptr, sva_b, sva_h, sva_t,
                     kb_ptr, skb_b, skb_h, skb_t,
                     vb_ptr, svb_b, svb_h, svb_t,
                     H, PA, PB, CAUSAL, HEADS, BLOCK_D)

    @triton.jit
    def _merged_attention_kernel(
            out_ptr, qp_ptr, kp_ptr, vp_ptr, rows_ptr, qc_ptr, kc_ptr, vc_ptr,
            sqp_b, sqp_h, sqp_t,
            skp_b, skp_h, skp_t,
            svp_b, svp_h, svp_t,
            sqc_b, sqc_h, sqc_t,
            skc_b, skc_h, skc_t,
            svc_b, svc_h, svc_t,
            H, P,
            PS: tl.constexpr, PC: tl.constexpr,
            HEADS: tl.constexpr, BLOCK_D: tl.constexpr):
        pid = tl.program_id(0)
        groups = H // HEADS
        group = pid % groups
        row = pid // groups  # output row: parent p slot s -> p * PS + s, then child n -> P * PS + n
        h = group * HEADS + tl.arange(0, HEADS)
        d = tl.arange(0, BLOCK_D)
        parent_rows = P * PS
        if row < parent_rows:
            # Parent: causal attention over its own PS slots (kp passed as the only key part).
            p = row // PS
            qi = row % PS
            _attend_tile(out_ptr, row, p, p, qi, h, d,
                         qp_ptr, sqp_b, sqp_h, sqp_t,
                         kp_ptr, skp_b, skp_h, skp_t,
                         vp_ptr, svp_b, svp_h, svp_t,
                         kp_ptr, skp_b, skp_h, skp_t,
                         vp_ptr, svp_b, svp_h, svp_t,
                         H, 0, PS, True, HEADS, BLOCK_D)
        else:
            # Child: one query over its parent's PS slots followed by its own PC slots (no mask).
            n = row - parent_rows
            a_row = tl.load(rows_ptr + n)
            _attend_tile(out_ptr, row, n, a_row, 0, h, d,
                         qc_ptr, sqc_b, sqc_h, sqc_t,
                         kp_ptr, skp_b, skp_h, skp_t,
                         vp_ptr, svp_b, svp_h, svp_t,
                         kc_ptr, skc_b, skc_h, skc_t,
                         vc_ptr, svc_b, svc_h, svc_t,
                         H, PS, PC, False, HEADS, BLOCK_D)


if HAS_TRITON:
    @triton.jit
    def _split3_attention_kernel(
            out_ptr, q_ptr, ka_ptr, va_ptr, kb_ptr, vb_ptr, rows_ptr, kc_ptr, vc_ptr,
            sq_b, sq_h, sq_t,
            ska_b, ska_h, ska_t,
            sva_b, sva_h, sva_t,
            skb_b, skb_h, skb_t,
            svb_b, svb_h, svb_t,
            skc_b, skc_h, skc_t,
            svc_b, svc_h, svc_t,
            H,
            Q: tl.constexpr, PA: tl.constexpr, PB: tl.constexpr, PC: tl.constexpr,
            HAS_ROWS: tl.constexpr, CAUSAL: tl.constexpr,
            HEADS: tl.constexpr, BLOCK_D: tl.constexpr):
        """Query qi of row b over ka[a_row] (PA keys), kb[a_row] (PB keys), kc[b] (PC keys).

        The same steps as _attend_tile, with a third key part."""
        pid = tl.program_id(0)
        groups = H // HEADS
        group = pid % groups
        row = pid // groups  # output row of [B * Q, H, 64] = b * Q + qi
        qi = row % Q
        b = row // Q
        h = group * HEADS + tl.arange(0, HEADS)
        d = tl.arange(0, BLOCK_D)
        if HAS_ROWS:
            a_row = tl.load(rows_ptr + b)
        else:
            a_row = b
        q = tl.load(q_ptr + b * sq_b + qi * sq_t + h[:, None] * sq_h + d[None, :])
        cols = tl.arange(0, 4)

        # Scores of the (up to 3) keys in columns 0..2 of a [HEADS, 4] tile; unused columns stay -inf.
        scores = tl.full([HEADS, 4], float('-inf'), tl.float32)
        for j in tl.static_range(PA + PB + PC):
            if j < PA:
                key = tl.load(ka_ptr + a_row * ska_b + j * ska_t + h[:, None] * ska_h + d[None, :])
            elif j < PA + PB:
                key = tl.load(kb_ptr + a_row * skb_b + (j - PA) * skb_t + h[:, None] * skb_h + d[None, :])
            else:
                key = tl.load(kc_ptr + b * skc_b + (j - PA - PB) * skc_t + h[:, None] * skc_h + d[None, :])
            s = tl.sum(q * key, axis=1) * 0.125  # 64 ** -0.5
            if CAUSAL:
                s = tl.where(qi >= j, s, float('-inf'))
            scores = tl.where(cols[None, :] == j, s[:, None], scores)

        # Max-subtracted softmax with IEEE exp; masked and unused columns give exp(-inf) = 0.
        m = tl.max(scores, axis=1)
        e = libdevice.exp(scores - m[:, None])
        total = tl.sum(e, axis=1)

        # Weighted V sum in key order.
        acc = tl.zeros([HEADS, BLOCK_D], dtype=tl.float32)
        for j in tl.static_range(PA + PB + PC):
            e_j = tl.sum(tl.where(cols[None, :] == j, e, 0.0), axis=1)
            w = tl.math.div_rn(e_j, total)
            if j < PA:
                value = tl.load(va_ptr + a_row * sva_b + j * sva_t + h[:, None] * sva_h + d[None, :])
            elif j < PA + PB:
                value = tl.load(vb_ptr + a_row * svb_b + (j - PA) * svb_t + h[:, None] * svb_h + d[None, :])
            else:
                value = tl.load(vc_ptr + b * svc_b + (j - PA - PB) * svc_t + h[:, None] * svc_h + d[None, :])
            acc += w[:, None] * value

        out_off = row * (H * BLOCK_D) + h[:, None] * BLOCK_D + d[None, :]
        tl.store(out_ptr + out_off, acc)


# --------------------------------------------------------------------------------------------------
# Input checks (shared by the ops and the tests)
# --------------------------------------------------------------------------------------------------

def check_part(name, t):
    """An FP32 [rows, H, P, 64] tensor whose 64-wide head dimension is contiguous."""
    if t.dtype != torch.float32:
        raise ValueError(f'{name} must be float32, got {t.dtype}')
    if t.dim() != 4 or t.shape[-1] != HEAD_DIM:
        raise ValueError(f'{name} must be [rows, H, P, 64], got {tuple(t.shape)}')
    if t.stride(-1) != 1:
        raise ValueError(f'{name} must have a contiguous head dimension, got strides {t.stride()}')


def check_split_inputs(q, ka, va, a_rows, kb, vb, heads):
    check_part('q', q)
    check_part('kb', kb)
    check_part('vb', vb)
    batch, num_heads, q_len, _ = q.shape
    if kb.shape != vb.shape or kb.shape[0] != batch or kb.shape[1] != num_heads:
        raise ValueError(f'kb / vb must be [{batch}, {num_heads}, Pb, 64], got {tuple(kb.shape)} / {tuple(vb.shape)}')
    pa = 0
    if ka is None:
        if va is not None or a_rows is not None:
            raise ValueError('va and a_rows need ka')
    else:
        check_part('ka', ka)
        check_part('va', va)
        if ka.shape != va.shape or ka.shape[1] != num_heads:
            raise ValueError(f'ka / va must be [Ba, {num_heads}, Pa, 64], got {tuple(ka.shape)} / {tuple(va.shape)}')
        pa = ka.shape[2]
        if a_rows is None:
            if ka.shape[0] != batch:
                raise ValueError(f'without a_rows ka must have {batch} rows, got {ka.shape[0]}')
        else:
            if a_rows.dtype != torch.int64 or a_rows.dim() != 1 or a_rows.shape[0] != batch:
                raise ValueError(f'a_rows must be an int64 [{batch}] tensor, got {a_rows.dtype} {tuple(a_rows.shape)}')
    keys = pa + kb.shape[2]
    if kb.shape[2] < 1 or keys > MAX_KEYS:
        raise ValueError(f'needs 1 <= Pb and Pa + Pb <= {MAX_KEYS}, got Pa={pa}, Pb={kb.shape[2]}')
    if not 1 <= q_len <= MAX_KEYS:
        raise ValueError(f'needs 1 <= Q <= {MAX_KEYS}, got {q_len}')
    if heads not in HEADS_CHOICES or num_heads % heads != 0:
        raise ValueError(f'heads per program must be in {HEADS_CHOICES} and divide H={num_heads}, got {heads}')
    return pa


def check_merged_inputs(qp, kp, vp, q, k, v, parent, heads):
    check_part('qp', qp)
    check_part('kp', kp)
    check_part('vp', vp)
    if qp.shape != kp.shape or kp.shape != vp.shape:
        raise ValueError(f'qp / kp / vp must have one shape, got {tuple(qp.shape)} {tuple(kp.shape)} {tuple(vp.shape)}')
    if q.shape[2] != 1:
        raise ValueError(f'children have one query, got q {tuple(q.shape)}')
    check_split_inputs(q, kp, vp, parent, k, v, heads)
    if parent is None:
        raise ValueError('attend_merged needs the parent map')


def check_split3_inputs(q, ka, va, kb, vb, a_rows, kc, vc, heads):
    """Checks of attend_split3. Returns (Pa, Pb, Pc)."""
    check_part('q', q)
    check_part('ka', ka)
    check_part('va', va)
    check_part('kb', kb)
    check_part('vb', vb)
    check_part('kc', kc)
    check_part('vc', vc)
    batch, num_heads, q_len, _ = q.shape
    if kc.shape != vc.shape or kc.shape[0] != batch or kc.shape[1] != num_heads:
        raise ValueError(f'kc / vc must be [{batch}, {num_heads}, Pc, 64], got {tuple(kc.shape)} / {tuple(vc.shape)}')
    if ka.shape != va.shape or ka.shape[1] != num_heads:
        raise ValueError(f'ka / va must be [Ba, {num_heads}, Pa, 64], got {tuple(ka.shape)} / {tuple(va.shape)}')
    if kb.shape != vb.shape or kb.shape[1] != num_heads:
        raise ValueError(f'kb / vb must be [Ba, {num_heads}, Pb, 64], got {tuple(kb.shape)} / {tuple(vb.shape)}')
    if ka.shape[0] != kb.shape[0]:
        raise ValueError(f'ka and kb share one row map, so they need the same rows, got {ka.shape[0]} / {kb.shape[0]}')
    if a_rows is None:
        if ka.shape[0] != batch:
            raise ValueError(f'without a_rows ka / kb must have {batch} rows, got {ka.shape[0]}')
    else:
        if a_rows.dtype != torch.int64 or a_rows.dim() != 1 or a_rows.shape[0] != batch:
            raise ValueError(f'a_rows must be an int64 [{batch}] tensor, got {a_rows.dtype} {tuple(a_rows.shape)}')
    pa = ka.shape[2]
    pb = kb.shape[2]
    pc = kc.shape[2]
    if pa < 1 or pb < 1 or pc < 1:
        raise ValueError(f'every part needs at least one key, got Pa={pa}, Pb={pb}, Pc={pc}')
    if pa + pb + pc > MAX_KEYS:
        raise ValueError(f'needs Pa + Pb + Pc <= {MAX_KEYS}, got Pa={pa}, Pb={pb}, Pc={pc}')
    if not 1 <= q_len <= MAX_KEYS:
        raise ValueError(f'needs 1 <= Q <= {MAX_KEYS}, got {q_len}')
    if heads not in HEADS_CHOICES or num_heads % heads != 0:
        raise ValueError(f'heads per program must be in {HEADS_CHOICES} and divide H={num_heads}, got {heads}')
    return pa, pb, pc


# --------------------------------------------------------------------------------------------------
# Custom ops (CUDA)
# --------------------------------------------------------------------------------------------------

@torch.library.custom_op('lewm::short_attention_split', mutates_args=())
def _split_op(q: torch.Tensor, ka: Optional[torch.Tensor], va: Optional[torch.Tensor],
              a_rows: Optional[torch.Tensor], kb: torch.Tensor, vb: torch.Tensor, causal: bool,
              heads: int) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError('Triton is required for lewm::short_attention_split on CUDA')
    pa = check_split_inputs(q, ka, va, a_rows, kb, vb, heads)
    batch, num_heads, q_len, _ = q.shape
    output = torch.empty((batch, q_len, num_heads, HEAD_DIM), device=q.device, dtype=torch.float32)
    # Unused pointer arguments get kb (never read: PA == 0 / HAS_ROWS is False removes those loads).
    ka_arg = kb if ka is None else ka
    va_arg = vb if va is None else va
    rows_arg = kb if a_rows is None else a_rows
    grid = (batch * q_len * (num_heads // heads),)
    _split_attention_kernel[grid](
        output, q, ka_arg, va_arg, rows_arg, kb, vb,
        q.stride(0), q.stride(1), q.stride(2),
        ka_arg.stride(0), ka_arg.stride(1), ka_arg.stride(2),
        va_arg.stride(0), va_arg.stride(1), va_arg.stride(2),
        kb.stride(0), kb.stride(1), kb.stride(2),
        vb.stride(0), vb.stride(1), vb.stride(2),
        num_heads,
        Q=q_len, PA=pa, PB=kb.shape[2], HAS_ROWS=a_rows is not None, CAUSAL=causal,
        HEADS=heads, BLOCK_D=HEAD_DIM,
        num_warps=warps_for(heads),
    )
    return output


@_split_op.register_fake
def _split_fake(q, ka, va, a_rows, kb, vb, causal, heads):
    batch, num_heads, q_len, _ = q.shape
    return torch.empty((batch, q_len, num_heads, HEAD_DIM), device=q.device, dtype=torch.float32)


@torch.library.custom_op('lewm::short_attention_merged', mutates_args=())
def _merged_op(qp: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
               v: torch.Tensor, parent: torch.Tensor, heads: int) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError('Triton is required for lewm::short_attention_merged on CUDA')
    check_merged_inputs(qp, kp, vp, q, k, v, parent, heads)
    parents, num_heads, slots, _ = kp.shape
    children = q.shape[0]
    rows = parents * slots + children
    output = torch.empty((rows, num_heads * HEAD_DIM), device=q.device, dtype=torch.float32)
    grid = (rows * (num_heads // heads),)
    _merged_attention_kernel[grid](
        output, qp, kp, vp, parent, q, k, v,
        qp.stride(0), qp.stride(1), qp.stride(2),
        kp.stride(0), kp.stride(1), kp.stride(2),
        vp.stride(0), vp.stride(1), vp.stride(2),
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        num_heads, parents,
        PS=slots, PC=k.shape[2], HEADS=heads, BLOCK_D=HEAD_DIM,
        num_warps=warps_for(heads),
    )
    return output


@_merged_op.register_fake
def _merged_fake(qp, kp, vp, q, k, v, parent, heads):
    parents, num_heads, slots, _ = kp.shape
    rows = parents * slots + q.shape[0]
    return torch.empty((rows, num_heads * HEAD_DIM), device=q.device, dtype=torch.float32)


@torch.library.custom_op('lewm::short_attention_split3', mutates_args=())
def _split3_op(q: torch.Tensor, ka: torch.Tensor, va: torch.Tensor, kb: torch.Tensor, vb: torch.Tensor,
               a_rows: Optional[torch.Tensor], kc: torch.Tensor, vc: torch.Tensor, causal: bool,
               heads: int) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError('Triton is required for lewm::short_attention_split3 on CUDA')
    pa, pb, pc = check_split3_inputs(q, ka, va, kb, vb, a_rows, kc, vc, heads)
    batch, num_heads, q_len, _ = q.shape
    output = torch.empty((batch, q_len, num_heads, HEAD_DIM), device=q.device, dtype=torch.float32)
    # Without a_rows the row pointer is never read (HAS_ROWS is False removes that load).
    rows_arg = kc
    if a_rows is not None:
        rows_arg = a_rows
    grid = (batch * q_len * (num_heads // heads),)
    _split3_attention_kernel[grid](
        output, q, ka, va, kb, vb, rows_arg, kc, vc,
        q.stride(0), q.stride(1), q.stride(2),
        ka.stride(0), ka.stride(1), ka.stride(2),
        va.stride(0), va.stride(1), va.stride(2),
        kb.stride(0), kb.stride(1), kb.stride(2),
        vb.stride(0), vb.stride(1), vb.stride(2),
        kc.stride(0), kc.stride(1), kc.stride(2),
        vc.stride(0), vc.stride(1), vc.stride(2),
        num_heads,
        Q=q_len, PA=pa, PB=pb, PC=pc, HAS_ROWS=a_rows is not None, CAUSAL=causal,
        HEADS=heads, BLOCK_D=HEAD_DIM,
        num_warps=warps_for(heads),
    )
    return output


@_split3_op.register_fake
def _split3_fake(q, ka, va, kb, vb, a_rows, kc, vc, causal, heads):
    batch, num_heads, q_len, _ = q.shape
    return torch.empty((batch, q_len, num_heads, HEAD_DIM), device=q.device, dtype=torch.float32)


# --------------------------------------------------------------------------------------------------
# Plain PyTorch reference (CPU fallback and tests)
# --------------------------------------------------------------------------------------------------

def reference_split(q, ka, va, a_rows, kb, vb, causal):
    """attend_split with an explicit gather + cat + optimized.explicit_attention. Returns [B, H, Q, 64]."""
    if ka is None:
        k = kb
        v = vb
    else:
        if a_rows is not None:
            ka = ka.index_select(0, a_rows)
            va = va.index_select(0, a_rows)
        k = torch.cat((ka, kb), dim=2)
        v = torch.cat((va, vb), dim=2)
    mask = O.attention_mask(q.shape[2], k.shape[2], q.device, causal)
    return O.explicit_attention(q, k, v, mask)


def reference_merged(qp, kp, vp, q, k, v, parent):
    """attend_merged as two reference attentions and a cat in merge_rows order. Returns [P*PS + N, H*64]."""
    parent_value = reference_split(qp, None, None, None, kp, vp, True)
    child_value = reference_split(q, kp, vp, parent, k, v, False)
    width = parent_value.shape[1] * parent_value.shape[3]
    parent_rows = parent_value.transpose(1, 2).reshape(-1, width)
    child_rows = child_value.transpose(1, 2).reshape(-1, width)
    return torch.cat((parent_rows, child_rows), dim=0)


def reference_split3(q, ka, va, kb, vb, a_rows, kc, vc, causal):
    """attend_split3 with an explicit gather + cat + optimized.explicit_attention. Returns [B, H, Q, 64]."""
    if a_rows is not None:
        ka = ka.index_select(0, a_rows)
        va = va.index_select(0, a_rows)
        kb = kb.index_select(0, a_rows)
        vb = vb.index_select(0, a_rows)
    k = torch.cat((ka, kb, kc), dim=2)
    v = torch.cat((va, vb, vc), dim=2)
    mask = O.attention_mask(q.shape[2], k.shape[2], q.device, causal)
    return O.explicit_attention(q, k, v, mask)


# --------------------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------------------

def uses_kernel(q):
    return q.device.type == 'cuda' and HAS_TRITON


def attend_split(q, ka, va, a_rows, kb, vb, causal, heads=DEFAULT_HEADS):
    """Attention of q over the keys [ka[a_rows] (or ka), kb]. Returns [B, H, Q, 64] (a view of [B, Q, H, 64] on CUDA)."""
    if not uses_kernel(q):
        return reference_split(q, ka, va, a_rows, kb, vb, causal)
    return _split_op(q, ka, va, a_rows, kb, vb, causal, heads).transpose(1, 2)


def attend_split3(q, ka, va, kb, vb, a_rows, kc, vc, causal, heads=DEFAULT_HEADS):
    """Attention of q over the keys [ka[a_rows], kb[a_rows], kc]. Returns [B, H, Q, 64] (a view of
    [B, Q, H, 64] on CUDA)."""
    if not uses_kernel(q):
        return reference_split3(q, ka, va, kb, vb, a_rows, kc, vc, causal)
    return _split3_op(q, ka, va, kb, vb, a_rows, kc, vc, causal, heads).transpose(1, 2)


def attend_merged(qp, kp, vp, q, k, v, parent, heads=DEFAULT_HEADS):
    """Parents' causal attention over kp + children's attention over [kp[parent], k], as one
    [P*PS + N, H*64] matrix in merge_rows order (parent rows first)."""
    if not uses_kernel(q):
        return reference_merged(qp, kp, vp, q, k, v, parent)
    return _merged_op(qp, kp, vp, q, k, v, parent, heads)


# --------------------------------------------------------------------------------------------------
# Single-query attention for two row groups, each with up to three key parts (I38)
# --------------------------------------------------------------------------------------------------
#
#   attend_groups(qa [NA,H,1,64], parts_a, qb [NB,H,1,64] or None, parts_b or None) -> [NA + NB, H*64]
#
# parts_x is a list of 1-3 (k, v, rows) tuples in key order. rows maps group row n to k[rows[n]]; None means k[n].
# Each group has at most 3 keys and no mask. Group A's outputs come first, then group B's, in one matrix that
# feeds to_out directly. Same FP32 math as _attend_tile.

MAX_PARTS = 3

if HAS_TRITON:
    @triton.jit
    def _part_row(rows_ptr, n, HAS_ROWS: tl.constexpr):
        """The row of a key part that query row n reads: rows[n], or n without a map (as _split_attention_kernel)."""
        if HAS_ROWS:
            row = tl.load(rows_ptr + n)
        else:
            row = n
        return row

    @triton.jit
    def _groups_tile(out_ptr, out_row, n, h, d,
                     q_ptr, sq_b, sq_h,
                     k0_ptr, sk0_b, sk0_h, sk0_t, v0_ptr, sv0_b, sv0_h, sv0_t, r0_ptr,
                     k1_ptr, sk1_b, sk1_h, sk1_t, v1_ptr, sv1_b, sv1_h, sv1_t, r1_ptr,
                     k2_ptr, sk2_b, sk2_h, sk2_t, v2_ptr, sv2_b, sv2_h, sv2_t, r2_ptr,
                     H,
                     P0: tl.constexpr, P1: tl.constexpr, P2: tl.constexpr,
                     R0: tl.constexpr, R1: tl.constexpr, R2: tl.constexpr,
                     HEADS: tl.constexpr, BLOCK_D: tl.constexpr):
        """The single query of group row n for the heads h over part 0 (P0 keys), part 1 (P1), part 2 (P2)."""
        row0 = _part_row(r0_ptr, n, R0)
        row1 = _part_row(r1_ptr, n, R1)
        row2 = _part_row(r2_ptr, n, R2)
        q = tl.load(q_ptr + n * sq_b + h[:, None] * sq_h + d[None, :])
        cols = tl.arange(0, 4)

        # Scores of the (up to 3) keys in columns 0..2 of a [HEADS, 4] tile; unused columns stay -inf.
        scores = tl.full([HEADS, 4], float('-inf'), tl.float32)
        for j in tl.static_range(P0 + P1 + P2):
            if j < P0:
                key = tl.load(k0_ptr + row0 * sk0_b + j * sk0_t + h[:, None] * sk0_h + d[None, :])
            elif j < P0 + P1:
                key = tl.load(k1_ptr + row1 * sk1_b + (j - P0) * sk1_t + h[:, None] * sk1_h + d[None, :])
            else:
                key = tl.load(k2_ptr + row2 * sk2_b + (j - P0 - P1) * sk2_t + h[:, None] * sk2_h + d[None, :])
            s = tl.sum(q * key, axis=1) * 0.125  # 64 ** -0.5
            scores = tl.where(cols[None, :] == j, s[:, None], scores)

        # Max-subtracted softmax with IEEE exp; unused columns give exp(-inf) = 0.
        m = tl.max(scores, axis=1)
        e = libdevice.exp(scores - m[:, None])
        total = tl.sum(e, axis=1)

        # Weighted V sum in key order.
        acc = tl.zeros([HEADS, BLOCK_D], dtype=tl.float32)
        for j in tl.static_range(P0 + P1 + P2):
            e_j = tl.sum(tl.where(cols[None, :] == j, e, 0.0), axis=1)
            w = tl.math.div_rn(e_j, total)
            if j < P0:
                value = tl.load(v0_ptr + row0 * sv0_b + j * sv0_t + h[:, None] * sv0_h + d[None, :])
            elif j < P0 + P1:
                value = tl.load(v1_ptr + row1 * sv1_b + (j - P0) * sv1_t + h[:, None] * sv1_h + d[None, :])
            else:
                value = tl.load(v2_ptr + row2 * sv2_b + (j - P0 - P1) * sv2_t + h[:, None] * sv2_h + d[None, :])
            acc += w[:, None] * value

        out_off = out_row * (H * BLOCK_D) + h[:, None] * BLOCK_D + d[None, :]
        tl.store(out_ptr + out_off, acc)

    @triton.jit
    def _groups_attention_kernel(
            out_ptr,
            qa_ptr, sqa_b, sqa_h,
            ka0_ptr, ska0_b, ska0_h, ska0_t, va0_ptr, sva0_b, sva0_h, sva0_t, ra0_ptr,
            ka1_ptr, ska1_b, ska1_h, ska1_t, va1_ptr, sva1_b, sva1_h, sva1_t, ra1_ptr,
            ka2_ptr, ska2_b, ska2_h, ska2_t, va2_ptr, sva2_b, sva2_h, sva2_t, ra2_ptr,
            qb_ptr, sqb_b, sqb_h,
            kb0_ptr, skb0_b, skb0_h, skb0_t, vb0_ptr, svb0_b, svb0_h, svb0_t, rb0_ptr,
            kb1_ptr, skb1_b, skb1_h, skb1_t, vb1_ptr, svb1_b, svb1_h, svb1_t, rb1_ptr,
            kb2_ptr, skb2_b, skb2_h, skb2_t, vb2_ptr, svb2_b, svb2_h, svb2_t, rb2_ptr,
            H, NA,
            PA0: tl.constexpr, PA1: tl.constexpr, PA2: tl.constexpr,
            RA0: tl.constexpr, RA1: tl.constexpr, RA2: tl.constexpr,
            PB0: tl.constexpr, PB1: tl.constexpr, PB2: tl.constexpr,
            RB0: tl.constexpr, RB1: tl.constexpr, RB2: tl.constexpr,
            HAS_B: tl.constexpr, HEADS: tl.constexpr, BLOCK_D: tl.constexpr):
        pid = tl.program_id(0)
        groups = H // HEADS
        group = pid % groups
        row = pid // groups  # output row: group A row n -> n, group B row n -> NA + n
        h = group * HEADS + tl.arange(0, HEADS)
        d = tl.arange(0, BLOCK_D)
        if row < NA:
            _groups_tile(out_ptr, row, row, h, d,
                         qa_ptr, sqa_b, sqa_h,
                         ka0_ptr, ska0_b, ska0_h, ska0_t, va0_ptr, sva0_b, sva0_h, sva0_t, ra0_ptr,
                         ka1_ptr, ska1_b, ska1_h, ska1_t, va1_ptr, sva1_b, sva1_h, sva1_t, ra1_ptr,
                         ka2_ptr, ska2_b, ska2_h, ska2_t, va2_ptr, sva2_b, sva2_h, sva2_t, ra2_ptr,
                         H, PA0, PA1, PA2, RA0, RA1, RA2, HEADS, BLOCK_D)
        else:
            if HAS_B:
                _groups_tile(out_ptr, row, row - NA, h, d,
                             qb_ptr, sqb_b, sqb_h,
                             kb0_ptr, skb0_b, skb0_h, skb0_t, vb0_ptr, svb0_b, svb0_h, svb0_t, rb0_ptr,
                             kb1_ptr, skb1_b, skb1_h, skb1_t, vb1_ptr, svb1_b, svb1_h, svb1_t, rb1_ptr,
                             kb2_ptr, skb2_b, skb2_h, skb2_t, vb2_ptr, svb2_b, svb2_h, svb2_t, rb2_ptr,
                             H, PB0, PB1, PB2, RB0, RB1, RB2, HEADS, BLOCK_D)


def check_group(name, q, parts, heads):
    """Checks one group of attend_groups: q [N, H, 1, 64] and 1-3 (k, v, rows) parts. Returns the key counts."""
    check_part(name + ' q', q)
    rows, num_heads, q_len, _ = q.shape
    if q_len != 1:
        raise ValueError(f'{name}: attend_groups takes one query per row, got q {tuple(q.shape)}')
    if not 1 <= len(parts) <= MAX_PARTS:
        raise ValueError(f'{name}: needs 1 to {MAX_PARTS} key parts, got {len(parts)}')
    counts = []
    for index, (k, v, part_rows) in enumerate(parts):
        check_part(f'{name} k{index}', k)
        check_part(f'{name} v{index}', v)
        if k.shape != v.shape or k.shape[1] != num_heads:
            raise ValueError(f'{name} part {index}: k / v must be [Bp, {num_heads}, P, 64], '
                             f'got {tuple(k.shape)} / {tuple(v.shape)}')
        if part_rows is None:
            if k.shape[0] != rows:
                raise ValueError(f'{name} part {index}: without a row map k needs {rows} rows, got {k.shape[0]}')
        else:
            bad = part_rows.dtype != torch.int64 or part_rows.dim() != 1 or part_rows.shape[0] != rows
            if bad:
                raise ValueError(f'{name} part {index}: rows must be an int64 [{rows}] tensor, '
                                 f'got {part_rows.dtype} {tuple(part_rows.shape)}')
        if k.shape[2] < 1:
            raise ValueError(f'{name} part {index}: needs at least one key')
        counts.append(k.shape[2])
    if sum(counts) > MAX_KEYS:
        raise ValueError(f'{name}: needs at most {MAX_KEYS} keys, got {counts}')
    if heads not in HEADS_CHOICES or num_heads % heads != 0:
        raise ValueError(f'heads per program must be in {HEADS_CHOICES} and divide H={num_heads}, got {heads}')
    return counts


def pack_parts(parts):
    """1-3 (k, v, rows) parts -> the flat [k0, v0, r0, k1, v1, r1, k2, v2, r2] op arguments (None where unused)."""
    flat = []
    for index in range(MAX_PARTS):
        if index < len(parts):
            k, v, part_rows = parts[index]
            flat.extend([k, v, part_rows])
        else:
            flat.extend([None, None, None])
    return flat


def unpack_parts(flat):
    """The inverse of pack_parts (parts end at the first missing k)."""
    parts = []
    for index in range(MAX_PARTS):
        k = flat[3 * index]
        if k is None:
            break
        parts.append((k, flat[3 * index + 1], flat[3 * index + 2]))
    return parts


def _kernel_part_args(parts, index, fallback):
    """Pointer / stride arguments of part `index` (the fallback tensor's where the part is missing: never read)."""
    if index < len(parts):
        k, v, part_rows = parts[index]
        rows_arg = fallback if part_rows is None else part_rows
        args = [k, k.stride(0), k.stride(1), k.stride(2), v, v.stride(0), v.stride(1), v.stride(2), rows_arg]
        return args, k.shape[2], part_rows is not None
    args = [fallback, 0, 0, 0, fallback, 0, 0, 0, fallback]
    return args, 0, False


@torch.library.custom_op('lewm::short_attention_groups', mutates_args=())
def _groups_op(qa: torch.Tensor,
               ka0: torch.Tensor, va0: torch.Tensor, ra0: Optional[torch.Tensor],
               ka1: Optional[torch.Tensor], va1: Optional[torch.Tensor], ra1: Optional[torch.Tensor],
               ka2: Optional[torch.Tensor], va2: Optional[torch.Tensor], ra2: Optional[torch.Tensor],
               qb: Optional[torch.Tensor],
               kb0: Optional[torch.Tensor], vb0: Optional[torch.Tensor], rb0: Optional[torch.Tensor],
               kb1: Optional[torch.Tensor], vb1: Optional[torch.Tensor], rb1: Optional[torch.Tensor],
               kb2: Optional[torch.Tensor], vb2: Optional[torch.Tensor], rb2: Optional[torch.Tensor],
               heads: int) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError('Triton is required for lewm::short_attention_groups on CUDA')
    parts_a = unpack_parts([ka0, va0, ra0, ka1, va1, ra1, ka2, va2, ra2])
    check_group('group A', qa, parts_a, heads)
    rows_a, num_heads, _, _ = qa.shape
    rows_b = 0
    parts_b = []
    if qb is not None:
        parts_b = unpack_parts([kb0, vb0, rb0, kb1, vb1, rb1, kb2, vb2, rb2])
        check_group('group B', qb, parts_b, heads)
        if qb.shape[1] != num_heads:
            raise ValueError(f'group B needs {num_heads} heads, got {qb.shape[1]}')
        rows_b = qb.shape[0]
    output = torch.empty((rows_a + rows_b, num_heads * HEAD_DIM), device=qa.device, dtype=torch.float32)
    qb_arg = qa if qb is None else qb
    a_args = []
    a_counts = []
    a_maps = []
    b_args = []
    b_counts = []
    b_maps = []
    for index in range(MAX_PARTS):
        args, count, has_rows = _kernel_part_args(parts_a, index, qa)
        a_args.extend(args)
        a_counts.append(count)
        a_maps.append(has_rows)
        args, count, has_rows = _kernel_part_args(parts_b, index, qa)
        b_args.extend(args)
        b_counts.append(count)
        b_maps.append(has_rows)
    grid = ((rows_a + rows_b) * (num_heads // heads),)
    _groups_attention_kernel[grid](
        output,
        qa, qa.stride(0), qa.stride(1),
        *a_args,
        qb_arg, qb_arg.stride(0), qb_arg.stride(1),
        *b_args,
        num_heads, rows_a,
        PA0=a_counts[0], PA1=a_counts[1], PA2=a_counts[2],
        RA0=a_maps[0], RA1=a_maps[1], RA2=a_maps[2],
        PB0=b_counts[0], PB1=b_counts[1], PB2=b_counts[2],
        RB0=b_maps[0], RB1=b_maps[1], RB2=b_maps[2],
        HAS_B=qb is not None, HEADS=heads, BLOCK_D=HEAD_DIM,
        num_warps=warps_for(heads),
    )
    return output


@_groups_op.register_fake
def _groups_fake(qa, ka0, va0, ra0, ka1, va1, ra1, ka2, va2, ra2,
                 qb, kb0, vb0, rb0, kb1, vb1, rb1, kb2, vb2, rb2, heads):
    rows = qa.shape[0]
    if qb is not None:
        rows = rows + qb.shape[0]
    return torch.empty((rows, qa.shape[1] * HEAD_DIM), device=qa.device, dtype=torch.float32)


def reference_group(q, parts):
    """One group of attend_groups with explicit gathers + cat + optimized.explicit_attention. Returns [N, H*64]."""
    keys = []
    values = []
    for k, v, part_rows in parts:
        if part_rows is not None:
            k = k.index_select(0, part_rows)
            v = v.index_select(0, part_rows)
        keys.append(k)
        values.append(v)
    k = torch.cat(keys, dim=2)
    v = torch.cat(values, dim=2)
    mask = O.attention_mask(1, k.shape[2], q.device, False)
    value = O.explicit_attention(q, k, v, mask)
    width = value.shape[1] * value.shape[3]
    return value.transpose(1, 2).reshape(-1, width)


def reference_groups(qa, parts_a, qb=None, parts_b=None):
    """attend_groups as one reference attention per group and a cat (group A rows first). Returns [NA + NB, H*64]."""
    out_a = reference_group(qa, parts_a)
    if qb is None:
        return out_a
    out_b = reference_group(qb, parts_b)
    return torch.cat((out_a, out_b), dim=0)


def attend_groups(qa, parts_a, qb=None, parts_b=None, heads=DEFAULT_HEADS):
    """Single-query attention of two row groups (group B optional), each over 1-3 key parts read in place.
    Returns one [NA + NB, H*64] matrix (group A rows first)."""
    if not uses_kernel(qa):
        return reference_groups(qa, parts_a, qb, parts_b)
    flat_a = pack_parts(parts_a)
    flat_b = [None] * (3 * MAX_PARTS)
    if qb is not None:
        flat_b = pack_parts(parts_b)
    return _groups_op(qa, *flat_a, qb, *flat_b, heads)
