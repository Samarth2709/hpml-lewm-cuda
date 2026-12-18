"""Fused Triton kernels for the single-request BF16 planner on Intel XPU ('late' tree).

Each kernel rounds exactly where the unfused PyTorch ops round, so plans replay bit for bit.
A product of two BF16 inputs is rounded to BF16 before the FP32 residual add. Attention keeps
the original score reduction and softmax, and sums values in token order with FP32 probabilities.
"""
from functools import partial

import torch
import triton
import triton.language as tl


@triton.jit
def _pointwise(X, A, B, Y, N, SX: tl.constexpr, SA: tl.constexpr, SB: tl.constexpr,
               MODULATE: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    row, col = index // 192, index % 192
    x = tl.load(X + row * SX + col, valid, 0.).to(tl.float32)
    a = tl.load(A + row * SA + col, valid, 0.).to(tl.float32)
    b = tl.load(B + row * SB + col, valid, 0.).to(tl.float32)
    if MODULATE:
        scaled = (1. + b).to(tl.bfloat16).to(tl.float32)
        y = x * scaled + a
    else:
        product = (a * b).to(tl.bfloat16).to(tl.float32)
        y = x + product
    tl.store(Y + index, y, valid)


def _stride(t):
    # A last-token slice and a full window have different row pitches.
    if t.ndim != 3 or t.shape[-1] != 192 or t.stride(-1) != 1:
        raise ValueError('Expected 192 features with contiguous columns')
    if t.shape[1] == 1:
        return t.stride(0)
    if t.stride(0) != t.stride(1) * t.shape[1]:
        raise ValueError('Expected equally spaced rows within and across windows')
    return t.stride(1)


def _point(x, a, b, modulate):
    if not (x.shape == a.shape == b.shape and x.dtype == torch.float32
            and a.dtype == b.dtype == torch.bfloat16 and x.device == a.device == b.device
            and x.device.type == 'xpu'):
        raise ValueError('Expected matched FP32 activations and BF16 factors on XPU')
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    _pointwise[(triton.cdiv(x.numel(), 256),)](
        x, a, b, y, x.numel(), _stride(x), _stride(a), _stride(b), modulate, 256,
        enable_fp_fusion=False)
    return y


def modulation(x, shift, scale):
    return _point(x, shift, scale, True)


def residual(x, gate, branch):
    return _point(x, gate, branch, False)


@triton.jit
def _weighted_values(W, V, PV, PARENT, Y, N, P: tl.constexpr, H: tl.constexpr, Q: tl.constexpr,
                     K: tl.constexpr, VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr,
                     PS0: tl.constexpr, PS1: tl.constexpr, PS2: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    head = (index // (Q * 64)) % H
    batch = index // (H * Q * 64)
    col = index % 64
    weight_row = (index // 64) * K
    if PARENT is not None:
        ancestor = tl.load(PARENT + batch, valid, 0)
        parent_ok = valid & (ancestor >= 0) & (ancestor < P)
    total = tl.full((BLOCK,), 0., tl.float32)
    for k in tl.static_range(K):
        weight = tl.load(W + weight_row + k, valid, 0.)
        if PARENT is None:
            value = tl.load(V + batch * VS0 + head * VS1 + k * VS2 + col, valid, 0.)
        elif k < K - 1:
            value = tl.load(PV + ancestor * PS0 + head * PS1 + k * PS2 + col, parent_ok, 0.)
        else:
            value = tl.load(V + batch * VS0 + head * VS1 + col, valid, 0.)
        total = total + weight * value.to(tl.float32)
    tl.store(Y + index, total, valid)


def _values(weights, v, parent_v=None, parent=None):
    n, h, q, k = weights.shape
    if not (weights.is_contiguous() and weights.dtype == torch.float32 and 1 <= k <= 3
            and v.shape == (n, h, k if parent is None else 1, 64) and v.stride(-1) == 1
            and v.dtype == torch.bfloat16 and v.device == weights.device and v.device.type == 'xpu'):
        raise ValueError('Unsupported short attention operands')
    pitch = (0, 0, 0)
    if parent is not None:
        if not (k == 3 and q == 1 and parent.shape == (n,) and parent.is_contiguous()
                and parent.dtype == torch.long and parent.device == parent_v.device == v.device
                and parent_v.shape[1:] == (h, 2, 64) and parent_v.dtype == v.dtype and parent_v.stride(-1) == 1):
            raise ValueError('Expected two parent slots followed by the child slot')
        pitch = parent_v.stride()[:3]
    out = torch.empty((n, h, q, 64), device=v.device, dtype=torch.float32)
    _weighted_values[(triton.cdiv(out.numel(), 256),)](
        weights, v, parent_v, parent, out, out.numel(), 0 if parent is None else len(parent_v),
        h, q, k, *v.stride()[:3], *pitch, 256,
        enable_fp_fusion=False)
    return out


def attention(q, k, v, mask):
    scores = (q.unsqueeze(-2) * k.unsqueeze(-3)).sum(-1) * (q.shape[-1] ** -0.5)
    # The only single-query windows in this rollout attend to every key.
    if q.shape[2] > 1:
        scores = scores.masked_fill(~mask, float('-inf'))
    return _values(scores.softmax(-1), v)


@triton.jit
def _child_products(Q, PK, K, PARENT, OUT, N, P: tl.constexpr, H: tl.constexpr, QS: tl.constexpr,
                    KS: tl.constexpr, PS0: tl.constexpr, PS2: tl.constexpr, BLOCK: tl.constexpr):
    # One program computes the three key products for the same query lanes.
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    batch = index // (64 * H)
    lane = index % (64 * H)
    ancestor = tl.load(PARENT + batch, valid, 0)
    parent_ok = valid & (ancestor >= 0) & (ancestor < P)
    q = tl.load(Q + batch * QS + lane, valid, 0.).to(tl.float32)
    dst = (index // 64) * 192 + index % 64
    for token in tl.static_range(2):
        key = tl.load(PK + ancestor * PS0 + token * PS2 + lane, parent_ok, 0.)
        tl.store(OUT + dst + token * 64, q * key.to(tl.float32), valid)
    key = tl.load(K + batch * KS + lane, valid, 0.)
    tl.store(OUT + dst + 128, q * key.to(tl.float32), valid)


def _products(q, kp, k, parent):
    n, h, t, d = q.shape
    if not (t == 1 and d == 64 and kp.shape[1:] == (h, 2, 64) and k.shape == q.shape
            and parent.shape == (n,) and parent.device == q.device and parent.is_contiguous()
            and parent.dtype == torch.long and q.device.type == 'xpu'
            and all(x.device == q.device and x.dtype == torch.bfloat16 and x.stride(-1) == 1
                    and x.stride(1) == 64 for x in (q, kp, k))):
        raise ValueError('Expected contiguous BF16 heads with two parent keys')
    out = torch.empty((n, h, 1, 3, 64), device=q.device, dtype=torch.bfloat16)
    _child_products[(triton.cdiv(q.numel(), 256),)](
        q, kp, k, parent, out, q.numel(), len(kp), h, q.stride(0), k.stride(0), kp.stride(0), kp.stride(2), 256)
    return out


def child_attention(q, kp, vp, k, v, parent):
    # Read the two shared parent values in place. Five leaves reuse each pair.
    # Keep the native score reduction. A different reduction tree can change elite selection.
    scores = _products(q, kp, k, parent).sum(-1) * (q.shape[-1] ** -0.5)
    return _values(scores.softmax(-1), v, vp, parent)


class _Ops:
    OPS = (modulation, residual, attention)
    child_attention = staticmethod(child_attention)


def prepare_rollout(model, layout, plan):
    import fast_rollout as FR
    if (layout != 'late' or plan is None or plan.batch_size != 1
            or next(model.parameters()).device.type != 'xpu'):
        raise ValueError('The fused graph needs a single late tree on XPU')
    if plan.counts != (30, 30, 60, 60, 300) or plan.parents[4] is None:
        raise ValueError('Expected the original five-level ancestry')
    parents = plan.parents[4]
    if not torch.equal(parents, torch.arange(60, device=parents.device).repeat_interleave(5)):
        raise ValueError('Unexpected terminal parent map')
    return partial(FR.rollout_fast, model, layout=layout, plan=plan,
                   tables=FR.get_conditioning_tables(model, plan), hoist_conditioning=True,
                   merge_shared_window=True, d0_shortcut=True, flat_mod_gather=True,
                   flat_gather=FR.get_flat_gather(plan), native_ops=_Ops)
