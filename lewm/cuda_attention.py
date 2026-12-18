"""Single-dispatch strict-FP32 Triton short-attention kernel for 1-3 keys and 64-wide heads (CUDA).

CUDA version of `metal_attention.py`. One kernel reads the strided [B, H, T, 64] Q/K/V views from the
packed `to_qkv` projection, computes FP32 dot products, a max-subtracted FP32 softmax and the weighted
V sum, and writes contiguous [B, Q, H, 64]. It returns that as a [B, H, Q, 64] view, so the later
`.transpose(1, 2).reshape(B, Q, -1)` before `to_out` needs no copy.

It is a `torch.library.custom_op`, so torch.compile and CUDA graphs trace through it without graph breaks.
"""
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

if HAS_TRITON:
    @triton.jit
    def _short_attention_kernel(
        out_ptr, q_ptr, k_ptr, v_ptr,
        sq_b, sq_h, sq_t,
        sk_b, sk_h, sk_t,
        sv_b, sv_h, sv_t,
        H,
        Q: tl.constexpr,
        K: tl.constexpr,
        CAUSAL: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        qi = pid % Q
        tmp = pid // Q
        h = tmp % H
        b = tmp // H

        d = tl.arange(0, BLOCK_D)
        q_off = b * sq_b + h * sq_h + qi * sq_t + d
        q_vec = tl.load(q_ptr + q_off).to(tl.float32)

        kb_base = b * sk_b + h * sk_h + d
        vb_base = b * sv_b + h * sv_h + d
        scale = 0.125  # 64 ** -0.5

        if K == 1:
            out_vec = tl.load(v_ptr + vb_base).to(tl.float32)
        elif K == 2:
            k0 = tl.load(k_ptr + kb_base).to(tl.float32)
            k1 = tl.load(k_ptr + kb_base + sk_t).to(tl.float32)
            s0 = tl.sum(q_vec * k0, axis=0) * scale
            s1 = tl.sum(q_vec * k1, axis=0) * scale
            if CAUSAL:
                mask1 = qi >= 1
                m = tl.where(mask1, tl.maximum(s0, s1), s0)
                e0 = tl.exp(s0 - m)
                e1 = tl.where(mask1, tl.exp(tl.where(mask1, s1, m) - m), 0.0)
            else:
                m = tl.maximum(s0, s1)
                e0 = tl.exp(s0 - m)
                e1 = tl.exp(s1 - m)
            inv = 1.0 / (e0 + e1)
            v0 = tl.load(v_ptr + vb_base).to(tl.float32)
            v1 = tl.load(v_ptr + vb_base + sv_t).to(tl.float32)
            out_vec = (e0 * inv) * v0 + (e1 * inv) * v1
        else:  # K == 3
            k0 = tl.load(k_ptr + kb_base).to(tl.float32)
            k1 = tl.load(k_ptr + kb_base + sk_t).to(tl.float32)
            k2 = tl.load(k_ptr + kb_base + 2 * sk_t).to(tl.float32)
            s0 = tl.sum(q_vec * k0, axis=0) * scale
            s1 = tl.sum(q_vec * k1, axis=0) * scale
            s2 = tl.sum(q_vec * k2, axis=0) * scale
            if CAUSAL:
                mask1 = qi >= 1
                mask2 = qi >= 2
                m01 = tl.where(mask1, tl.maximum(s0, s1), s0)
                m = tl.where(mask2, tl.maximum(m01, s2), m01)
                e0 = tl.exp(s0 - m)
                e1 = tl.where(mask1, tl.exp(tl.where(mask1, s1, m) - m), 0.0)
                e2 = tl.where(mask2, tl.exp(tl.where(mask2, s2, m) - m), 0.0)
            else:
                m = tl.maximum(tl.maximum(s0, s1), s2)
                e0 = tl.exp(s0 - m)
                e1 = tl.exp(s1 - m)
                e2 = tl.exp(s2 - m)
            inv = 1.0 / (e0 + e1 + e2)
            v0 = tl.load(v_ptr + vb_base).to(tl.float32)
            v1 = tl.load(v_ptr + vb_base + sv_t).to(tl.float32)
            v2 = tl.load(v_ptr + vb_base + 2 * sv_t).to(tl.float32)
            out_vec = (e0 * inv) * v0 + (e1 * inv) * v1 + (e2 * inv) * v2

        out_off = ((b * Q + qi) * H + h) * BLOCK_D + d
        tl.store(out_ptr + out_off, out_vec)


@torch.library.custom_op('lewm::short_attention', mutates_args=())
def _short_attention_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError('Triton is required for lewm::short_attention on CUDA')
    if any(t.dtype != torch.float32 or t.shape[-1] != 64 or t.stride(-1) != 1 for t in (q, k, v)):
        raise ValueError('Requires FP32 tensors with contiguous 64-wide heads')
    b, h, q_len, _ = q.shape
    k_len = k.shape[-2]
    if k.shape != v.shape or q.shape[:2] != k.shape[:2] or not 1 <= q_len <= k_len <= 3:
        raise ValueError(f'Unsupported short_attention shapes: q={tuple(q.shape)}, k={tuple(k.shape)}')
    output = torch.empty((b, q_len, h, 64), device=q.device, dtype=torch.float32)
    grid = (b * h * q_len,)
    _short_attention_kernel[grid](
        output, q, k, v,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        h,
        Q=q_len,
        K=k_len,
        CAUSAL=causal,
        BLOCK_D=64,
        num_warps=2,
    )
    return output


@_short_attention_op.register_fake
def _short_attention_fake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    b, h, q_len, _ = q.shape
    return torch.empty((b, q_len, h, 64), device=q.device, dtype=torch.float32)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    """q, k, v: [B, H, T, 64] FP32 CUDA views with T <= 3. Returns [B, H, Q, 64] view of [B, Q, H, 64]."""
    return _short_attention_op(q, k, v, causal).transpose(1, 2)
