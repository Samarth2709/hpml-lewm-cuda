"""Single-dispatch FP32 Metal attention for 1-3 keys and 64-wide heads (Apple MPS only).

One 64-thread group (two 32-lane SIMD groups) per (candidate, head, query). It reads the strided
Q/K/V views produced by the packed QKV projection, so no copies are needed, and writes the
[B, Q, H, 64] layout the output projection consumes. It uses 32-bit indexing, which is faster than 64-bit.
"""
from functools import lru_cache
import os
import torch

SOURCE = r'''
#include <metal_stdlib>
using namespace metal;
kernel void short_attention(
    device float* out,
    const device float* q,
    const device float* k,
    const device float* v,
    constant int* p,
    uint2 group [[threadgroup_position_in_grid]],
    uint2 local [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint d=local.x;
    const int heads=p[9], queries=p[10], keys=p[11];
    const int qi=group.y%queries;
    const int h=(group.y/queries)%heads;
    const int b=group.y/(queries*heads);
    const int count=p[12] ? qi+1 : keys;
    const float query=q[b*p[0]+h*p[1]+qi*p[2]+d];
    threadgroup float partial[6];
    float scores[3];
    for (int j=0;j<count;++j) {
        float product=query*k[b*p[3]+h*p[4]+j*p[5]+d];
        float sum=simd_sum(product);
        if (lane==0) partial[2*j+simd]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scores[j]=(partial[2*j]+partial[2*j+1])*0.125f;
    }
    float maximum=scores[0];
    for (int j=1;j<count;++j) maximum=max(maximum,scores[j]);
    float weights[3];
    float denominator=0.0f;
    for (int j=0;j<count;++j) {
        weights[j]=exp(scores[j]-maximum);
        denominator=denominator+weights[j];
    }
    float result=0.0f;
    for (int j=0;j<count;++j) {
        float weight=weights[j]/denominator;
        result=result+weight*v[b*p[6]+h*p[7]+j*p[8]+d];
    }
    out[((b*queries+qi)*heads+h)*64+d]=result;
}
'''
INT_MAX = 2**31 - 1


@lru_cache(maxsize=1)
def kernel():
    if os.environ.get('PYTORCH_MPS_FAST_MATH', '0') != '0':
        raise ValueError('Safe FP32 math required (PYTORCH_MPS_FAST_MATH=0)')
    fn = torch.mps.compile_shader(SOURCE).short_attention
    if fn.thread_execution_width != 32 or fn.max_threads_per_threadgroup < 64:
        raise RuntimeError('Kernel requires two 32-lane SIMD groups')
    return fn


def attend(q, k, v, causal):
    """q, k, v: [B, H, T, 64] FP32 MPS views with T <= 3. Returns [B, H, Q, 64]."""
    if any(t.dtype != torch.float32 or t.shape[-1] != 64 or t.stride(-1) != 1 for t in (q, k, v)):
        raise ValueError('Requires FP32 tensors with contiguous 64-wide heads')
    if k.shape != v.shape or q.shape[:2] != k.shape[:2] or not 1 <= q.shape[-2] <= k.shape[-2] <= 3:
        raise ValueError('Requires matching batch/heads and 1-3 keys')
    for t in (q, k, v):  # every address must fit the kernel's signed 32-bit indexing
        if sum((n - 1)*s for n, s in zip(t.shape, t.stride())) > INT_MAX:
            raise ValueError('Tensor exceeds signed 32-bit indexing')
    b, h, queries, _ = q.shape
    output = torch.empty((b, queries, h, 64), device=q.device, dtype=torch.float32)
    metadata = (*q.stride()[:3], *k.stride()[:3], *v.stride()[:3], h, queries, k.shape[-2], int(causal))
    kernel()(output, q, k, v, metadata, arg_casts={4: 'int32'}, threads=[64, b*h*queries], group_size=[64, 1])
    return output.transpose(1, 2)
