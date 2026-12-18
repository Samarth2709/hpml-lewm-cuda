// Strict-FP32 SIMT GEMM kernels for the narrow (few-row) GEMMs of the LeWM rollout (I27). Built and tuned by
// lewm/narrow_gemm.py with nvcc -O3 -arch=sm_89 and no fast-math flags.
//
//   y[M, N] = epilogue(x[M, K] @ w[N, K]^T + bias)
//
// x is contiguous or row-strided (inner dimension contiguous, row stride a multiple of 4 floats). w is the [N, K]
// row-major weight. Every product is one fmaf on the CUDA cores, summed in a fixed order (k ascending). No tensor
// cores, no TF32, no atomics, so every direct variant returns the same bits.
//
// One CTA computes BM rows x BN columns over one K range: the whole K ("linear") or one of S equal slices
// ("partials": out[s] = x[:, slice s] @ w[:, slice s]^T, no bias; the consumer kernel sums the S partials + bias).
// Shared memory holds BK-wide, K-contiguous chunks of x [BM, BK] and w [BN, BK], double buffered: the next chunk is
// loaded into registers while the current one is multiplied. Each thread owns TM x TN outputs, interleaved (rows ty,
// ty + BM/TM, ...; columns tx, tx + BN/TN, ...), so neighbouring threads read neighbouring weight rows (no bank
// conflicts with 4 floats of row padding) and write neighbouring output columns.
//
// Epilogues: 0 = none, 1 = + bias, 2 = + bias then exact erf GELU (the F.gelu(approximate='none') formula).
//
// Variant tables and entry points, one section each below:
//   plain   (I27)   BM <= 64, one row block                                  linear, partials
//   blocked (I30a)  the plain tiles with grid z = ceil(M / BM) row blocks     linear_blocked, partials_blocked
//   attn    (I29)   single-query attention fused into the to_out partials     attn_out_partials
//   wide    (I31)   BM = 128 tiles for M up to 480                           linear_wide, partials_wide
//   async   (I35)   cp.async pipeline, 3 or 4 stages                         linear_async, partials_async
//   deep    (I36)   the async kernel with 5 or 6 stages                      linear_deep, partials_deep
//   ep      (I40)   BatchNorm + GELU and bias + SiLU epilogues; also the      linear_ep, bn_gelu, action_embed
//                   pointwise bn_gelu and the fused action embedding
//   w192    (I59)   one 192 x 64 tile for the depth-3 QKV (M = 180)          linear_w192
// The blocked, wide, async, deep and w192 tables reuse the plain kernel's inner loop and epilogue, so they return
// the same bits as a plain variant with the same K split.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace {

constexpr int MAX_ROWS = 64;
constexpr int MAX_BLOCKED_ROWS = 1024;  // I30a: the row-blocked entry points accept 1 <= M <= this
constexpr int EPILOGUE_NONE = 0;
constexpr int EPILOGUE_BIAS = 1;
constexpr int EPILOGUE_GELU = 2;
constexpr int SMEM_PAD = 4;  // floats of padding per shared-memory row (keeps every row 16-byte aligned)
constexpr int STATIC_SMEM_LIMIT = 48 * 1024;
constexpr int ASYNC_SMEM_LIMIT = 99 * 1024;  // I35: largest dynamic shared memory per CTA on sm_89 (opt-in)
constexpr float GELU_ALPHA = 0.70710678118654752f;  // 1 / sqrt(2), as torch's kAlpha = M_SQRT1_2

// Compile-time sizes of one tile configuration.
template <int BM, int BN, int BK, int TM, int TN>
struct Tile {
  static constexpr int ROW_THREADS = BM / TM;       // threads along the rows
  static constexpr int COL_THREADS = BN / TN;       // threads along the columns
  static constexpr int THREADS = ROW_THREADS * COL_THREADS;
  static constexpr int LD = BK + SMEM_PAD;          // floats per shared-memory row
  static constexpr int K4 = BK / 4;                 // float4 values per row of one chunk
  static constexpr int X_VECS = BM * K4;            // float4 values of one x chunk
  static constexpr int W_VECS = BN * K4;            // float4 values of one w chunk
  static constexpr int X_LOADS = (X_VECS + THREADS - 1) / THREADS;  // float4 loads per thread
  static constexpr int W_LOADS = (W_VECS + THREADS - 1) / THREADS;
  static constexpr int SMEM_BYTES = 2 * (BM + BN) * LD * 4;          // two buffers
};

__device__ __forceinline__ float gelu_exact(float v) {
  // torch: x * 0.5 * (1 + erf(x * M_SQRT1_2)), evaluated left to right in FP32.
  const float half_v = v * 0.5f;
  const float erf_term = erff(v * GELU_ALPHA);
  return half_v * (1.0f + erf_term);
}

// Global -> registers: this thread's float4 values of the x chunk that starts at column k (rows >= M are zeros).
// LOADS float4 loads per thread, VECS float4 values per chunk, K4 float4 values per chunk row.
template <int LOADS, int VECS, int K4, int THREADS>
__device__ __forceinline__ void load_x_chunk(float4 (&regs)[LOADS], const float* __restrict__ x, int64_t x_stride,
                                             int rows, int k) {
  #pragma unroll
  for (int l = 0; l < LOADS; ++l) {
    const int v = threadIdx.x + l * THREADS;
    float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (v < VECS) {
      const int row = v / K4;
      const int quad = v % K4;
      if (row < rows) {
        const float* src = x + static_cast<int64_t>(row) * x_stride + k + quad * 4;
        value = __ldg(reinterpret_cast<const float4*>(src));
      }
    }
    regs[l] = value;
  }
}

// Global -> registers: this thread's float4 values of the w chunk of columns col0 .. col0 + BN - 1 (columns >= N
// are zeros).
template <int LOADS, int VECS, int K4, int THREADS>
__device__ __forceinline__ void load_w_chunk(float4 (&regs)[LOADS], const float* __restrict__ w, int depth, int cols,
                                             int col0, int k) {
  #pragma unroll
  for (int l = 0; l < LOADS; ++l) {
    const int v = threadIdx.x + l * THREADS;
    float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (v < VECS) {
      const int row = v / K4;
      const int quad = v % K4;
      const int col = col0 + row;
      if (col < cols) {
        const float* src = w + static_cast<int64_t>(col) * depth + k + quad * 4;
        value = __ldg(reinterpret_cast<const float4*>(src));
      }
    }
    regs[l] = value;
  }
}

// Registers -> one shared-memory buffer (rows of LD floats).
template <int LOADS, int VECS, int K4, int LD, int THREADS>
__device__ __forceinline__ void store_chunk(float* buffer, const float4 (&regs)[LOADS]) {
  #pragma unroll
  for (int l = 0; l < LOADS; ++l) {
    const int v = threadIdx.x + l * THREADS;
    if (v < VECS) {
      const int row = v / K4;
      const int quad = v % K4;
      *reinterpret_cast<float4*>(buffer + row * LD + quad * 4) = regs[l];
    }
  }
}

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
narrow_linear_kernel(const float* __restrict__ x, int64_t x_stride, const float* __restrict__ w,
                     const float* __restrict__ bias, float* __restrict__ y, int rows, int cols, int depth,
                     int slice_depth, int epilogue) {
  using T = Tile<BM, BN, BK, TM, TN>;
  __shared__ __align__(16) float xs[2][BM * T::LD];
  __shared__ __align__(16) float ws[2][BN * T::LD];

  const int tx = threadIdx.x % T::COL_THREADS;
  const int ty = threadIdx.x / T::COL_THREADS;
  const int col0 = blockIdx.x * BN;
  const int split = blockIdx.y;
  const int k_begin = split * slice_depth;
  const int chunks = slice_depth / BK;

  // I30a row block: this CTA computes rows row0 .. row0 + block_rows - 1 (row0 = 0 and block_rows = M without row
  // blocks, i.e. with gridDim.z = 1).
  const int row0 = blockIdx.z * BM;
  int block_rows = rows - row0;
  if (block_rows > BM) {
    block_rows = BM;
  }
  const float* x_block = x + static_cast<int64_t>(row0) * x_stride;

  float acc[TM][TN];
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      acc[i][j] = 0.0f;
    }
  }

  float4 x_regs[T::X_LOADS];
  float4 w_regs[T::W_LOADS];

  // Chunk 0 into buffer 0.
  load_x_chunk<T::X_LOADS, T::X_VECS, T::K4, T::THREADS>(x_regs, x_block, x_stride, block_rows, k_begin);
  load_w_chunk<T::W_LOADS, T::W_VECS, T::K4, T::THREADS>(w_regs, w, depth, cols, col0, k_begin);
  store_chunk<T::X_LOADS, T::X_VECS, T::K4, T::LD, T::THREADS>(xs[0], x_regs);
  store_chunk<T::W_LOADS, T::W_VECS, T::K4, T::LD, T::THREADS>(ws[0], w_regs);
  __syncthreads();

  for (int chunk = 0; chunk < chunks; ++chunk) {
    const int current = chunk & 1;
    const bool has_next = chunk + 1 < chunks;
    if (has_next) {
      // Start the next chunk's global loads; they complete while this chunk is computed.
      const int k_next = k_begin + (chunk + 1) * BK;
      load_x_chunk<T::X_LOADS, T::X_VECS, T::K4, T::THREADS>(x_regs, x_block, x_stride, block_rows, k_next);
      load_w_chunk<T::W_LOADS, T::W_VECS, T::K4, T::THREADS>(w_regs, w, depth, cols, col0, k_next);
    }

    const float* x_buf = xs[current];
    const float* w_buf = ws[current];
    #pragma unroll
    for (int kk = 0; kk < BK; kk += 4) {
      float4 a[TM];
      float4 b[TN];
      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        const int row = ty + i * T::ROW_THREADS;
        a[i] = *reinterpret_cast<const float4*>(x_buf + row * T::LD + kk);
      }
      #pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int col = tx + j * T::COL_THREADS;
        b[j] = *reinterpret_cast<const float4*>(w_buf + col * T::LD + kk);
      }
      // k = kk, kk + 1, kk + 2, kk + 3 in this order for every output.
      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] = fmaf(a[i].x, b[j].x, acc[i][j]);
        }
      }
      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] = fmaf(a[i].y, b[j].y, acc[i][j]);
        }
      }
      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] = fmaf(a[i].z, b[j].z, acc[i][j]);
        }
      }
      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] = fmaf(a[i].w, b[j].w, acc[i][j]);
        }
      }
    }

    if (has_next) {
      // The other buffer: every thread finished reading it before the last __syncthreads.
      store_chunk<T::X_LOADS, T::X_VECS, T::K4, T::LD, T::THREADS>(xs[1 - current], x_regs);
      store_chunk<T::W_LOADS, T::W_VECS, T::K4, T::LD, T::THREADS>(ws[1 - current], w_regs);
    }
    __syncthreads();
  }

  // Epilogue: slice `split` of the output (the only slice when S = 1); local row `row` is output row row0 + row.
  float* out = y + static_cast<int64_t>(split) * rows * cols + static_cast<int64_t>(row0) * cols;
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = ty + i * T::ROW_THREADS;
    if (row >= block_rows) {
      continue;
    }
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = col0 + tx + j * T::COL_THREADS;
      if (col >= cols) {
        continue;
      }
      float value = acc[i][j];
      if (epilogue != EPILOGUE_NONE) {
        value = value + bias[col];
      }
      if (epilogue == EPILOGUE_GELU) {
        value = gelu_exact(value);
      }
      out[static_cast<int64_t>(row) * cols + col] = value;
    }
  }
}

// --------------------------------------------------------------------------------------------------
// I29: single-query short attention fused into the to_out K-slice partials
// --------------------------------------------------------------------------------------------------
//
//   out [16, M, N]: out[h] = attn_h [M, 64] @ w[:, h*64 : (h+1)*64]^T   (no bias)
//
// attn_h(m) is the attention output of head h for row m: ONE query q[m, h] over up to 3 keys, in this order: the keys
// of part a, then part b (both read at row a_rows[m], or at row m without a row map), then part c (read at row m).
// That is the key list of cuda_attention2.attend_split (parts a and c) and attend_split3 (parts a, b and c). No mask.
// FP32 math in the order of the Triton kernel (_attend_tile with 16 heads per program, 4 warps):
//   score_j  = dot(q, k_j) * 0.125: each of 16 lanes sums its 4 dims (d = 4*lane .. 4*lane + 3) as
//              fmaf(q0, k0, q1 * k1), then fmaf for dims 2 and 3 (the FMA contraction of ((p0 + p1) + p2) + p3);
//              then a butterfly over the 16 lanes (shuffle offsets 8, 4, 2, 1)
//   e_j      = expf(score_j - max_j score_j)    (IEEE expf, not __expf)
//   total    = (e_0 + e_1) + e_2                (key order)
//   weight_j = e_j / total                      (IEEE division, __fdiv_rn)
//   attn     = fmaf(weight_j, v_j, attn) for j = 0, 1, 2, starting from 0
// The tests check the result against attend_split + F.linear with lt_gemm.TOLERANCE (the reduction order inside the
// Triton kernel is the compiler's, so this is the closest match, not a guaranteed bitwise one).
//
// The GEMM part is narrow_linear_kernel's partials GEMM for one slice of 64: the same tiles, the same FMA order
// (k ascending), with x read from the shared attention tile instead of global memory.

constexpr int ATTN_HEADS = 16;
constexpr int ATTN_HEAD_DIM = 64;
constexpr int ATTN_DEPTH = ATTN_HEADS * ATTN_HEAD_DIM;  // to_out's K
constexpr int ATTN_MAX_KEYS = 3;
constexpr int ATTN_LANES = 16;                          // threads per attention row, 4 dims each
constexpr int ATTN_LD = ATTN_HEAD_DIM + SMEM_PAD;       // floats per row of the shared attention tile
constexpr float ATTN_SCALE = 0.125f;                    // 64 ** -0.5
constexpr unsigned int FULL_MASK = 0xffffffffu;

// One key of the key list (and its value). The pointers already point at this key's position inside its part.
struct AttnKey {
  const float* k;
  const float* v;
  int64_t k_row;    // strides in floats
  int64_t k_head;
  int64_t v_row;
  int64_t v_head;
  int gathered;     // 1: read at row a_rows[m] (parts a and b), 0: read at row m (part c)
};

// Everything the attention prologue reads (a kernel argument, passed by value).
struct AttnArgs {
  const float* q;
  int64_t q_row;
  int64_t q_head;
  const int64_t* row_map;  // a_rows [M], or nullptr: then gathered keys are read at row m too
  int keys;                // 1 .. ATTN_MAX_KEYS
  AttnKey key[ATTN_MAX_KEYS];
};

// dot(q, k) over the 64 dims of one head: this lane's 4 dims, then the sum over the 16 lanes of its row group.
// Every lane of the group gets the same value. All 32 lanes of the warp must call it (full-mask shuffles; the
// offsets stay inside each half of the warp, so the two row groups of a warp do not mix).
__device__ __forceinline__ float group_dot(float4 q, float4 k) {
  float part = q.y * k.y;
  part = fmaf(q.x, k.x, part);
  part = fmaf(q.z, k.z, part);
  part = fmaf(q.w, k.w, part);
  part = part + __shfl_xor_sync(FULL_MASK, part, 8);
  part = part + __shfl_xor_sync(FULL_MASK, part, 4);
  part = part + __shfl_xor_sync(FULL_MASK, part, 2);
  part = part + __shfl_xor_sync(FULL_MASK, part, 1);
  return part;
}

// The attention output of row m, head `head`, dims d .. d + 3 (this lane's part).
__device__ __forceinline__ float4 attention_row(const AttnArgs& args, int m, int head, int d) {
  const float* q_ptr = args.q + static_cast<int64_t>(m) * args.q_row + static_cast<int64_t>(head) * args.q_head + d;
  const float4 q = __ldg(reinterpret_cast<const float4*>(q_ptr));
  int64_t gathered_row = m;
  if (args.row_map != nullptr) {
    gathered_row = args.row_map[m];
  }

  // Scores and values of the keys, in key order.
  float score[ATTN_MAX_KEYS];
  float4 value[ATTN_MAX_KEYS];
  #pragma unroll
  for (int j = 0; j < ATTN_MAX_KEYS; ++j) {
    score[j] = 0.0f;
    value[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (j < args.keys) {
      const AttnKey& key = args.key[j];
      int64_t row = m;
      if (key.gathered) {
        row = gathered_row;
      }
      const float* k_ptr = key.k + row * key.k_row + static_cast<int64_t>(head) * key.k_head + d;
      const float* v_ptr = key.v + row * key.v_row + static_cast<int64_t>(head) * key.v_head + d;
      const float4 k = __ldg(reinterpret_cast<const float4*>(k_ptr));
      value[j] = __ldg(reinterpret_cast<const float4*>(v_ptr));
      score[j] = group_dot(q, k) * ATTN_SCALE;
    }
  }

  // Max-subtracted softmax with IEEE expf and IEEE division.
  float top = score[0];
  #pragma unroll
  for (int j = 1; j < ATTN_MAX_KEYS; ++j) {
    if (j < args.keys) {
      top = fmaxf(top, score[j]);
    }
  }
  float e[ATTN_MAX_KEYS];
  #pragma unroll
  for (int j = 0; j < ATTN_MAX_KEYS; ++j) {
    e[j] = 0.0f;
    if (j < args.keys) {
      e[j] = expf(score[j] - top);
    }
  }
  float total = e[0];
  #pragma unroll
  for (int j = 1; j < ATTN_MAX_KEYS; ++j) {
    if (j < args.keys) {
      total = total + e[j];
    }
  }

  // Weighted sum of the values in key order.
  float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  #pragma unroll
  for (int j = 0; j < ATTN_MAX_KEYS; ++j) {
    if (j < args.keys) {
      const float weight = __fdiv_rn(e[j], total);
      out.x = fmaf(weight, value[j].x, out.x);
      out.y = fmaf(weight, value[j].y, out.y);
      out.z = fmaf(weight, value[j].z, out.z);
      out.w = fmaf(weight, value[j].w, out.w);
    }
  }
  return out;
}

// Head `head`'s attention output for rows 0 .. BM-1 into the shared tile o ([BM, ATTN_LD] floats). Rows >= M are
// zeros. 16 lanes per row; the padding rows repeat row 0's work (and store zeros), so every lane of every warp runs
// the same number of iterations and takes part in every shuffle.
template <int BM, int THREADS>
__device__ __forceinline__ void attention_tile(float* o, const AttnArgs& args, int rows, int head) {
  constexpr int GROUPS = THREADS / ATTN_LANES;
  const int lane = threadIdx.x % ATTN_LANES;
  const int group = threadIdx.x / ATTN_LANES;
  const int d = lane * 4;
  for (int row = group; row < BM; row += GROUPS) {
    const bool valid = row < rows;
    int m = row;
    if (!valid) {
      m = 0;
    }
    float4 value = attention_row(args, m, head, d);
    if (!valid) {
      value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    *reinterpret_cast<float4*>(o + row * ATTN_LD + d) = value;
  }
}

// acc += x chunk [BM, BK] (rows of x_ld floats) @ w chunk [BN, BK]^T, k ascending: the inner loop of
// narrow_linear_kernel (same register tiling, same FMA order).
template <int BM, int BN, int BK, int TM, int TN>
__device__ __forceinline__ void multiply_chunk(float (&acc)[TM][TN], const float* x_buf, int x_ld, const float* w_buf,
                                               int tx, int ty) {
  using T = Tile<BM, BN, BK, TM, TN>;
  #pragma unroll
  for (int kk = 0; kk < BK; kk += 4) {
    float4 a[TM];
    float4 b[TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
      const int row = ty + i * T::ROW_THREADS;
      a[i] = *reinterpret_cast<const float4*>(x_buf + row * x_ld + kk);
    }
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = tx + j * T::COL_THREADS;
      b[j] = *reinterpret_cast<const float4*>(w_buf + col * T::LD + kk);
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
      #pragma unroll
      for (int j = 0; j < TN; ++j) {
        acc[i][j] = fmaf(a[i].x, b[j].x, acc[i][j]);
      }
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
      #pragma unroll
      for (int j = 0; j < TN; ++j) {
        acc[i][j] = fmaf(a[i].y, b[j].y, acc[i][j]);
      }
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
      #pragma unroll
      for (int j = 0; j < TN; ++j) {
        acc[i][j] = fmaf(a[i].z, b[j].z, acc[i][j]);
      }
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
      #pragma unroll
      for (int j = 0; j < TN; ++j) {
        acc[i][j] = fmaf(a[i].w, b[j].w, acc[i][j]);
      }
    }
  }
}

// Grid (ceil(N / BN), 16): blockIdx.y = the head = the K slice. depth = K = 1024.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
narrow_linear_attn_kernel(const AttnArgs args, const float* __restrict__ w, float* __restrict__ y, int rows, int cols,
                          int depth) {
  using T = Tile<BM, BN, BK, TM, TN>;
  constexpr int CHUNKS = ATTN_HEAD_DIM / BK;
  __shared__ __align__(16) float os[BM * ATTN_LD];
  __shared__ __align__(16) float ws[2][BN * T::LD];

  const int tx = threadIdx.x % T::COL_THREADS;
  const int ty = threadIdx.x / T::COL_THREADS;
  const int col0 = blockIdx.x * BN;
  const int head = blockIdx.y;
  const int k_begin = head * ATTN_HEAD_DIM;

  float acc[TM][TN];
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      acc[i][j] = 0.0f;
    }
  }

  // Chunk 0 of w: its global loads start before the attention, so they overlap with it.
  float4 w_regs[T::W_LOADS];
  load_w_chunk<T::W_LOADS, T::W_VECS, T::K4, T::THREADS>(w_regs, w, depth, cols, col0, k_begin);
  attention_tile<BM, T::THREADS>(os, args, rows, head);
  store_chunk<T::W_LOADS, T::W_VECS, T::K4, T::LD, T::THREADS>(ws[0], w_regs);
  __syncthreads();

  for (int chunk = 0; chunk < CHUNKS; ++chunk) {
    const int current = chunk & 1;
    const bool has_next = chunk + 1 < CHUNKS;
    if (has_next) {
      const int k_next = k_begin + (chunk + 1) * BK;
      load_w_chunk<T::W_LOADS, T::W_VECS, T::K4, T::THREADS>(w_regs, w, depth, cols, col0, k_next);
    }
    const float* x_buf = os + chunk * BK;
    multiply_chunk<BM, BN, BK, TM, TN>(acc, x_buf, ATTN_LD, ws[current], tx, ty);
    if (has_next) {
      // The other buffer: every thread finished reading it before the last __syncthreads.
      store_chunk<T::W_LOADS, T::W_VECS, T::K4, T::LD, T::THREADS>(ws[1 - current], w_regs);
    }
    __syncthreads();
  }

  // Slice `head` of the output, no bias.
  float* out = y + static_cast<int64_t>(head) * rows * cols;
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = ty + i * T::ROW_THREADS;
    if (row >= rows) {
      continue;
    }
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = col0 + tx + j * T::COL_THREADS;
      if (col >= cols) {
        continue;
      }
      out[static_cast<int64_t>(row) * cols + col] = acc[i][j];
    }
  }
}

// --------------------------------------------------------------------------------------------------
// Variant table (the same names and order as narrow_gemm.VARIANTS)
// --------------------------------------------------------------------------------------------------

using KernelFn = void (*)(const float*, int64_t, const float*, const float*, float*, int, int, int, int, int);

struct VariantInfo {
  std::string name;
  KernelFn kernel;
  int bm;
  int bn;
  int bk;
  int tm;
  int tn;
  int threads;
  int smem_bytes;
  int stages = 0;        // I35: chunks in flight of an async variant (0 for the plain and wide tables)
  int dynamic_smem = 0;  // I35: dynamic shared memory bytes of the launch (0: the kernel uses static shared memory)
};

template <int BM, int BN, int BK, int TM, int TN>
VariantInfo make_variant(const char* name) {
  using T = Tile<BM, BN, BK, TM, TN>;
  static_assert(BM <= MAX_ROWS, "BM must be <= MAX_ROWS");
  static_assert(BM % TM == 0, "TM must divide BM");
  static_assert(BN % TN == 0, "TN must divide BN");
  static_assert(BK % 4 == 0, "BK must be a multiple of 4 (float4 loads)");
  static_assert(T::COL_THREADS >= 8, "8 neighbouring threads must share a row group (shared-memory broadcast)");
  static_assert(T::THREADS <= 1024, "too many threads per CTA");
  static_assert(T::SMEM_BYTES <= STATIC_SMEM_LIMIT, "static shared memory above 48 KB");
  VariantInfo info;
  info.name = name;
  info.kernel = narrow_linear_kernel<BM, BN, BK, TM, TN>;
  info.bm = BM;
  info.bn = BN;
  info.bk = BK;
  info.tm = TM;
  info.tn = TN;
  info.threads = T::THREADS;
  info.smem_bytes = T::SMEM_BYTES;
  return info;
}

const std::vector<VariantInfo>& variants() {
  static const std::vector<VariantInfo> table = {
      //           BM   BN  BK  TM TN
      make_variant<32, 16, 64, 2, 2>("m32_n16_k64_t128"),
      make_variant<32, 32, 32, 2, 4>("m32_n32_k32_t128"),
      make_variant<32, 32, 64, 2, 4>("m32_n32_k64_t128"),
      make_variant<32, 64, 32, 4, 4>("m32_n64_k32_t128"),
      make_variant<32, 64, 32, 2, 4>("m32_n64_k32_t256"),
      make_variant<32, 128, 16, 4, 4>("m32_n128_k16_t256"),
      make_variant<64, 16, 64, 4, 2>("m64_n16_k64_t128"),
      make_variant<64, 32, 32, 4, 4>("m64_n32_k32_t128"),
      make_variant<64, 32, 32, 2, 4>("m64_n32_k32_t256"),
      make_variant<64, 64, 32, 4, 4>("m64_n64_k32_t256"),
      make_variant<64, 64, 16, 4, 8>("m64_n64_k16_t128"),
      make_variant<64, 128, 16, 4, 8>("m64_n128_k16_t256"),
  };
  return table;
}

const VariantInfo& variant_info(int64_t variant) {
  const auto& table = variants();
  TORCH_CHECK(variant >= 0 && variant < static_cast<int64_t>(table.size()),
              "lewm narrow_linear: unknown variant index ", variant);
  return table[variant];
}

bool is_aligned16(const void* pointer) {
  return reinterpret_cast<uintptr_t>(pointer) % 16 == 0;
}

// Checks shared by the entry points: FP32 CUDA tensors, x [M, K] with M <= max_rows (BM for the plain entry points,
// MAX_BLOCKED_ROWS for the row-blocked ones) and a row stride the kernel can read with float4 loads, w [N, K]
// contiguous, K split into S slices of a multiple of BK.
void check_inputs(const torch::Tensor& x, const torch::Tensor& weight, const VariantInfo& info, int64_t splits,
                  int64_t max_rows) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "lewm narrow_linear: x and weight must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32 && weight.scalar_type() == torch::kFloat32,
              "lewm narrow_linear: x and weight must be float32");
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 2, "lewm narrow_linear: x and weight must be 2-D");
  TORCH_CHECK(x.get_device() == weight.get_device(), "lewm narrow_linear: x and weight on different devices");
  const int64_t rows = x.size(0);
  const int64_t depth = x.size(1);
  TORCH_CHECK(weight.size(1) == depth, "lewm narrow_linear: weight has K = ", weight.size(1), ", x has K = ", depth);
  TORCH_CHECK(rows >= 1 && rows <= max_rows, "lewm narrow_linear: variant ", info.name, " needs 1 <= M <= ",
              max_rows, ", got M = ", rows);
  TORCH_CHECK(weight.size(0) >= 1, "lewm narrow_linear: empty weight");
  TORCH_CHECK(depth % 4 == 0, "lewm narrow_linear: K must be a multiple of 4, got ", depth);
  TORCH_CHECK(splits >= 1 && depth % splits == 0, "lewm narrow_linear: ", splits, " slices do not divide K = ", depth);
  const int64_t slice_depth = depth / splits;
  TORCH_CHECK(slice_depth % info.bk == 0, "lewm narrow_linear: variant ", info.name, " needs K / S to be a multiple of ",
              info.bk, ", got ", slice_depth);
  TORCH_CHECK(x.stride(1) == 1, "lewm narrow_linear: x needs a contiguous inner dimension");
  if (rows > 1) {
    TORCH_CHECK(x.stride(0) >= depth && x.stride(0) % 4 == 0,
                "lewm narrow_linear: x row stride must be >= K and a multiple of 4, got ", x.stride(0));
  }
  TORCH_CHECK(is_aligned16(x.data_ptr()), "lewm narrow_linear: x must be 16-byte aligned");
  TORCH_CHECK(weight.is_contiguous(), "lewm narrow_linear: weight must be contiguous");
  TORCH_CHECK(is_aligned16(weight.data_ptr()), "lewm narrow_linear: weight must be 16-byte aligned");
}

// The number of row blocks of BM rows that cover M rows (I30a; 1 when M <= BM).
int64_t row_blocks_for(int64_t rows, const VariantInfo& info) {
  return (rows + info.bm - 1) / info.bm;
}

// Launch on the current stream (so a CUDA graph capture records it). y has room for S x M x N floats.
// row_blocks: grid z (1 for the plain entry points).
void launch(const torch::Tensor& x, const torch::Tensor& weight, const float* bias_ptr, torch::Tensor& y,
            const VariantInfo& info, int64_t splits, int64_t epilogue, int64_t row_blocks) {
  const int rows = static_cast<int>(x.size(0));
  const int depth = static_cast<int>(x.size(1));
  const int cols = static_cast<int>(weight.size(0));
  const int slice_depth = static_cast<int>(depth / splits);
  int64_t x_stride = x.stride(0);
  if (rows == 1) {
    x_stride = depth;  // only row 0 is read
  }
  const dim3 grid(static_cast<unsigned int>((cols + info.bn - 1) / info.bn), static_cast<unsigned int>(splits),
                  static_cast<unsigned int>(row_blocks));
  const dim3 block(static_cast<unsigned int>(info.threads));
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
  if (info.dynamic_smem > STATIC_SMEM_LIMIT) {
    // I35: more than 48 KB of dynamic shared memory needs an opt-in (a host call, not a stream operation).
    C10_CUDA_CHECK(cudaFuncSetAttribute(info.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, info.dynamic_smem));
  }
  // dynamic_smem is 0 for the plain and wide tables (static shared memory).
  info.kernel<<<grid, block, info.dynamic_smem, stream>>>(x.data_ptr<float>(), x_stride, weight.data_ptr<float>(),
                                                          bias_ptr, y.data_ptr<float>(), rows, cols, depth,
                                                          slice_depth, static_cast<int>(epilogue));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The bias pointer of an epilogue (nullptr for EPILOGUE_NONE), after checking the epilogue and the bias.
const float* epilogue_bias(const torch::Tensor& bias, const torch::Tensor& weight, int64_t epilogue) {
  TORCH_CHECK(epilogue == EPILOGUE_NONE || epilogue == EPILOGUE_BIAS || epilogue == EPILOGUE_GELU,
              "lewm narrow_linear: unknown epilogue ", epilogue);
  if (epilogue == EPILOGUE_NONE) {
    return nullptr;
  }
  TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat32 && bias.dim() == 1 &&
                  bias.size(0) == weight.size(0) && bias.is_contiguous(),
              "lewm narrow_linear: epilogue ", epilogue, " needs a contiguous float32 CUDA bias of size N");
  return bias.data_ptr<float>();
}

// y [M, N] = epilogue(x @ weight^T + bias). bias: [N] for epilogues 1 and 2, empty for epilogue 0.
torch::Tensor narrow_linear(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int64_t variant,
                            int64_t epilogue) {
  const VariantInfo& info = variant_info(variant);
  check_inputs(x, weight, info, 1, info.bm);
  const float* bias_ptr = epilogue_bias(bias, weight, epilogue);
  torch::Tensor y = torch::empty({x.size(0), weight.size(0)}, x.options());
  launch(x, weight, bias_ptr, y, info, 1, epilogue, 1);
  return y;
}

// out [S, M, N]: out[s] = x[:, s*k:(s+1)*k] @ weight[:, s*k:(s+1)*k]^T with k = K / S. No bias.
torch::Tensor narrow_linear_partials(torch::Tensor x, torch::Tensor weight, int64_t splits, int64_t variant) {
  const VariantInfo& info = variant_info(variant);
  check_inputs(x, weight, info, splits, info.bm);
  torch::Tensor y = torch::empty({splits, x.size(0), weight.size(0)}, x.options());
  launch(x, weight, nullptr, y, info, splits, EPILOGUE_NONE, 1);
  return y;
}

// I30a: narrow_linear with ceil(M / BM) row blocks (1 <= M <= MAX_BLOCKED_ROWS).
torch::Tensor narrow_linear_blocked(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int64_t variant,
                                    int64_t epilogue) {
  const VariantInfo& info = variant_info(variant);
  check_inputs(x, weight, info, 1, MAX_BLOCKED_ROWS);
  const float* bias_ptr = epilogue_bias(bias, weight, epilogue);
  torch::Tensor y = torch::empty({x.size(0), weight.size(0)}, x.options());
  launch(x, weight, bias_ptr, y, info, 1, epilogue, row_blocks_for(x.size(0), info));
  return y;
}

// I30a: narrow_linear_partials with ceil(M / BM) row blocks (1 <= M <= MAX_BLOCKED_ROWS).
torch::Tensor narrow_linear_partials_blocked(torch::Tensor x, torch::Tensor weight, int64_t splits, int64_t variant) {
  const VariantInfo& info = variant_info(variant);
  check_inputs(x, weight, info, splits, MAX_BLOCKED_ROWS);
  torch::Tensor y = torch::empty({splits, x.size(0), weight.size(0)}, x.options());
  launch(x, weight, nullptr, y, info, splits, EPILOGUE_NONE, row_blocks_for(x.size(0), info));
  return y;
}

// --------------------------------------------------------------------------------------------------
// I31: wide variant table (BM = 128) and its row-blocked entry points
// --------------------------------------------------------------------------------------------------

template <int BM, int BN, int BK, int TM, int TN>
VariantInfo make_wide_variant(const char* name) {
  using T = Tile<BM, BN, BK, TM, TN>;
  static_assert(BM > MAX_ROWS, "a wide variant has BM > MAX_ROWS (the old table covers BM <= MAX_ROWS)");
  static_assert(BM % TM == 0, "TM must divide BM");
  static_assert(BN % TN == 0, "TN must divide BN");
  static_assert(BK % 4 == 0, "BK must be a multiple of 4 (float4 loads)");
  static_assert(T::COL_THREADS >= 8, "8 neighbouring threads must share a row group (shared-memory broadcast)");
  static_assert(T::THREADS <= 1024, "too many threads per CTA");
  static_assert(T::SMEM_BYTES <= STATIC_SMEM_LIMIT, "static shared memory above 48 KB");
  VariantInfo info;
  info.name = name;
  info.kernel = narrow_linear_kernel<BM, BN, BK, TM, TN>;
  info.bm = BM;
  info.bn = BN;
  info.bk = BK;
  info.tm = TM;
  info.tn = TN;
  info.threads = T::THREADS;
  info.smem_bytes = T::SMEM_BYTES;
  return info;
}

const std::vector<VariantInfo>& wide_variants() {
  static const std::vector<VariantInfo> table = {
      //                BM   BN  BK  TM TN
      make_wide_variant<128, 64, 16, 8, 4>("m128_n64_k16_t256"),
      make_wide_variant<128, 32, 32, 8, 2>("m128_n32_k32_t256"),
      make_wide_variant<128, 128, 16, 8, 8>("m128_n128_k16_t256"),
      make_wide_variant<128, 64, 16, 8, 8>("m128_n64_k16_t128"),
  };
  return table;
}

const VariantInfo& wide_variant_info(int64_t variant) {
  const auto& table = wide_variants();
  TORCH_CHECK(variant >= 0 && variant < static_cast<int64_t>(table.size()),
              "lewm narrow_linear_wide: unknown wide variant index ", variant);
  return table[variant];
}

// I31: narrow_linear_blocked with a wide variant (1 <= M <= MAX_BLOCKED_ROWS, ceil(M / BM) row blocks).
torch::Tensor narrow_linear_wide(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int64_t variant,
                                 int64_t epilogue) {
  const VariantInfo& info = wide_variant_info(variant);
  check_inputs(x, weight, info, 1, MAX_BLOCKED_ROWS);
  const float* bias_ptr = epilogue_bias(bias, weight, epilogue);
  torch::Tensor y = torch::empty({x.size(0), weight.size(0)}, x.options());
  launch(x, weight, bias_ptr, y, info, 1, epilogue, row_blocks_for(x.size(0), info));
  return y;
}

// I31: narrow_linear_partials_blocked with a wide variant (1 <= M <= MAX_BLOCKED_ROWS, ceil(M / BM) row blocks).
torch::Tensor narrow_linear_partials_wide(torch::Tensor x, torch::Tensor weight, int64_t splits, int64_t variant) {
  const VariantInfo& info = wide_variant_info(variant);
  check_inputs(x, weight, info, splits, MAX_BLOCKED_ROWS);
  torch::Tensor y = torch::empty({splits, x.size(0), weight.size(0)}, x.options());
  launch(x, weight, nullptr, y, info, splits, EPILOGUE_NONE, row_blocks_for(x.size(0), info));
  return y;
}

// --------------------------------------------------------------------------------------------------
// I29 variant table (the same 12 tile configurations and names as the plain kernel) and entry point
// --------------------------------------------------------------------------------------------------

using AttnKernelFn = void (*)(AttnArgs, const float*, float*, int, int, int);

struct AttnVariantInfo {
  std::string name;
  AttnKernelFn kernel;
  int bm;
  int bn;
  int bk;
  int tm;
  int tn;
  int threads;
  int smem_bytes;
};

template <int BM, int BN, int BK, int TM, int TN>
AttnVariantInfo make_attn_variant(const char* name) {
  using T = Tile<BM, BN, BK, TM, TN>;
  constexpr int SMEM_BYTES = (BM * ATTN_LD + 2 * BN * T::LD) * 4;  // attention tile + two w buffers
  static_assert(BM <= MAX_ROWS, "BM must be <= MAX_ROWS");
  static_assert(BM % TM == 0, "TM must divide BM");
  static_assert(BN % TN == 0, "TN must divide BN");
  static_assert(BK % 4 == 0, "BK must be a multiple of 4 (float4 loads)");
  static_assert(ATTN_HEAD_DIM % BK == 0, "BK must divide the head dimension (one slice = one head)");
  static_assert(T::COL_THREADS >= 8, "8 neighbouring threads must share a row group (shared-memory broadcast)");
  static_assert(T::THREADS <= 1024, "too many threads per CTA");
  static_assert(T::THREADS % 32 == 0, "whole warps (the attention uses full-warp shuffles)");
  static_assert(BM % (T::THREADS / ATTN_LANES) == 0, "every row group must run the same number of attention rows");
  static_assert(SMEM_BYTES <= STATIC_SMEM_LIMIT, "static shared memory above 48 KB");
  AttnVariantInfo info;
  info.name = name;
  info.kernel = narrow_linear_attn_kernel<BM, BN, BK, TM, TN>;
  info.bm = BM;
  info.bn = BN;
  info.bk = BK;
  info.tm = TM;
  info.tn = TN;
  info.threads = T::THREADS;
  info.smem_bytes = SMEM_BYTES;
  return info;
}

const std::vector<AttnVariantInfo>& attn_variants() {
  static const std::vector<AttnVariantInfo> table = {
      //                BM   BN  BK  TM TN
      make_attn_variant<32, 16, 64, 2, 2>("m32_n16_k64_t128"),
      make_attn_variant<32, 32, 32, 2, 4>("m32_n32_k32_t128"),
      make_attn_variant<32, 32, 64, 2, 4>("m32_n32_k64_t128"),
      make_attn_variant<32, 64, 32, 4, 4>("m32_n64_k32_t128"),
      make_attn_variant<32, 64, 32, 2, 4>("m32_n64_k32_t256"),
      make_attn_variant<32, 128, 16, 4, 4>("m32_n128_k16_t256"),
      make_attn_variant<64, 16, 64, 4, 2>("m64_n16_k64_t128"),
      make_attn_variant<64, 32, 32, 4, 4>("m64_n32_k32_t128"),
      make_attn_variant<64, 32, 32, 2, 4>("m64_n32_k32_t256"),
      make_attn_variant<64, 64, 32, 4, 4>("m64_n64_k32_t256"),
      make_attn_variant<64, 64, 16, 4, 8>("m64_n64_k16_t128"),
      make_attn_variant<64, 128, 16, 4, 8>("m64_n128_k16_t256"),
  };
  return table;
}

const AttnVariantInfo& attn_variant_info(int64_t variant) {
  const auto& table = attn_variants();
  TORCH_CHECK(variant >= 0 && variant < static_cast<int64_t>(table.size()),
              "lewm narrow_attn_out_partials: unknown variant index ", variant);
  return table[variant];
}

// A float4 can be read at every (row, head, position) of t: 16-byte aligned data and strides that are multiples of
// 4 floats (strides of size-1 dimensions are never used).
bool float4_readable(const torch::Tensor& t) {
  if (!is_aligned16(t.data_ptr())) {
    return false;
  }
  for (int64_t dim = 0; dim < 3; ++dim) {
    if (t.size(dim) > 1 && t.stride(dim) % 4 != 0) {
      return false;
    }
  }
  return true;
}

// An FP32 CUDA [rows, 16, P, 64] tensor (q: P = 1) with a contiguous head dimension, readable with float4 loads.
void check_attn_tensor(const char* name, const torch::Tensor& t, const torch::Tensor& q) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32, "lewm narrow_attn_out_partials: ", name,
              " must be a float32 CUDA tensor");
  TORCH_CHECK(t.get_device() == q.get_device(), "lewm narrow_attn_out_partials: ", name, " is on another device");
  TORCH_CHECK(t.dim() == 4 && t.size(1) == ATTN_HEADS && t.size(3) == ATTN_HEAD_DIM,
              "lewm narrow_attn_out_partials: ", name, " must be [rows, 16, P, 64], got ", t.sizes());
  TORCH_CHECK(t.stride(3) == 1, "lewm narrow_attn_out_partials: ", name, " needs a contiguous head dimension");
  TORCH_CHECK(float4_readable(t), "lewm narrow_attn_out_partials: ", name,
              " needs 16-byte aligned data and strides that are multiples of 4 floats");
}

// out [16, M, N]: out[h] = attention of head h (key parts k_parts / v_parts, in order) @ weight[:, h*64:(h+1)*64]^T.
// gathered[p] = 1: part p is read at row row_map[m] (or row m when row_map is empty), 0: at row m.
torch::Tensor narrow_attn_out_partials(torch::Tensor q, std::vector<torch::Tensor> k_parts,
                                       std::vector<torch::Tensor> v_parts, std::vector<int64_t> gathered,
                                       torch::Tensor row_map, torch::Tensor weight, int64_t variant) {
  const AttnVariantInfo& info = attn_variant_info(variant);
  check_attn_tensor("q", q, q);
  const int64_t rows = q.size(0);
  TORCH_CHECK(q.size(2) == 1, "lewm narrow_attn_out_partials: one query per row, got q ", q.sizes());
  TORCH_CHECK(rows >= 1 && rows <= info.bm, "lewm narrow_attn_out_partials: variant ", info.name,
              " needs 1 <= M <= ", info.bm, ", got M = ", rows);
  const int64_t parts = static_cast<int64_t>(k_parts.size());
  TORCH_CHECK(parts >= 1 && parts <= ATTN_MAX_KEYS, "lewm narrow_attn_out_partials: 1 to 3 key parts, got ", parts);
  TORCH_CHECK(static_cast<int64_t>(v_parts.size()) == parts && static_cast<int64_t>(gathered.size()) == parts,
              "lewm narrow_attn_out_partials: k_parts, v_parts and gathered need the same length");
  const bool has_map = row_map.numel() > 0;
  if (has_map) {
    TORCH_CHECK(row_map.is_cuda() && row_map.get_device() == q.get_device() &&
                    row_map.scalar_type() == torch::kInt64 && row_map.dim() == 1 && row_map.size(0) == rows &&
                    row_map.is_contiguous(),
                "lewm narrow_attn_out_partials: a_rows must be a contiguous int64 CUDA tensor of M rows");
  }
  TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kFloat32 && weight.dim() == 2,
              "lewm narrow_attn_out_partials: weight must be a 2-D float32 CUDA tensor");
  TORCH_CHECK(weight.get_device() == q.get_device(), "lewm narrow_attn_out_partials: weight is on another device");
  TORCH_CHECK(weight.size(1) == ATTN_DEPTH, "lewm narrow_attn_out_partials: weight must be [N, 1024], got ",
              weight.sizes());
  TORCH_CHECK(weight.size(0) >= 1, "lewm narrow_attn_out_partials: empty weight");
  TORCH_CHECK(weight.is_contiguous() && is_aligned16(weight.data_ptr()),
              "lewm narrow_attn_out_partials: weight must be contiguous and 16-byte aligned");

  AttnArgs args;
  args.q = q.data_ptr<float>();
  args.q_row = q.stride(0);
  args.q_head = q.stride(1);
  args.row_map = nullptr;
  if (has_map) {
    args.row_map = row_map.data_ptr<int64_t>();
  }
  args.keys = 0;
  for (int index = 0; index < ATTN_MAX_KEYS; ++index) {
    args.key[index] = AttnKey{nullptr, nullptr, 0, 0, 0, 0, 0};
  }
  for (int64_t p = 0; p < parts; ++p) {
    const torch::Tensor& k = k_parts[p];
    const torch::Tensor& v = v_parts[p];
    check_attn_tensor("a key part", k, q);
    check_attn_tensor("a value part", v, q);
    TORCH_CHECK(k.sizes() == v.sizes(), "lewm narrow_attn_out_partials: key and value parts differ: ", k.sizes(),
                " vs ", v.sizes());
    const bool is_gathered = gathered[p] != 0;
    if (!is_gathered || !has_map) {
      TORCH_CHECK(k.size(0) == rows, "lewm narrow_attn_out_partials: a part read at row m needs M rows, got ",
                  k.size(0));
    }
    const int64_t positions = k.size(2);
    TORCH_CHECK(positions >= 1 && args.keys + positions <= ATTN_MAX_KEYS,
                "lewm narrow_attn_out_partials: 1 to 3 keys in total");
    for (int64_t t = 0; t < positions; ++t) {
      AttnKey key;
      key.k = k.data_ptr<float>() + t * k.stride(2);
      key.v = v.data_ptr<float>() + t * v.stride(2);
      key.k_row = k.stride(0);
      key.k_head = k.stride(1);
      key.v_row = v.stride(0);
      key.v_head = v.stride(1);
      key.gathered = is_gathered ? 1 : 0;
      args.key[args.keys] = key;
      args.keys += 1;
    }
  }

  const int cols = static_cast<int>(weight.size(0));
  torch::Tensor y = torch::empty({ATTN_HEADS, rows, weight.size(0)}, q.options());
  const dim3 grid(static_cast<unsigned int>((cols + info.bn - 1) / info.bn), static_cast<unsigned int>(ATTN_HEADS));
  const dim3 block(static_cast<unsigned int>(info.threads));
  const c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
  info.kernel<<<grid, block, 0, stream>>>(args, weight.data_ptr<float>(), y.data_ptr<float>(),
                                         static_cast<int>(rows), cols, ATTN_DEPTH);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// --------------------------------------------------------------------------------------------------
// I35: cp.async multi-stage pipelined variants (a separate table, only through the async entry points)
// --------------------------------------------------------------------------------------------------
//
// narrow_linear_kernel stages every chunk global -> registers -> shared memory with two buffers, so the loads of
// chunk c + 1 start only when chunk c is in shared memory. Here the chunks go global -> shared memory directly with
// cp.async.cg (16 bytes, cached in L2 only) into a ring of STAGES buffers: the copies of chunks 0 .. STAGES - 2 are
// issued before the first multiply, and chunk c + STAGES - 1 is issued while chunk c is multiplied. One commit group
// per chunk (an empty group past the last chunk keeps the count uniform), so "cp.async.wait_group STAGES - 2" means
// "this thread's copies of chunk c have landed"; the __syncthreads after it makes every thread's copies visible and
// also guarantees that every thread finished multiplying chunk c - 1, whose buffer the next copy overwrites.
//
// Padding rows (rows >= M) and columns (>= N) are zero-filled by the copy itself (src-size 0: no global read), which
// gives the same shared-memory contents as the register path's explicit zeros. The multiply is multiply_chunk (the
// inner loop of narrow_linear_kernel: same register tiling, same FMA order, k ascending) and the epilogue is the same,
// so every output element is bitwise the result of the twin variant with the same (BM, BN, BK, TM, TN).
//
// The STAGES buffers live in dynamic shared memory (STAGES * (BM + BN) * LD floats); above 48 KB the launch opts in
// with cudaFuncSetAttribute (launch()).

// I35-ASYNC-HELPERS-BEGIN (the block between the two markers is also syntax-checked alone for the GPU)
// Copies 16 bytes global -> shared memory asynchronously; src_bytes = 0 reads nothing and writes 16 zero bytes.
__device__ __forceinline__ void cp_async_16(float* dst, const float* src, int src_bytes) {
  const unsigned int address = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(address), "l"(src), "r"(src_bytes)
               : "memory");
}

// Closes the current group of cp.async copies of this thread.
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

// Waits until at most PENDING of this thread's newest commit groups are still in flight.
template <int PENDING>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(PENDING) : "memory");
}
// I35-ASYNC-HELPERS-END

// cp.async of this thread's float4 values of the x chunk that starts at column k into one stage buffer (rows of LD
// floats). Rows >= M are zero-filled.
template <int LOADS, int VECS, int K4, int LD, int THREADS>
__device__ __forceinline__ void async_x_chunk(float* buffer, const float* __restrict__ x, int64_t x_stride, int rows,
                                              int k) {
  #pragma unroll
  for (int l = 0; l < LOADS; ++l) {
    const int v = threadIdx.x + l * THREADS;
    if (v < VECS) {
      const int row = v / K4;
      const int quad = v % K4;
      const float* src = x;  // a valid address; nothing is read from it for a padding row
      int bytes = 0;
      if (row < rows) {
        src = x + static_cast<int64_t>(row) * x_stride + k + quad * 4;
        bytes = 16;
      }
      cp_async_16(buffer + row * LD + quad * 4, src, bytes);
    }
  }
}

// cp.async of this thread's float4 values of the w chunk of columns col0 .. col0 + BN - 1 into one stage buffer.
// Columns >= N are zero-filled.
template <int LOADS, int VECS, int K4, int LD, int THREADS>
__device__ __forceinline__ void async_w_chunk(float* buffer, const float* __restrict__ w, int depth, int cols, int col0,
                                              int k) {
  #pragma unroll
  for (int l = 0; l < LOADS; ++l) {
    const int v = threadIdx.x + l * THREADS;
    if (v < VECS) {
      const int row = v / K4;
      const int quad = v % K4;
      const int col = col0 + row;
      const float* src = w;  // a valid address; nothing is read from it for a padding column
      int bytes = 0;
      if (col < cols) {
        src = w + static_cast<int64_t>(col) * depth + k + quad * 4;
        bytes = 16;
      }
      cp_async_16(buffer + row * LD + quad * 4, src, bytes);
    }
  }
}

// The same arguments, grid and outputs as narrow_linear_kernel (row blocks on grid z, K slices on grid y).
template <int BM, int BN, int BK, int TM, int TN, int STAGES>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
narrow_linear_async_kernel(const float* __restrict__ x, int64_t x_stride, const float* __restrict__ w,
                           const float* __restrict__ bias, float* __restrict__ y, int rows, int cols, int depth,
                           int slice_depth, int epilogue) {
  using T = Tile<BM, BN, BK, TM, TN>;
  constexpr int X_STAGE = BM * T::LD;  // floats of one x buffer
  constexpr int W_STAGE = BN * T::LD;  // floats of one w buffer
  extern __shared__ __align__(16) float smem[];
  float* xs = smem;                     // STAGES x buffers
  float* ws = smem + STAGES * X_STAGE;  // STAGES w buffers

  const int tx = threadIdx.x % T::COL_THREADS;
  const int ty = threadIdx.x / T::COL_THREADS;
  const int col0 = blockIdx.x * BN;
  const int split = blockIdx.y;
  const int k_begin = split * slice_depth;
  const int chunks = slice_depth / BK;

  // Row block: rows row0 .. row0 + block_rows - 1 (as in narrow_linear_kernel).
  const int row0 = blockIdx.z * BM;
  int block_rows = rows - row0;
  if (block_rows > BM) {
    block_rows = BM;
  }
  const float* x_block = x + static_cast<int64_t>(row0) * x_stride;

  float acc[TM][TN];
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      acc[i][j] = 0.0f;
    }
  }

  // Prologue: chunks 0 .. STAGES - 2 into buffers 0 .. STAGES - 2, one commit group per chunk.
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < chunks) {
      const int k = k_begin + s * BK;
      async_x_chunk<T::X_LOADS, T::X_VECS, T::K4, T::LD, T::THREADS>(xs + s * X_STAGE, x_block, x_stride, block_rows,
                                                                    k);
      async_w_chunk<T::W_LOADS, T::W_VECS, T::K4, T::LD, T::THREADS>(ws + s * W_STAGE, w, depth, cols, col0, k);
    }
    cp_async_commit();
  }

  for (int chunk = 0; chunk < chunks; ++chunk) {
    // This thread's copies of `chunk` have landed (at most STAGES - 2 newer groups are still in flight) ...
    cp_async_wait<STAGES - 2>();
    // ... and every other thread's too; every thread has also finished multiplying chunk - 1.
    __syncthreads();

    // Chunk + STAGES - 1 goes into the buffer of chunk - 1 (free after the barrier above).
    const int next = chunk + STAGES - 1;
    if (next < chunks) {
      const int stage = next % STAGES;
      const int k = k_begin + next * BK;
      async_x_chunk<T::X_LOADS, T::X_VECS, T::K4, T::LD, T::THREADS>(xs + stage * X_STAGE, x_block, x_stride,
                                                                    block_rows, k);
      async_w_chunk<T::W_LOADS, T::W_VECS, T::K4, T::LD, T::THREADS>(ws + stage * W_STAGE, w, depth, cols, col0, k);
    }
    cp_async_commit();

    const int current = chunk % STAGES;
    multiply_chunk<BM, BN, BK, TM, TN>(acc, xs + current * X_STAGE, T::LD, ws + current * W_STAGE, tx, ty);
  }
  cp_async_wait<0>();  // nothing stays in flight (the groups after the last chunk are empty)

  // Epilogue (the same code as narrow_linear_kernel): slice `split`, local row `row` is output row row0 + row.
  float* out = y + static_cast<int64_t>(split) * rows * cols + static_cast<int64_t>(row0) * cols;
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = ty + i * T::ROW_THREADS;
    if (row >= block_rows) {
      continue;
    }
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = col0 + tx + j * T::COL_THREADS;
      if (col >= cols) {
        continue;
      }
      float value = acc[i][j];
      if (epilogue != EPILOGUE_NONE) {
        value = value + bias[col];
      }
      if (epilogue == EPILOGUE_GELU) {
        value = gelu_exact(value);
      }
      out[static_cast<int64_t>(row) * cols + col] = value;
    }
  }
}

template <int BM, int BN, int BK, int TM, int TN, int STAGES>
VariantInfo make_async_variant(const char* name) {
  using T = Tile<BM, BN, BK, TM, TN>;
  constexpr int SMEM_BYTES = STAGES * (BM + BN) * T::LD * 4;  // STAGES buffers of x and w
  static_assert(BM <= MAX_ROWS, "an async variant has the tile of an old variant (BM <= MAX_ROWS)");
  static_assert(BM % TM == 0, "TM must divide BM");
  static_assert(BN % TN == 0, "TN must divide BN");
  static_assert(BK % 4 == 0, "BK must be a multiple of 4 (16-byte copies)");
  static_assert(STAGES >= 2, "at least two buffers");
  static_assert(T::COL_THREADS >= 8, "8 neighbouring threads must share a row group (shared-memory broadcast)");
  static_assert(T::THREADS <= 1024, "too many threads per CTA");
  static_assert(SMEM_BYTES <= ASYNC_SMEM_LIMIT, "dynamic shared memory above the sm_89 limit");
  VariantInfo info;
  info.name = name;
  info.kernel = narrow_linear_async_kernel<BM, BN, BK, TM, TN, STAGES>;
  info.bm = BM;
  info.bn = BN;
  info.bk = BK;
  info.tm = TM;
  info.tn = TN;
  info.threads = T::THREADS;
  info.smem_bytes = SMEM_BYTES;
  info.stages = STAGES;
  info.dynamic_smem = SMEM_BYTES;
  return info;
}

const std::vector<VariantInfo>& async_variants() {
  static const std::vector<VariantInfo> table = {
      //                 BM   BN  BK  TM TN STAGES
      make_async_variant<32, 16, 64, 2, 2, 3>("m32_n16_k64_t128_s3"),
      make_async_variant<32, 16, 64, 2, 2, 4>("m32_n16_k64_t128_s4"),
      make_async_variant<32, 32, 32, 2, 4, 3>("m32_n32_k32_t128_s3"),
      make_async_variant<32, 32, 32, 2, 4, 4>("m32_n32_k32_t128_s4"),
      make_async_variant<32, 32, 64, 2, 4, 3>("m32_n32_k64_t128_s3"),
      make_async_variant<32, 32, 64, 2, 4, 4>("m32_n32_k64_t128_s4"),
      make_async_variant<32, 64, 32, 4, 4, 3>("m32_n64_k32_t128_s3"),
      make_async_variant<32, 64, 32, 4, 4, 4>("m32_n64_k32_t128_s4"),
      make_async_variant<64, 32, 32, 4, 4, 3>("m64_n32_k32_t128_s3"),
      make_async_variant<64, 32, 32, 4, 4, 4>("m64_n32_k32_t128_s4"),
      make_async_variant<64, 64, 32, 4, 4, 3>("m64_n64_k32_t256_s3"),
      make_async_variant<64, 64, 32, 4, 4, 4>("m64_n64_k32_t256_s4"),
      make_async_variant<64, 64, 16, 4, 8, 3>("m64_n64_k16_t128_s3"),
      make_async_variant<64, 64, 16, 4, 8, 4>("m64_n64_k16_t128_s4"),
  };
  return table;
}

const VariantInfo& async_variant_info(int64_t variant) {
  const auto& table = async_variants();
  TORCH_CHECK(variant >= 0 && variant < static_cast<int64_t>(table.size()),
              "lewm narrow_linear_async: unknown async variant index ", variant);
  return table[variant];
}

// I35: narrow_linear_blocked with an async variant (1 <= M <= MAX_BLOCKED_ROWS, ceil(M / BM) row blocks).
torch::Tensor narrow_linear_async(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int64_t variant,
                                  int64_t epilogue) {
  const VariantInfo& info = async_variant_info(variant);
  check_inputs(x, weight, info, 1, MAX_BLOCKED_ROWS);
  const float* bias_ptr = epilogue_bias(bias, weight, epilogue);
  torch::Tensor y = torch::empty({x.size(0), weight.size(0)}, x.options());
  launch(x, weight, bias_ptr, y, info, 1, epilogue, row_blocks_for(x.size(0), info));
  return y;
}

// I35: narrow_linear_partials_blocked with an async variant (1 <= M <= MAX_BLOCKED_ROWS, ceil(M / BM) row blocks).
torch::Tensor narrow_linear_partials_async(torch::Tensor x, torch::Tensor weight, int64_t splits, int64_t variant) {
  const VariantInfo& info = async_variant_info(variant);
  check_inputs(x, weight, info, splits, MAX_BLOCKED_ROWS);
  torch::Tensor y = torch::empty({splits, x.size(0), weight.size(0)}, x.options());
  launch(x, weight, nullptr, y, info, splits, EPILOGUE_NONE, row_blocks_for(x.size(0), info));
  return y;
}

// --------------------------------------------------------------------------------------------------
// I36: deeper cp.async pipelines (a separate table, only through the deep entry points)
// --------------------------------------------------------------------------------------------------
//
// narrow_linear_async_kernel with STAGES = 5 or 6 (STAGES - 1 chunks in flight); everything else is the same, so a
// deep variant returns the same bits as its plain twin. Only the tiles used at M = 30 / 60 get deep variants.
// m64_n64_k32_t256 has STAGES 5 only: 6 stages would need 108 KB of shared memory, above ASYNC_SMEM_LIMIT.

// make_async_variant with STAGES 5 or 6 (the async table has 3 and 4).
template <int BM, int BN, int BK, int TM, int TN, int STAGES>
VariantInfo make_deep_variant(const char* name) {
  static_assert(STAGES == 5 || STAGES == 6, "the deep table holds STAGES 5 and 6");
  return make_async_variant<BM, BN, BK, TM, TN, STAGES>(name);
}

const std::vector<VariantInfo>& deep_variants() {
  static const std::vector<VariantInfo> table = {
      //                BM  BN  BK  TM TN STAGES
      make_deep_variant<32, 16, 64, 2, 2, 5>("m32_n16_k64_t128_s5"),
      make_deep_variant<32, 16, 64, 2, 2, 6>("m32_n16_k64_t128_s6"),
      make_deep_variant<32, 32, 32, 2, 4, 5>("m32_n32_k32_t128_s5"),
      make_deep_variant<32, 32, 32, 2, 4, 6>("m32_n32_k32_t128_s6"),
      make_deep_variant<32, 64, 32, 4, 4, 5>("m32_n64_k32_t128_s5"),
      make_deep_variant<32, 64, 32, 4, 4, 6>("m32_n64_k32_t128_s6"),
      make_deep_variant<64, 64, 32, 4, 4, 5>("m64_n64_k32_t256_s5"),
  };
  return table;
}

const VariantInfo& deep_variant_info(int64_t variant) {
  const auto& table = deep_variants();
  TORCH_CHECK(variant >= 0 && variant < static_cast<int64_t>(table.size()),
              "lewm narrow_linear_deep: unknown deep variant index ", variant);
  return table[variant];
}

// I36: narrow_linear_async with a deep variant (1 <= M <= MAX_BLOCKED_ROWS, ceil(M / BM) row blocks).
torch::Tensor narrow_linear_deep(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int64_t variant,
                                 int64_t epilogue) {
  const VariantInfo& deep = deep_variant_info(variant);
  check_inputs(x, weight, deep, 1, MAX_BLOCKED_ROWS);
  const float* bias_ptr = epilogue_bias(bias, weight, epilogue);
  torch::Tensor y = torch::empty({x.size(0), weight.size(0)}, x.options());
  launch(x, weight, bias_ptr, y, deep, 1, epilogue, row_blocks_for(x.size(0), deep));
  return y;
}

// I36: narrow_linear_partials_async with a deep variant (1 <= M <= MAX_BLOCKED_ROWS, ceil(M / BM) row blocks).
torch::Tensor narrow_linear_partials_deep(torch::Tensor x, torch::Tensor weight, int64_t splits, int64_t variant) {
  const VariantInfo& deep = deep_variant_info(variant);
  check_inputs(x, weight, deep, splits, MAX_BLOCKED_ROWS);
  torch::Tensor y = torch::empty({splits, x.size(0), weight.size(0)}, x.options());
  launch(x, weight, nullptr, y, deep, splits, EPILOGUE_NONE, row_blocks_for(x.size(0), deep));
  return y;
}

// --------------------------------------------------------------------------------------------------
// I40: new epilogues (BatchNorm1d eval + exact GELU, bias + SiLU) and the fused action embedding
// --------------------------------------------------------------------------------------------------
//
// The "ep" table: the async table's 14 tiles, in the same order, in narrow_linear_ep_kernel with two extra
// epilogues. The main loop is the async kernel's (no K slices), so acc + bias is bitwise the bias epilogue of the
// async variant with the same index. Used only by the entry point "linear_ep".
//
//   EPILOGUE_BN_GELU (pred_proj's Linear -> BatchNorm1d (eval) -> GELU):
//       v = acc + bias[n]
//       v = ((v - mean[n]) * (1 / sqrt(var[n] + eps))) * bn_weight[n] + bn_bias[n]   (the last * and + as one FMA)
//       out = exact erf GELU of v (gelu_exact)
//     This is torch's eval batch norm in its own order (the decomposition native_batch_norm_helper:
//     invstd = 1 / sqrt(running_var + eps); out = (x - mean) * invstd * weight + bias; the CUDA kernel
//     batch_norm_elementwise does the same), with IEEE sqrt and division (no fast-math).
//   EPILOGUE_SILU (a Linear followed by SiLU):
//       v = acc + bias[n];  out = v * (1 / (1 + exp(-v)))   (torch's silu decomposition x * sigmoid(x); IEEE expf
//       and division)
//
// "bn_gelu" is the same BatchNorm + GELU as a standalone pointwise kernel. The tuner times the unfused path as GEMM +
// this kernel, and the tests use it as a reference.
//
// "action_embed" fuses the action encoder's first half (vendor Embedder): Conv1d (kernel 1, [C, I, 1]) + its bias,
// Linear [H, C] + bias, SiLU, on rows [U, I]. One CTA per row: t[c] = sum_i fmaf(w_conv[c, i], x[i]) (i ascending,
// from 0) + b_conv[c]; out[n] = silu(sum_c fmaf(t[c], w[n, c]) (c ascending, from 0) + b[n]). Four kernels of the round
// (cuDNN conv, bias add, Linear, SiLU) become one; only the order of the two short dot products may differ.

constexpr int EPILOGUE_BN_GELU = 3;
constexpr int EPILOGUE_SILU = 4;
constexpr int ACTION_MAX_DIM = 16;     // largest I and C of action_embed (the model has I = C = 10)
constexpr int ACTION_THREADS = 256;
constexpr int POINTWISE_THREADS = 256;

// The per-column parameters of the ep epilogues (nullptr when an epilogue does not read them).
struct EpParams {
  const float* bias;
  const float* mean;
  const float* var;
  const float* bn_weight;
  const float* bn_bias;
  float eps;
};

__device__ __forceinline__ float batch_norm_eval(float v, float mean, float var, float weight, float bias, float eps) {
  const float centered = v - mean;
  const float invstd = 1.0f / sqrtf(var + eps);
  const float normed = centered * invstd;
  return fmaf(normed, weight, bias);
}

__device__ __forceinline__ float silu_exact(float v) {
  const float denominator = 1.0f + expf(-v);
  const float sigmoid = 1.0f / denominator;
  return v * sigmoid;
}

// The same grid as narrow_linear_async_kernel with one K slice (grid y = 1); row blocks on grid z.
template <int BM, int BN, int BK, int TM, int TN, int STAGES>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
narrow_linear_ep_kernel(const float* __restrict__ x, int64_t x_stride, const float* __restrict__ w,
                        const EpParams params, float* __restrict__ y, int rows, int cols, int depth, int epilogue) {
  using T = Tile<BM, BN, BK, TM, TN>;
  constexpr int X_STAGE = BM * T::LD;  // floats of one x buffer
  constexpr int W_STAGE = BN * T::LD;  // floats of one w buffer
  extern __shared__ __align__(16) float smem[];
  float* xs = smem;                     // STAGES x buffers
  float* ws = smem + STAGES * X_STAGE;  // STAGES w buffers

  const int tx = threadIdx.x % T::COL_THREADS;
  const int ty = threadIdx.x / T::COL_THREADS;
  const int col0 = blockIdx.x * BN;
  const int chunks = depth / BK;

  const int row0 = blockIdx.z * BM;
  int block_rows = rows - row0;
  if (block_rows > BM) {
    block_rows = BM;
  }
  const float* x_block = x + static_cast<int64_t>(row0) * x_stride;

  float acc[TM][TN];
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      acc[i][j] = 0.0f;
    }
  }

  // Prologue: chunks 0 .. STAGES - 2, one commit group per chunk (as narrow_linear_async_kernel).
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < chunks) {
      const int k = s * BK;
      async_x_chunk<T::X_LOADS, T::X_VECS, T::K4, T::LD, T::THREADS>(xs + s * X_STAGE, x_block, x_stride, block_rows,
                                                                    k);
      async_w_chunk<T::W_LOADS, T::W_VECS, T::K4, T::LD, T::THREADS>(ws + s * W_STAGE, w, depth, cols, col0, k);
    }
    cp_async_commit();
  }

  for (int chunk = 0; chunk < chunks; ++chunk) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();

    const int next = chunk + STAGES - 1;
    if (next < chunks) {
      const int stage = next % STAGES;
      const int k = next * BK;
      async_x_chunk<T::X_LOADS, T::X_VECS, T::K4, T::LD, T::THREADS>(xs + stage * X_STAGE, x_block, x_stride,
                                                                    block_rows, k);
      async_w_chunk<T::W_LOADS, T::W_VECS, T::K4, T::LD, T::THREADS>(ws + stage * W_STAGE, w, depth, cols, col0, k);
    }
    cp_async_commit();

    const int current = chunk % STAGES;
    multiply_chunk<BM, BN, BK, TM, TN>(acc, xs + current * X_STAGE, T::LD, ws + current * W_STAGE, tx, ty);
  }
  cp_async_wait<0>();

  // Epilogue: local row `row` is output row row0 + row.
  float* out = y + static_cast<int64_t>(row0) * cols;
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = ty + i * T::ROW_THREADS;
    if (row >= block_rows) {
      continue;
    }
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = tx + j * T::COL_THREADS + col0;
      if (col >= cols) {
        continue;
      }
      float value = acc[i][j];
      value = value + params.bias[col];
      if (epilogue == EPILOGUE_BN_GELU) {
        value = batch_norm_eval(value, params.mean[col], params.var[col], params.bn_weight[col], params.bn_bias[col],
                                params.eps);
        value = gelu_exact(value);
      } else {
        value = silu_exact(value);
      }
      out[static_cast<int64_t>(row) * cols + col] = value;
    }
  }
}

using EpKernelFn = void (*)(const float*, int64_t, const float*, const EpParams, float*, int, int, int, int);

struct EpVariantInfo {
  std::string name;
  EpKernelFn kernel;
  int bm;
  int bn;
  int bk;
  int tm;
  int tn;
  int stages;
  int threads;
  int smem_bytes;
};

template <int BM, int BN, int BK, int TM, int TN, int STAGES>
EpVariantInfo make_ep_variant(const char* name) {
  using T = Tile<BM, BN, BK, TM, TN>;
  constexpr int SMEM_BYTES = STAGES * (BM + BN) * T::LD * 4;  // as make_async_variant
  static_assert(BM <= MAX_ROWS, "an ep variant has the tile of an old variant (BM <= MAX_ROWS)");
  static_assert(BM % TM == 0, "TM must divide BM");
  static_assert(BN % TN == 0, "TN must divide BN");
  static_assert(BK % 4 == 0, "BK must be a multiple of 4 (16-byte copies)");
  static_assert(STAGES >= 2, "at least two buffers");
  static_assert(T::COL_THREADS >= 8, "8 neighbouring threads must share a row group (shared-memory broadcast)");
  static_assert(T::THREADS <= 1024, "too many threads per CTA");
  static_assert(SMEM_BYTES <= ASYNC_SMEM_LIMIT, "dynamic shared memory above the sm_89 limit");
  EpVariantInfo info;
  info.name = name;
  info.kernel = narrow_linear_ep_kernel<BM, BN, BK, TM, TN, STAGES>;
  info.bm = BM;
  info.bn = BN;
  info.bk = BK;
  info.tm = TM;
  info.tn = TN;
  info.stages = STAGES;
  info.threads = T::THREADS;
  info.smem_bytes = SMEM_BYTES;
  return info;
}

// The same tiles, STAGES and order as async_variants() (index i = async variant i's tile).
const std::vector<EpVariantInfo>& ep_variants() {
  static const std::vector<EpVariantInfo> table = {
      //              BM   BN  BK  TM TN STAGES
      make_ep_variant<32, 16, 64, 2, 2, 3>("m32_n16_k64_t128_s3"),
      make_ep_variant<32, 16, 64, 2, 2, 4>("m32_n16_k64_t128_s4"),
      make_ep_variant<32, 32, 32, 2, 4, 3>("m32_n32_k32_t128_s3"),
      make_ep_variant<32, 32, 32, 2, 4, 4>("m32_n32_k32_t128_s4"),
      make_ep_variant<32, 32, 64, 2, 4, 3>("m32_n32_k64_t128_s3"),
      make_ep_variant<32, 32, 64, 2, 4, 4>("m32_n32_k64_t128_s4"),
      make_ep_variant<32, 64, 32, 4, 4, 3>("m32_n64_k32_t128_s3"),
      make_ep_variant<32, 64, 32, 4, 4, 4>("m32_n64_k32_t128_s4"),
      make_ep_variant<64, 32, 32, 4, 4, 3>("m64_n32_k32_t128_s3"),
      make_ep_variant<64, 32, 32, 4, 4, 4>("m64_n32_k32_t128_s4"),
      make_ep_variant<64, 64, 32, 4, 4, 3>("m64_n64_k32_t256_s3"),
      make_ep_variant<64, 64, 32, 4, 4, 4>("m64_n64_k32_t256_s4"),
      make_ep_variant<64, 64, 16, 4, 8, 3>("m64_n64_k16_t128_s3"),
      make_ep_variant<64, 64, 16, 4, 8, 4>("m64_n64_k16_t128_s4"),
  };
  return table;
}

const EpVariantInfo& ep_variant_info(int64_t variant) {
  const auto& table = ep_variants();
  TORCH_CHECK(variant >= 0 && variant < static_cast<int64_t>(table.size()),
              "lewm narrow_linear_ep: unknown ep variant index ", variant);
  return table[variant];
}

// A contiguous float32 CUDA vector of `size` values on x's device (a per-column parameter).
void check_column_vector(const torch::Tensor& t, const char* name, int64_t size, const torch::Tensor& x) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32 && t.dim() == 1 && t.size(0) == size &&
                  t.is_contiguous() && t.get_device() == x.get_device(),
              "lewm narrow_linear_ep: ", name, " must be a contiguous float32 CUDA vector of size ", size);
}

// y [M, N] = epilogue(x @ weight^T + bias) with an ep variant: EPILOGUE_BN_GELU (mean, var, bn_weight, bn_bias of
// size N, eps) or EPILOGUE_SILU (the BatchNorm tensors are empty and not read). 1 <= M <= MAX_BLOCKED_ROWS.
torch::Tensor narrow_linear_ep(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, torch::Tensor mean,
                               torch::Tensor var, torch::Tensor bn_weight, torch::Tensor bn_bias, double eps,
                               int64_t variant, int64_t epilogue) {
  const EpVariantInfo& ep = ep_variant_info(variant);
  TORCH_CHECK(epilogue == EPILOGUE_BN_GELU || epilogue == EPILOGUE_SILU, "lewm narrow_linear_ep: unknown epilogue ",
              epilogue);
  // check_inputs takes a VariantInfo: the same tile sizes (only bk and the name are read).
  VariantInfo tile;
  tile.name = ep.name;
  tile.bm = ep.bm;
  tile.bn = ep.bn;
  tile.bk = ep.bk;
  tile.tm = ep.tm;
  tile.tn = ep.tn;
  tile.threads = ep.threads;
  tile.smem_bytes = ep.smem_bytes;
  check_inputs(x, weight, tile, 1, MAX_BLOCKED_ROWS);
  const int64_t cols64 = weight.size(0);
  check_column_vector(bias, "bias", cols64, x);
  EpParams params;
  params.bias = bias.data_ptr<float>();
  params.mean = nullptr;
  params.var = nullptr;
  params.bn_weight = nullptr;
  params.bn_bias = nullptr;
  params.eps = static_cast<float>(eps);
  if (epilogue == EPILOGUE_BN_GELU) {
    check_column_vector(mean, "mean", cols64, x);
    check_column_vector(var, "var", cols64, x);
    check_column_vector(bn_weight, "bn_weight", cols64, x);
    check_column_vector(bn_bias, "bn_bias", cols64, x);
    params.mean = mean.data_ptr<float>();
    params.var = var.data_ptr<float>();
    params.bn_weight = bn_weight.data_ptr<float>();
    params.bn_bias = bn_bias.data_ptr<float>();
  }
  torch::Tensor y = torch::empty({x.size(0), cols64}, x.options());
  const int rows = static_cast<int>(x.size(0));
  const int depth = static_cast<int>(x.size(1));
  const int cols = static_cast<int>(cols64);
  int64_t x_stride = x.stride(0);
  if (rows == 1) {
    x_stride = depth;  // only row 0 is read
  }
  const int64_t row_blocks = (x.size(0) + ep.bm - 1) / ep.bm;
  const dim3 grid(static_cast<unsigned int>((cols + ep.bn - 1) / ep.bn), 1u, static_cast<unsigned int>(row_blocks));
  const dim3 block(static_cast<unsigned int>(ep.threads));
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
  if (ep.smem_bytes > STATIC_SMEM_LIMIT) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(ep.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ep.smem_bytes));
  }
  ep.kernel<<<grid, block, ep.smem_bytes, stream>>>(x.data_ptr<float>(), x_stride, weight.data_ptr<float>(), params,
                                                    y.data_ptr<float>(), rows, cols, depth,
                                                    static_cast<int>(epilogue));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// out [M, N] = GELU(BatchNorm_eval(h)) per element (column n = element % N), h contiguous [M, N].
__global__ void bn_gelu_kernel(const float* __restrict__ h, const EpParams params, float* __restrict__ out,
                               int64_t total, int cols) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  const int col = static_cast<int>(index % cols);
  float value = batch_norm_eval(h[index], params.mean[col], params.var[col], params.bn_weight[col],
                                params.bn_bias[col], params.eps);
  value = gelu_exact(value);
  out[index] = value;
}

torch::Tensor bn_gelu(torch::Tensor h, torch::Tensor mean, torch::Tensor var, torch::Tensor bn_weight,
                      torch::Tensor bn_bias, double eps) {
  TORCH_CHECK(h.is_cuda() && h.scalar_type() == torch::kFloat32 && h.dim() == 2 && h.is_contiguous(),
              "lewm bn_gelu: h must be a contiguous 2-D float32 CUDA tensor");
  const int64_t cols64 = h.size(1);
  check_column_vector(mean, "mean", cols64, h);
  check_column_vector(var, "var", cols64, h);
  check_column_vector(bn_weight, "bn_weight", cols64, h);
  check_column_vector(bn_bias, "bn_bias", cols64, h);
  EpParams params;
  params.bias = nullptr;
  params.mean = mean.data_ptr<float>();
  params.var = var.data_ptr<float>();
  params.bn_weight = bn_weight.data_ptr<float>();
  params.bn_bias = bn_bias.data_ptr<float>();
  params.eps = static_cast<float>(eps);
  torch::Tensor out = torch::empty_like(h);
  const int64_t total = h.numel();
  if (total == 0) {
    return out;
  }
  const int64_t blocks = (total + POINTWISE_THREADS - 1) / POINTWISE_THREADS;
  const c10::cuda::CUDAGuard guard(h.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(h.get_device()).stream();
  bn_gelu_kernel<<<static_cast<unsigned int>(blocks), POINTWISE_THREADS, 0, stream>>>(
      h.data_ptr<float>(), params, out.data_ptr<float>(), total, static_cast<int>(cols64));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// One CTA per row: x [U, I], conv_w [C, I] (the Conv1d weight [C, I, 1] viewed as 2-D), conv_b [C], w [H, C], b [H].
__global__ void __launch_bounds__(ACTION_THREADS)
action_embed_kernel(const float* __restrict__ x, const float* __restrict__ conv_w, const float* __restrict__ conv_b,
                    const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ y, int in_dim,
                    int mid_dim, int cols) {
  __shared__ float smoothed[ACTION_MAX_DIM];
  const int64_t row = blockIdx.x;
  const float* x_row = x + row * in_dim;
  if (threadIdx.x < mid_dim) {
    const int c = threadIdx.x;
    float acc = 0.0f;
    for (int i = 0; i < in_dim; ++i) {
      acc = fmaf(conv_w[c * in_dim + i], x_row[i], acc);
    }
    smoothed[c] = acc + conv_b[c];
  }
  __syncthreads();
  float* y_row = y + row * cols;
  for (int n = threadIdx.x; n < cols; n += blockDim.x) {
    const float* w_row = w + static_cast<int64_t>(n) * mid_dim;
    float acc = 0.0f;
    for (int c = 0; c < mid_dim; ++c) {
      acc = fmaf(smoothed[c], w_row[c], acc);
    }
    const float value = acc + b[n];
    y_row[n] = silu_exact(value);
  }
}

void check_contiguous_float(const torch::Tensor& t, const char* name, int64_t dims, const torch::Tensor& x) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32 && t.dim() == dims && t.is_contiguous() &&
                  t.get_device() == x.get_device(),
              "lewm action_embed: ", name, " must be a contiguous ", dims, "-D float32 CUDA tensor");
}

// y [U, H] = silu(Linear(Conv1d_k1(x))) for x [U, I]; conv_w [C, I], conv_b [C], w [H, C], b [H].
torch::Tensor action_embed(torch::Tensor x, torch::Tensor conv_w, torch::Tensor conv_b, torch::Tensor w,
                           torch::Tensor b) {
  check_contiguous_float(x, "x", 2, x);
  check_contiguous_float(conv_w, "conv_w", 2, x);
  check_contiguous_float(conv_b, "conv_b", 1, x);
  check_contiguous_float(w, "w", 2, x);
  check_contiguous_float(b, "b", 1, x);
  const int64_t rows = x.size(0);
  const int64_t in_dim = x.size(1);
  const int64_t mid_dim = conv_w.size(0);
  const int64_t cols = w.size(0);
  TORCH_CHECK(in_dim >= 1 && in_dim <= ACTION_MAX_DIM && mid_dim >= 1 && mid_dim <= ACTION_MAX_DIM,
              "lewm action_embed: I and C must be in 1 .. ", ACTION_MAX_DIM);
  TORCH_CHECK(conv_w.size(1) == in_dim && conv_b.size(0) == mid_dim && w.size(1) == mid_dim && b.size(0) == cols,
              "lewm action_embed: inconsistent shapes");
  torch::Tensor y = torch::empty({rows, cols}, x.options());
  if (rows == 0) {
    return y;
  }
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
  action_embed_kernel<<<static_cast<unsigned int>(rows), ACTION_THREADS, 0, stream>>>(
      x.data_ptr<float>(), conv_w.data_ptr<float>(), conv_b.data_ptr<float>(), w.data_ptr<float>(),
      b.data_ptr<float>(), y.data_ptr<float>(), static_cast<int>(in_dim), static_cast<int>(mid_dim),
      static_cast<int>(cols));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// --------------------------------------------------------------------------------------------------
// I59: a wave-balanced 192 x 64 tile (a separate table, only through the w192 entry point)
// --------------------------------------------------------------------------------------------------
//
// For the depth-3 QKV (M = 180, N = 3072, K = 192) a 128 x 64 tile gives 72 CTAs on 58 SMs, so the busiest SM
// computes 2 CTAs = 16,384 outputs. A 192 x 64 tile covers all 180 rows in one row block: 48 CTAs, one per SM,
// 12,288 outputs each, and every weight strip is read once.
//
// 8 x 8 outputs per thread: 24 row threads x 8 column threads = 192 threads (6 warps). The kernels are the existing
// templates, so a w192 variant returns the same bits as any direct narrow kernel.
//
// Loads: with 192 threads the w chunk (128 or 256 float4 values) does not split evenly. The load helpers already
// run ceil(VECS / THREADS) slots per thread and skip slots past the chunk, so no extra code path is needed.
//
// Shared memory: the register-staged kernel uses two static buffers (24,576 B at BK = 8, 40,960 B at BK = 16);
// BK = 24 or 32 would exceed the 48 KB static limit. The cp.async kernel uses 3 or 4 dynamic buffers (up to 81,920 B;
// launch() opts in above 48 KB). The 8 column threads of a warp read w rows at a stride of BK + 4 floats (12 or 20),
// so their float4 reads fall on 8 different groups of 4 banks.

constexpr int W192_ROWS = 192;  // BM of every w192 variant (one row block covers M <= 192)

// A w192 variant of the register-staged kernel (narrow_linear_kernel; two static buffers).
template <int BM, int BN, int BK, int TM, int TN>
VariantInfo make_w192_variant(const char* name) {
  using T = Tile<BM, BN, BK, TM, TN>;
  static_assert(BM == W192_ROWS, "a w192 variant has BM = W192_ROWS");
  static_assert(BM % TM == 0, "TM must divide BM");
  static_assert(BN % TN == 0, "TN must divide BN");
  static_assert(BK % 4 == 0, "BK must be a multiple of 4 (float4 loads)");
  static_assert(T::COL_THREADS >= 8, "8 neighbouring threads must share a row group (shared-memory broadcast)");
  static_assert(T::THREADS % 32 == 0, "whole warps");
  static_assert(T::THREADS <= 1024, "too many threads per CTA");
  static_assert(T::SMEM_BYTES <= STATIC_SMEM_LIMIT, "static shared memory above 48 KB");
  VariantInfo info;
  info.name = name;
  info.kernel = narrow_linear_kernel<BM, BN, BK, TM, TN>;
  info.bm = BM;
  info.bn = BN;
  info.bk = BK;
  info.tm = TM;
  info.tn = TN;
  info.threads = T::THREADS;
  info.smem_bytes = T::SMEM_BYTES;
  info.stages = 0;
  info.dynamic_smem = 0;
  return info;
}

// A w192 variant of the cp.async kernel (narrow_linear_async_kernel; STAGES buffers in dynamic shared memory).
template <int BM, int BN, int BK, int TM, int TN, int STAGES>
VariantInfo make_w192_async_variant(const char* name) {
  using T = Tile<BM, BN, BK, TM, TN>;
  constexpr int SMEM_BYTES = STAGES * (BM + BN) * T::LD * 4;  // STAGES buffers of x and w
  static_assert(BM == W192_ROWS, "a w192 variant has BM = W192_ROWS");
  static_assert(BM % TM == 0, "TM must divide BM");
  static_assert(BN % TN == 0, "TN must divide BN");
  static_assert(BK % 4 == 0, "BK must be a multiple of 4 (16-byte copies)");
  static_assert(STAGES >= 2, "at least two buffers");
  static_assert(T::COL_THREADS >= 8, "8 neighbouring threads must share a row group (shared-memory broadcast)");
  static_assert(T::THREADS % 32 == 0, "whole warps");
  static_assert(T::THREADS <= 1024, "too many threads per CTA");
  static_assert(SMEM_BYTES <= ASYNC_SMEM_LIMIT, "dynamic shared memory above the sm_89 limit");
  VariantInfo info;
  info.name = name;
  info.kernel = narrow_linear_async_kernel<BM, BN, BK, TM, TN, STAGES>;
  info.bm = BM;
  info.bn = BN;
  info.bk = BK;
  info.tm = TM;
  info.tn = TN;
  info.threads = T::THREADS;
  info.smem_bytes = SMEM_BYTES;
  info.stages = STAGES;
  info.dynamic_smem = SMEM_BYTES;
  return info;
}

const std::vector<VariantInfo>& w192_variants() {
  static const std::vector<VariantInfo> table = {
      //                BM   BN  BK  TM TN
      make_w192_variant<192, 64, 8, 8, 8>("m192_n64_k8_t192"),
      make_w192_variant<192, 64, 16, 8, 8>("m192_n64_k16_t192"),
      //                      BM   BN  BK  TM TN STAGES
      make_w192_async_variant<192, 64, 8, 8, 8, 3>("m192_n64_k8_t192_s3"),
      make_w192_async_variant<192, 64, 8, 8, 8, 4>("m192_n64_k8_t192_s4"),
      make_w192_async_variant<192, 64, 16, 8, 8, 3>("m192_n64_k16_t192_s3"),
      make_w192_async_variant<192, 64, 16, 8, 8, 4>("m192_n64_k16_t192_s4"),
  };
  return table;
}

const VariantInfo& w192_variant_info(int64_t variant) {
  const auto& table = w192_variants();
  TORCH_CHECK(variant >= 0 && variant < static_cast<int64_t>(table.size()),
              "lewm narrow_linear_w192: unknown w192 variant index ", variant);
  return table[variant];
}

// I59: y [M, N] = epilogue(x @ weight^T + bias) with a w192 variant (1 <= M <= MAX_BLOCKED_ROWS, ceil(M / 192) row
// blocks; one row block for the depth-3 M = 180 sites).
torch::Tensor narrow_linear_w192(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int64_t variant,
                                 int64_t epilogue) {
  const VariantInfo& w192 = w192_variant_info(variant);
  check_inputs(x, weight, w192, 1, MAX_BLOCKED_ROWS);
  const float* bias_ptr = epilogue_bias(bias, weight, epilogue);
  torch::Tensor y = torch::empty({x.size(0), weight.size(0)}, x.options());
  launch(x, weight, bias_ptr, y, w192, 1, epilogue, row_blocks_for(x.size(0), w192));
  return y;
}


}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("linear", &narrow_linear,
        "y [M, N] = epilogue(x [M, K] @ w [N, K]^T + bias): (x, weight, bias or empty, variant index, epilogue)");
  m.def("partials", &narrow_linear_partials,
        "[S, M, N] K-slice partial products, no bias: (x, weight, splits, variant index)");
  std::vector<std::string> names;
  std::vector<std::vector<int64_t>> shapes;
  for (const VariantInfo& info : variants()) {
    names.push_back(info.name);
    shapes.push_back({info.bm, info.bn, info.bk, info.tm, info.tn, info.threads, info.smem_bytes});
  }
  m.attr("variant_names") = names;
  m.attr("variant_shapes") = shapes;
  m.attr("max_rows") = MAX_ROWS;
  m.attr("compute") = "FP32 FMA (CUDA cores)";
  // I30a
  m.def("linear_blocked", &narrow_linear_blocked,
        "linear with ceil(M / BM) row blocks, 1 <= M <= max_blocked_rows: (x, weight, bias or empty, variant, "
        "epilogue)");
  m.def("partials_blocked", &narrow_linear_partials_blocked,
        "partials with ceil(M / BM) row blocks, 1 <= M <= max_blocked_rows: (x, weight, splits, variant)");
  m.attr("max_blocked_rows") = MAX_BLOCKED_ROWS;
  // I31
  m.def("linear_wide", &narrow_linear_wide,
        "linear_blocked with a wide variant (BM = 128), 1 <= M <= max_blocked_rows: (x, weight, bias or empty, wide "
        "variant index, epilogue)");
  m.def("partials_wide", &narrow_linear_partials_wide,
        "partials_blocked with a wide variant (BM = 128), 1 <= M <= max_blocked_rows: (x, weight, splits, wide "
        "variant index)");
  std::vector<std::string> wide_names;
  std::vector<std::vector<int64_t>> wide_shapes;
  for (const VariantInfo& info : wide_variants()) {
    wide_names.push_back(info.name);
    wide_shapes.push_back({info.bm, info.bn, info.bk, info.tm, info.tn, info.threads, info.smem_bytes});
  }
  m.attr("wide_variant_names") = wide_names;
  m.attr("wide_variant_shapes") = wide_shapes;
  // I29
  m.def("attn_out_partials", &narrow_attn_out_partials,
        "[16, M, N] single-query attention (head h) @ w[:, h*64:(h+1)*64]^T: (q, k_parts, v_parts, gathered, "
        "row_map or empty, weight, variant index)");
  std::vector<std::string> attn_names;
  std::vector<std::vector<int64_t>> attn_shapes;
  for (const AttnVariantInfo& info : attn_variants()) {
    attn_names.push_back(info.name);
    attn_shapes.push_back({info.bm, info.bn, info.bk, info.tm, info.tn, info.threads, info.smem_bytes});
  }
  m.attr("attn_variant_names") = attn_names;
  m.attr("attn_variant_shapes") = attn_shapes;
  m.attr("attn_heads") = ATTN_HEADS;
  m.attr("attn_head_dim") = ATTN_HEAD_DIM;
  m.attr("attn_max_keys") = ATTN_MAX_KEYS;
  // I35
  m.def("linear_async", &narrow_linear_async,
        "linear_blocked with an async (cp.async pipelined) variant, 1 <= M <= max_blocked_rows: (x, weight, bias or "
        "empty, async variant index, epilogue)");
  m.def("partials_async", &narrow_linear_partials_async,
        "partials_blocked with an async (cp.async pipelined) variant, 1 <= M <= max_blocked_rows: (x, weight, "
        "splits, async variant index)");
  std::vector<std::string> async_names;
  std::vector<std::vector<int64_t>> async_shapes;
  for (const VariantInfo& info : async_variants()) {
    async_names.push_back(info.name);
    async_shapes.push_back({info.bm, info.bn, info.bk, info.tm, info.tn, info.stages, info.threads, info.smem_bytes});
  }
  m.attr("async_variant_names") = async_names;
  m.attr("async_variant_shapes") = async_shapes;
  // I36
  m.def("linear_deep", &narrow_linear_deep,
        "linear_async with a deep (5- / 6-stage cp.async) variant, 1 <= M <= max_blocked_rows: (x, weight, bias or "
        "empty, deep variant index, epilogue)");
  m.def("partials_deep", &narrow_linear_partials_deep,
        "partials_async with a deep (5- / 6-stage cp.async) variant, 1 <= M <= max_blocked_rows: (x, weight, splits, "
        "deep variant index)");
  std::vector<std::string> deep_names;
  std::vector<std::vector<int64_t>> deep_shapes;
  for (const VariantInfo& info : deep_variants()) {
    deep_names.push_back(info.name);
    deep_shapes.push_back({info.bm, info.bn, info.bk, info.tm, info.tn, info.stages, info.threads, info.smem_bytes});
  }
  m.attr("deep_variant_names") = deep_names;
  m.attr("deep_variant_shapes") = deep_shapes;
  // I40
  m.def("linear_ep", &narrow_linear_ep,
        "y [M, N] = epilogue(x @ w^T + bias) with an ep variant, epilogue 3 = BatchNorm1d (eval) + exact GELU, 4 = "
        "SiLU: (x, weight, bias, mean, var, bn_weight, bn_bias (empty for SiLU), eps, ep variant index, epilogue)");
  m.def("bn_gelu", &bn_gelu,
        "GELU(BatchNorm1d_eval(h)) per element: (h [M, N], mean, var, bn_weight, bn_bias, eps)");
  m.def("action_embed", &action_embed,
        "silu(Linear(Conv1d_k1(x))): (x [U, I], conv_w [C, I], conv_b [C], w [H, C], b [H]) -> [U, H]");
  std::vector<std::string> ep_names;
  std::vector<std::vector<int64_t>> ep_shapes;
  for (const EpVariantInfo& info : ep_variants()) {
    ep_names.push_back(info.name);
    ep_shapes.push_back({info.bm, info.bn, info.bk, info.tm, info.tn, info.stages, info.threads, info.smem_bytes});
  }
  m.attr("ep_variant_names") = ep_names;
  m.attr("ep_variant_shapes") = ep_shapes;
  m.attr("epilogue_bn_gelu") = EPILOGUE_BN_GELU;
  m.attr("epilogue_silu") = EPILOGUE_SILU;
  m.attr("action_max_dim") = ACTION_MAX_DIM;
  // I59
  m.def("linear_w192", &narrow_linear_w192,
        "y [M, N] = epilogue(x @ w^T + bias) with a w192 variant (BM = 192, BN = 64, 8 x 8 per thread), 1 <= M <= "
        "max_blocked_rows: (x, weight, bias or empty, w192 variant index, epilogue)");
  std::vector<std::string> w192_names;
  std::vector<std::vector<int64_t>> w192_shapes;
  for (const VariantInfo& info : w192_variants()) {
    w192_names.push_back(info.name);
    w192_shapes.push_back({info.bm, info.bn, info.bk, info.tm, info.tn, info.stages, info.threads, info.smem_bytes});
  }
  m.attr("w192_variant_names") = w192_names;
  m.attr("w192_variant_shapes") = w192_shapes;
  m.attr("w192_rows") = W192_ROWS;
}
