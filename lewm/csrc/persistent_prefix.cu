// One narrow prefix step of the LeWM predictor as one cooperative persistent kernel (I07).
//
// The kernel runs the 6 transformer blocks of fast_rollout.fast_prefix_step (hoisted modulations)
// for M <= 64 rows at prefix position p in {0, 1, 2}. The block-stack input x0 is computed outside
// (x + pos_embedding; input_proj is the identity), and transformer.norm / output_proj / pred_proj
// run afterwards in PyTorch. persistent_prefix.py builds and calls this file.
//
// Strict FP32: only FP32 multiplies and adds (nvcc may contract a * b + c into an IEEE fused
// multiply-add), the accurate expf / erff / rsqrtf library functions, no fast-math flags or
// intrinsics. Every sum has a fixed order and there are no atomics, so the result is deterministic.
//
// Per layer, with grid.sync() between dependent phases (default variant):
//   A  every block, all rows: t = LN_attn(LN1(x) * (1 + scale) + shift)          -> shared memory
//   B  qkv = t @ Wqkv^T in column tiles spread over the blocks;
//      q -> scratch, k / v -> cache slot p of the new cache                        | grid.sync
//   C  attention, one warp per (row, head) over the p + 1 keys                    -> value scratch
//                                                                                  | grid.sync
//   D  x += gate * (value @ Wout^T + bout) in output tiles (full K = 1024)         | grid.sync
//   E  every block, all rows: h = LN_ff(LN2(x) * (1 + scale_ff) + shift_ff), then
//      u = gelu(h @ W1^T + b1) in column tiles                                     -> scratch
//                                                                                  | grid.sync
//   F  x += gate_ff * (u @ W2^T + b2) in output tiles (full K = 2048)             | grid.sync
//
// x lives in x_out. In D and F every element of x is read and written by exactly one thread, so
// there are no races. Layer 0 reads the residual from x0, so the input x0 is never written.
//
// Variants: the kernel is a template over a VariantConfig (launch shape, tile shapes, split-K,
// LayerNorm once, vector loads). Every variant is compiled into this one extension through the
// explicit instantiations at the end of the device section; VARIANT_NAMES gives their order, which
// persistent_prefix.VARIANT_NAMES must match. 'default' is the baseline variant.
//
// Timing (debug only): with a non-null PrefixParams::timing, thread 0 of block 0 stamps the end of
// every phase with %globaltimer, and every block records how long it waited in each phase-ending
// grid.sync. The buffer layout is described next to STAMPS below.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cg = cooperative_groups;

namespace {
// ==== DEVICE CODE BEGIN ====

// ------------------------------------------------------------------------------------------------
// Sizes and constants (persistent_prefix.py checks the model against them when it packs weights)
// ------------------------------------------------------------------------------------------------

constexpr int LAYERS = 6;
constexpr int DIM = 192;
constexpr int HEADS = 16;
constexpr int HEAD_DIM = 64;
constexpr int INNER = HEADS * HEAD_DIM;  // 1024
constexpr int QKV = 3 * INNER;           // 3072
constexpr int HIDDEN = 2048;
constexpr int CHUNKS = 6;                // modulation chunks per layer
constexpr int MAX_ROWS = 64;
constexpr int MAX_POSITION = 2;
constexpr int MAX_KEYS = MAX_POSITION + 1;

// Modulation chunk order, as in fast_rollout.CHUNKS.
constexpr int SHIFT = 0;
constexpr int SCALE = 1;
constexpr int GATE = 2;
constexpr int SHIFT_FF = 3;
constexpr int SCALE_FF = 4;
constexpr int GATE_FF = 5;

// Rows of the packed LayerNorm buffer ln [6, 4, 192].
constexpr int ATTN_NORM_WEIGHT = 0;
constexpr int ATTN_NORM_BIAS = 1;
constexpr int FF_NORM_WEIGHT = 2;
constexpr int FF_NORM_BIAS = 3;
constexpr int LN_ROWS = 4;

constexpr float DIM_F = 192.0f;
constexpr float NORM_EPS = 1e-6f;     // norm1 / norm2: LayerNorm without affine
constexpr float AFFINE_EPS = 1e-5f;   // attn.norm and the FeedForward LayerNorm (affine)
constexpr float ATTN_SCALE = 0.125f;  // dim_head ** -0.5
constexpr float INV_SQRT2 = 0.70710678118654752f;

constexpr int WARP = 32;
constexpr int VALUES_PER_LANE = DIM / WARP;  // 6 columns of a row per lane in the LayerNorms

// Phases B and E read K = 192 from shared memory: a weight tile row is padded to 196 floats so
// the float4 reads of different lanes do not hit the same shared memory banks.
constexpr int TILE_STRIDE = DIM + 4;

// Phases D and F read their long K from global memory through shared memory chunks of 128.
constexpr int K_CHUNK = 128;
constexpr int CHUNK_STRIDE = K_CHUNK + 4;  // padded chunk row (132 floats)

static_assert(DIM % WARP == 0, "a LayerNorm row must split evenly over a warp");
static_assert(DIM % 4 == 0, "rows are loaded as float4");
static_assert(QKV % INNER == 0, "q, k and v have INNER columns each");
static_assert(INNER % K_CHUNK == 0 && HIDDEN % K_CHUNK == 0, "chunks must cover K");
static_assert(HEAD_DIM == 2 * WARP, "attention gives each lane 2 of the 64 head dimensions");

// ------------------------------------------------------------------------------------------------
// Timing buffer layout (int64, all zeros before the launch; nullptr = timing off)
// ------------------------------------------------------------------------------------------------
//
// Stamps per layer, in this order: A, B, C, D, E_norm, E, F. Stamp s of `layer` is the time at the
// END of that phase as seen by thread 0 of block 0:
//   timing[layer * STAMPS + s]                         stamp s of `layer`
//   timing[TIMING_START]                               kernel start (first statement)
//   timing[TIMING_END]                                 kernel end (after a final __syncthreads)
//   timing[TIMING_WAITS + (layer * STAMPS + s) * grid + block]
//                                                      ns block `block` spent in the grid.sync
//                                                      that ends phase s of `layer` (0 when that
//                                                      phase has no grid.sync)

constexpr int STAMPS = 7;
constexpr int STAMP_A = 0;
constexpr int STAMP_B = 1;
constexpr int STAMP_C = 2;
constexpr int STAMP_D = 3;
constexpr int STAMP_E_NORM = 4;
constexpr int STAMP_E = 5;
constexpr int STAMP_F = 6;
constexpr int TIMING_START = LAYERS * STAMPS;
constexpr int TIMING_END = LAYERS * STAMPS + 1;
constexpr int TIMING_WAITS = LAYERS * STAMPS + 2;

// Number of int64 values in the timing buffer of a launch with `grid` blocks.
__host__ __device__ constexpr int64_t timing_numel(int grid) {
  return TIMING_WAITS + int64_t(LAYERS) * STAMPS * grid;
}

// ------------------------------------------------------------------------------------------------
// Variants
// ------------------------------------------------------------------------------------------------

__host__ __device__ constexpr int ceil_div(int a, int b) {
  return (a + b - 1) / b;
}

__host__ __device__ constexpr int min_int(int a, int b) {
  return a < b ? a : b;
}

__host__ __device__ constexpr int max_int(int a, int b) {
  return a > b ? a : b;
}

// Compile-time knobs of one kernel variant, plus the constants derived from them.
//   THREADS        threads per block (a multiple of 32)
//   BLOCKS_PER_SM  target blocks per SM; the grid is SMs x min(BLOCKS_PER_SM, occupancy)
//   BE_TILE        output columns per tile in phases B and E (16, 32 or 64)
//   DF_ROWS/COLS   output tile of phases D and F
//   SPLIT_K        K parts of phases D and F (1 = full K per task)
//   LN_ONCE        phases A / E normalize every row once in the grid (instead of once per block)
//   VEC4           float4 global weight loads (false: four scalar loads of the same floats)
template <int THREADS_, int BLOCKS_PER_SM_, int BE_TILE_, int DF_ROWS_, int DF_COLS_, int SPLIT_K_,
          bool LN_ONCE_, bool VEC4_>
struct VariantConfig {
  static constexpr int THREADS = THREADS_;
  static constexpr int BLOCKS_PER_SM = BLOCKS_PER_SM_;
  static constexpr int WARPS = THREADS / WARP;

  // Phases B and E. Thread (warp w, lane l) computes tile columns
  //   lane_col + j * LANE_COLS              (lane_col = l % LANE_COLS, j < COLS_PER_LANE)
  // for rows
  //   first_row + r * ROW_STEP              (first_row = w * ROW_GROUPS + l / LANE_COLS, r < ROWS_PER_THREAD)
  // For BE_TILE = 32 that is column l for rows w, w + WARPS, w + 2 * WARPS, ...
  static constexpr int BE_TILE = BE_TILE_;
  static constexpr int LANE_COLS = min_int(BE_TILE, WARP);  // lanes of a warp on distinct columns
  static constexpr int ROW_GROUPS = WARP / LANE_COLS;       // row groups per warp
  static constexpr int COLS_PER_LANE = BE_TILE / LANE_COLS;
  static constexpr int ROW_STEP = WARPS * ROW_GROUPS;
  static constexpr int ROWS_PER_THREAD = ceil_div(MAX_ROWS, ROW_STEP);
  static constexpr int TILE_FLOATS = BE_TILE * TILE_STRIDE;  // padded shared tile [BE_TILE][196]
  static constexpr int TILE_FLOAT4 = BE_TILE * DIM / 4;      // float4 loads of one tile
  static constexpr int TILE_LOADS = ceil_div(TILE_FLOAT4, THREADS);

  // Phases D and F. Thread t owns output t % OUT (row out / DF_COLS, column out % DF_COLS of the
  // tile) and K-group t / OUT. Each K-group covers GROUP_K of the 128 columns of every chunk.
  static constexpr int DF_ROWS = DF_ROWS_;
  static constexpr int DF_COLS = DF_COLS_;
  static constexpr int OUT = DF_ROWS * DF_COLS;
  static constexpr int GROUPS = THREADS / OUT;
  static constexpr int GROUP_K = K_CHUNK / GROUPS;
  static constexpr int COL_TILES = DIM / DF_COLS;
  static constexpr int ACT_CHUNK_FLOATS = DF_ROWS * CHUNK_STRIDE;
  static constexpr int WEIGHT_CHUNK_FLOATS = DF_COLS * CHUNK_STRIDE;
  static constexpr int REDUCE_FLOATS = GROUPS > 1 ? GROUPS * OUT : 0;  // K-group partial sums
  static constexpr int ACT_CHUNK_FLOAT4 = DF_ROWS * K_CHUNK / 4;
  static constexpr int WEIGHT_CHUNK_FLOAT4 = DF_COLS * K_CHUNK / 4;
  static constexpr int ACT_CHUNK_LOADS = ceil_div(ACT_CHUNK_FLOAT4, THREADS);
  static constexpr int WEIGHT_CHUNK_LOADS = ceil_div(WEIGHT_CHUNK_FLOAT4, THREADS);

  static constexpr int SPLIT_K = SPLIT_K_;
  static constexpr bool LN_ONCE = LN_ONCE_;
  static constexpr bool VEC4 = VEC4_;

  static_assert(THREADS % WARP == 0, "a block is made of whole warps");
  static_assert(BLOCKS_PER_SM >= 1, "at least one block per SM");
  static_assert(WARP % LANE_COLS == 0, "the lanes of a warp must split into whole row groups");
  static_assert(BE_TILE % LANE_COLS == 0, "every lane gets the same number of tile columns");
  static_assert(BE_TILE % 4 == 0, "weight tiles are loaded as float4");
  static_assert(HEAD_DIM % BE_TILE == 0, "a qkv tile must stay inside one head");
  static_assert(INNER % BE_TILE == 0, "a qkv tile must not straddle the q / k / v boundary");
  static_assert(QKV % BE_TILE == 0 && HIDDEN % BE_TILE == 0, "tiles must cover the columns");
  static_assert(ROW_STEP * ROWS_PER_THREAD >= MAX_ROWS, "B / E tiles must cover all rows");
  static_assert(OUT <= THREADS && THREADS % OUT == 0, "phases D / F need GROUPS = THREADS / OUT");
  static_assert(K_CHUNK % (4 * GROUPS) == 0, "every K-group reads whole float4 steps");
  static_assert(DIM % DF_COLS == 0, "output tiles must cover the 192 columns");
  static_assert(DF_ROWS <= MAX_ROWS, "an output tile has at most MAX_ROWS rows");
  static_assert(SPLIT_K >= 1, "SPLIT_K counts K parts");
  static_assert(INNER % (SPLIT_K * K_CHUNK) == 0 && HIDDEN % (SPLIT_K * K_CHUNK) == 0,
                "every K part must be whole chunks");
  static_assert(SPLIT_K == 1 || !LN_ONCE, "split-K combines x inside the per-block LayerNorm");
};

// One named struct per variant (not an alias), so profiler kernel names show the variant.
//                                       THREADS BLK/SM BE  DF_R DF_C SPLIT LN_ONCE VEC4
struct VariantDefault : VariantConfig<256, 1, 32, 16, 16, 1, false, true> {};
struct VariantDf8x16 : VariantConfig<256, 1, 32, 8, 16, 1, false, true> {};
struct VariantDf4x32 : VariantConfig<256, 1, 32, 4, 32, 1, false, true> {};
struct VariantSplitK2 : VariantConfig<256, 1, 32, 16, 16, 2, false, true> {};
struct VariantSplitK4 : VariantConfig<256, 1, 32, 16, 16, 4, false, true> {};
struct VariantT128x2 : VariantConfig<128, 2, 16, 8, 16, 1, false, true> {};
struct VariantT512 : VariantConfig<512, 1, 32, 16, 16, 1, false, true> {};
struct VariantBe16 : VariantConfig<256, 1, 16, 16, 16, 1, false, true> {};
struct VariantBe64 : VariantConfig<256, 1, 64, 16, 16, 1, false, true> {};
struct VariantLnOnce : VariantConfig<256, 1, 32, 16, 16, 1, true, true> {};
struct VariantScalar : VariantConfig<256, 1, 32, 16, 16, 1, false, false> {};
struct VariantBe16Df8x16 : VariantConfig<256, 1, 16, 8, 16, 1, false, true> {};

// Dynamic shared memory of one block with `rows` rows, in floats. Phases A, B, E use the
// activations [rows][192] plus one weight tile [BE_TILE][196]; phases D and F reuse the start of
// it for their two chunks [DF_ROWS][132] and [DF_COLS][132], then the K-group partial sums.
template <class V>
__host__ __device__ constexpr int smem_floats(int rows) {
  const int act_and_tile = rows * DIM + V::TILE_FLOATS;
  const int chunks = V::ACT_CHUNK_FLOATS + V::WEIGHT_CHUNK_FLOATS + V::REDUCE_FLOATS;
  return max_int(act_and_tile, chunks);
}

template <class V>
__host__ __device__ constexpr size_t smem_bytes(int rows) {
  return size_t(smem_floats<V>(rows)) * sizeof(float);
}

static_assert(smem_bytes<VariantDefault>(MAX_ROWS) == 74240, "the default kernel's shared memory");

// ------------------------------------------------------------------------------------------------
// Kernel parameters
// ------------------------------------------------------------------------------------------------

struct PrefixParams {
  // Inputs (all contiguous FP32).
  const float* x0;       // [M, 192] block-stack input
  const float* mods;     // [M, 6, 6, 192] hoisted modulations of this depth
  const float* k_cache;  // [6, M, 16, p, 64] keys of the earlier positions (unused when p == 0)
  const float* v_cache;  // [6, M, 16, p, 64]
  const float* ln;       // [6, 4, 192] attn.norm weight, bias, FeedForward LayerNorm weight, bias
  const float* wqkv;     // [6, 3072, 192]
  const float* wout;     // [6, 192, 1024]
  const float* bout;     // [6, 192]
  const float* w1;       // [6, 2048, 192]
  const float* b1;       // [6, 2048]
  const float* w2;       // [6, 192, 2048]
  const float* b2;       // [6, 192]
  // Outputs.
  float* x_out;          // [M, 192] block-stack output
  float* k_out;          // [6, M, 16, p + 1, 64] new cache (old slots + slot p)
  float* v_out;          // [6, M, 16, p + 1, 64]
  // Scratch.
  float* q;              // [M, 1024]
  float* value;          // [M, 1024]
  float* u;              // [M, 2048]
  float* t_buf;          // [M, 192] LN_ONCE: the LayerNorm output of phase A / E (else nullptr)
  float* x_mid;          // [M, 192] SPLIT_K > 1: x after the attention half of a layer (else nullptr)
  float* partial;        // [SPLIT_K, M, 192] SPLIT_K > 1: raw D / F dot products (else nullptr)
  long long* timing;     // timing buffer (layout above), nullptr = timing off
  int rows;              // M
  int position;          // p
};

// ------------------------------------------------------------------------------------------------
// Small helpers
// ------------------------------------------------------------------------------------------------

// Butterfly sum over the warp: fixed order, and every lane ends with the same total.
__device__ __forceinline__ float warp_sum(float value) {
  for (int offset = WARP / 2; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

// Start of the 192 modulation values (row, layer, chunk) in mods [M, 6, 6, 192].
__device__ __forceinline__ const float* mod_row(const float* mods, int row, int layer, int chunk) {
  int64_t index = row;
  index = index * LAYERS + layer;
  index = index * CHUNKS + chunk;
  return mods + index * DIM;
}

// Offset of element d = 0 of (layer, row, head, slot) in a cache [6, M, 16, slots, 64].
__device__ __forceinline__ int64_t cache_offset(int layer, int row, int head, int slot, int rows,
                                                int slots) {
  int64_t index = layer;
  index = index * rows + row;
  index = index * HEADS + head;
  index = index * slots + slot;
  return index * HEAD_DIM;
}

// Data written earlier in this launch (x_out, q, k_out, v_out, value, u, t_buf, x_mid, partial,
// possibly by another block) is read with __ldcg: straight from L2, never through a possibly stale
// per-SM cache. Read-only inputs and weights use normal loads.
__device__ __forceinline__ float load_fresh(const float* address) {
  return __ldcg(address);
}

__device__ __forceinline__ float4 load_fresh4(const float* address) {
  return __ldcg(reinterpret_cast<const float4*>(address));
}

// Four consecutive weights (16-byte aligned). VEC4: one float4 load; otherwise four scalar loads
// of the same floats.
template <class V>
__device__ __forceinline__ float4 load_weight4(const float* __restrict__ address) {
  if constexpr (V::VEC4) {
    return *reinterpret_cast<const float4*>(address);
  } else {
    float4 value;
    value.x = address[0];
    value.y = address[1];
    value.z = address[2];
    value.w = address[3];
    return value;
  }
}

// Exact GELU (erf form), as GELU(approximate='none') in PyTorch.
__device__ __forceinline__ float gelu(float a) {
  return 0.5f * a * (1.0f + erff(a * INV_SQRT2));
}

// ------------------------------------------------------------------------------------------------
// Timing helpers (only active when p.timing is not null)
// ------------------------------------------------------------------------------------------------

__device__ __forceinline__ long long global_timer_ns() {
  unsigned long long time = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
  return static_cast<long long>(time);
}

// Stamp slot of phase `stamp` of `layer`.
__device__ __forceinline__ int stamp_slot(int layer, int stamp) {
  return layer * STAMPS + stamp;
}

// timing[slot] = now, written by thread 0 of block 0.
__device__ __forceinline__ void block_stamp(const PrefixParams& p, int slot) {
  if (p.timing == nullptr) {
    return;
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    p.timing[slot] = global_timer_ns();
  }
}

// The grid.sync() that ends the phase of stamp `slot`. Timing off: just grid.sync(). Timing on:
// the whole block arrives first (so thread 0 measures the block), thread 0 records how long the
// block waited in the grid.sync, and block 0 also stamps the end of the phase.
__device__ __forceinline__ void phase_sync(cg::grid_group& grid, const PrefixParams& p, int slot) {
  if (p.timing == nullptr) {
    grid.sync();
    return;
  }
  __syncthreads();
  long long before = 0;
  if (threadIdx.x == 0) {
    before = global_timer_ns();
  }
  grid.sync();
  if (threadIdx.x == 0) {
    const long long after = global_timer_ns();
    const int64_t wait_index = TIMING_WAITS + int64_t(slot) * gridDim.x + blockIdx.x;
    p.timing[wait_index] = after - before;
    if (blockIdx.x == 0) {
      p.timing[slot] = after;
    }
  }
}

// ------------------------------------------------------------------------------------------------
// Phases A and E (first half): modulated LayerNorms
// ------------------------------------------------------------------------------------------------

// A row in registers: this lane's 6 columns lane + 32 i.
__device__ __forceinline__ void load_row(const float* x, int row, float (&v)[VALUES_PER_LANE]) {
  const int lane = threadIdx.x % WARP;
  const float* x_row = x + int64_t(row) * DIM;
#pragma unroll
  for (int i = 0; i < VALUES_PER_LANE; ++i) {
    v[i] = load_fresh(x_row + lane + WARP * i);
  }
}

__device__ __forceinline__ void store_row(const float (&v)[VALUES_PER_LANE], float* row_start) {
  const int lane = threadIdx.x % WARP;
#pragma unroll
  for (int i = 0; i < VALUES_PER_LANE; ++i) {
    row_start[lane + WARP * i] = v[i];
  }
}

// v = LN_affine(LN_plain(v) * (1 + scale) + shift) for one row held by a warp (6 values per lane).
// LN_plain has no affine parameters (eps 1e-6); LN_affine has weight / bias (eps 1e-5).
// Every lane of the warp must call it (warp shuffles).
__device__ __forceinline__ void modulated_norm(float (&v)[VALUES_PER_LANE], const float* shift,
                                               const float* scale,
                                               const float* __restrict__ weight,
                                               const float* __restrict__ bias) {
  const int lane = threadIdx.x % WARP;

  // LayerNorm without affine.
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < VALUES_PER_LANE; ++i) {
    sum += v[i];
  }
  const float mean = warp_sum(sum) / DIM_F;
  float squares = 0.0f;
#pragma unroll
  for (int i = 0; i < VALUES_PER_LANE; ++i) {
    v[i] = v[i] - mean;
    squares += v[i] * v[i];
  }
  const float rstd = rsqrtf(warp_sum(squares) / DIM_F + NORM_EPS);

  // AdaLN modulation: n * (1 + scale) + shift.
  float sum2 = 0.0f;
#pragma unroll
  for (int i = 0; i < VALUES_PER_LANE; ++i) {
    const int col = lane + WARP * i;
    const float normed = v[i] * rstd;
    v[i] = normed * (1.0f + scale[col]) + shift[col];
    sum2 += v[i];
  }

  // LayerNorm with affine.
  const float mean2 = warp_sum(sum2) / DIM_F;
  float squares2 = 0.0f;
#pragma unroll
  for (int i = 0; i < VALUES_PER_LANE; ++i) {
    v[i] = v[i] - mean2;
    squares2 += v[i] * v[i];
  }
  const float rstd2 = rsqrtf(warp_sum(squares2) / DIM_F + AFFINE_EPS);
#pragma unroll
  for (int i = 0; i < VALUES_PER_LANE; ++i) {
    const int col = lane + WARP * i;
    v[i] = v[i] * rstd2 * weight[col] + bias[col];
  }
}

// The LayerNorm of phase A (ff = false: attention input) or phase E (ff = true: MLP input) of
// `layer` on one row held by a warp.
__device__ __forceinline__ void layer_norm_row(const PrefixParams& p, int layer, bool ff, int row,
                                               float (&v)[VALUES_PER_LANE]) {
  const float* ln = p.ln + int64_t(layer) * LN_ROWS * DIM;
  int shift_chunk = SHIFT;
  int scale_chunk = SCALE;
  const float* weight = ln + ATTN_NORM_WEIGHT * DIM;
  const float* bias = ln + ATTN_NORM_BIAS * DIM;
  if (ff) {
    shift_chunk = SHIFT_FF;
    scale_chunk = SCALE_FF;
    weight = ln + FF_NORM_WEIGHT * DIM;
    bias = ln + FF_NORM_BIAS * DIM;
  }
  const float* shift = mod_row(p.mods, row, layer, shift_chunk);
  const float* scale = mod_row(p.mods, row, layer, scale_chunk);
  modulated_norm(v, shift, scale, weight, bias);
}

// Split-K: one element of x = residual + gate * ((partial[0] + ... + partial[S - 1]) + bias),
// summed in the order s = 0, 1, ..., S - 1. This is the gated residual update that the split-K
// phases D / F leave to the consumer. `index` = row * 192 + col.
template <class V>
__device__ __forceinline__ float split_k_update(const PrefixParams& p, const float* residual,
                                                int64_t index, float gate, float bias) {
  const int64_t part_size = int64_t(p.rows) * DIM;
  float dot = load_fresh(p.partial + index);
  for (int s = 1; s < V::SPLIT_K; ++s) {
    dot += load_fresh(p.partial + s * part_size + index);
  }
  const float branch = dot + bias;
  const float old_x = load_fresh(residual + index);
  return old_x + gate * branch;
}

// split_k_update for this lane's 6 columns of `row`.
template <class V>
__device__ __forceinline__ void split_k_update_row(const PrefixParams& p, const float* residual,
                                                   int row, int gate_layer, int gate_chunk,
                                                   const float* bias,
                                                   float (&v)[VALUES_PER_LANE]) {
  const int lane = threadIdx.x % WARP;
  const float* gate = mod_row(p.mods, row, gate_layer, gate_chunk);
#pragma unroll
  for (int i = 0; i < VALUES_PER_LANE; ++i) {
    const int col = lane + WARP * i;
    const int64_t index = int64_t(row) * DIM + col;
    v[i] = split_k_update<V>(p, residual, index, gate[col], bias[col]);
  }
}

// x of `row` at the start of the LayerNorm of phase A (ff = false) or E (ff = true) -> v.
// SPLIT_K == 1: x is in global memory (x0 for phase A of layer 0, x_out otherwise).
// SPLIT_K > 1: phases D / F left raw partial sums, so the update is finished here. Every block
// computes every row (it needs them all for its LayerNorm), but only block row % gridDim.x stores
// the row: phase E stores x after attention in x_mid (Y), phase A of layers > 0 stores x at the
// start of the layer in x_out (X).
template <class V>
__device__ __forceinline__ void norm_input_row(const PrefixParams& p, int layer, bool ff, int row,
                                               float (&v)[VALUES_PER_LANE]) {
  if (!ff && layer == 0) {
    load_row(p.x0, row, v);
    return;
  }
  if constexpr (V::SPLIT_K == 1) {
    load_row(p.x_out, row, v);
  } else {
    float* destination = p.x_out;
    if (ff) {
      // x after attention = x_L + gate * (Wout partials + bout); x_L is x0 for layer 0, else X.
      const float* residual = p.x_out;
      if (layer == 0) {
        residual = p.x0;
      }
      split_k_update_row<V>(p, residual, row, layer, GATE, p.bout + layer * DIM, v);
      destination = p.x_mid;
    } else {
      // x at the start of layer L = Y + gate_ff of layer L - 1 * (W2 partials + b2 of layer L - 1).
      const int previous = layer - 1;
      split_k_update_row<V>(p, p.x_mid, row, previous, GATE_FF, p.b2 + previous * DIM, v);
    }
    const int owner = row % static_cast<int>(gridDim.x);
    if (owner == static_cast<int>(blockIdx.x)) {
      store_row(v, destination + int64_t(row) * DIM);
    }
  }
}

// Per-block LayerNorm: act[row] = LayerNorm of x[row] for every row, one warp per row.
template <class V>
__device__ __forceinline__ void norm_rows_to_shared(const PrefixParams& p, int layer, bool ff,
                                                    float* act) {
  const int warp = threadIdx.x / WARP;
  for (int row = warp; row < p.rows; row += V::WARPS) {
    float v[VALUES_PER_LANE];
    norm_input_row<V>(p, layer, ff, row, v);
    layer_norm_row(p, layer, ff, row, v);
    store_row(v, act + row * DIM);
  }
}

// LN_ONCE: every row is normalized once in the grid (one warp per row over all warps of the
// grid) and written to t_buf.
template <class V>
__device__ __forceinline__ void norm_rows_to_t_buf(const PrefixParams& p, int layer, bool ff) {
  const int warp_id = blockIdx.x * V::WARPS + threadIdx.x / WARP;
  const int warp_count = gridDim.x * V::WARPS;
  for (int row = warp_id; row < p.rows; row += warp_count) {
    float v[VALUES_PER_LANE];
    norm_input_row<V>(p, layer, ff, row, v);
    layer_norm_row(p, layer, ff, row, v);
    store_row(v, p.t_buf + int64_t(row) * DIM);
  }
}

// LN_ONCE: t_buf [rows][192] -> act, as float4 straight from L2.
template <class V>
__device__ __forceinline__ void load_t_buf(const PrefixParams& p, float* act) {
  const int count = p.rows * DIM / 4;
  for (int i = threadIdx.x; i < count; i += V::THREADS) {
    const float4 value = load_fresh4(p.t_buf + i * 4);
    *reinterpret_cast<float4*>(act + i * 4) = value;
  }
}

// Phase A (ff = false) or the first half of phase E (ff = true): the LayerNorm of every row in
// the shared act buffer, then stamp `slot`. LN_ONCE has one extra grid.sync (its wait is recorded
// under `slot`) between writing t_buf and loading it.
template <class V>
__device__ __forceinline__ void layer_norm_phase(cg::grid_group& grid, const PrefixParams& p,
                                                 int layer, bool ff, float* act, int slot) {
  if constexpr (V::LN_ONCE) {
    norm_rows_to_t_buf<V>(p, layer, ff);
    phase_sync(grid, p, slot);  // also stamps; block_stamp below moves the stamp past the load
    load_t_buf<V>(p, act);
  } else {
    norm_rows_to_shared<V>(p, layer, ff, act);
  }
  __syncthreads();
  block_stamp(p, slot);
}

// ------------------------------------------------------------------------------------------------
// Phases B and E (second half): K = 192 GEMM tiles from shared memory
// ------------------------------------------------------------------------------------------------

// First row and first tile column of this thread in phases B and E (see VariantConfig).
template <class V>
__device__ __forceinline__ int tile_first_row() {
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  return warp * V::ROW_GROUPS + lane / V::LANE_COLS;
}

template <class V>
__device__ __forceinline__ int tile_lane_col() {
  return (threadIdx.x % WARP) % V::LANE_COLS;
}

// Rows [col0, col0 + BE_TILE) of a [N, 192] weight matrix -> the padded shared tile
// [BE_TILE][196]. All loads of a thread are issued before the stores.
template <class V>
__device__ __forceinline__ void load_weight_tile(const float* __restrict__ weight, int col0,
                                                 float* tile) {
  constexpr int ROW_FLOAT4 = DIM / 4;  // 48
  constexpr bool EVEN = V::TILE_FLOAT4 % V::THREADS == 0;
  float4 staged[V::TILE_LOADS];
#pragma unroll
  for (int i = 0; i < V::TILE_LOADS; ++i) {
    const int index = threadIdx.x + i * V::THREADS;
    if (EVEN || index < V::TILE_FLOAT4) {
      const int r = index / ROW_FLOAT4;
      const int c4 = index % ROW_FLOAT4;
      staged[i] = load_weight4<V>(weight + int64_t(col0 + r) * DIM + c4 * 4);
    }
  }
#pragma unroll
  for (int i = 0; i < V::TILE_LOADS; ++i) {
    const int index = threadIdx.x + i * V::THREADS;
    if (EVEN || index < V::TILE_FLOAT4) {
      const int r = index / ROW_FLOAT4;
      const int c4 = index % ROW_FLOAT4;
      *reinterpret_cast<float4*>(tile + r * TILE_STRIDE + c4 * 4) = staged[i];
    }
  }
}

// acc[r][j] = sum over k = 0..191 (in order) of act[row r][k] * tile[column j][k] for this
// thread's rows (first_row + r * ROW_STEP) and tile columns (lane_col + j * LANE_COLS).
// Rows at or past `rows` are skipped.
template <class V>
__device__ __forceinline__ void tile_dot(const float* act, const float* tile, int rows,
                                         float (&acc)[V::ROWS_PER_THREAD][V::COLS_PER_LANE]) {
  const int first_row = tile_first_row<V>();
  const int lane_col = tile_lane_col<V>();
#pragma unroll
  for (int r = 0; r < V::ROWS_PER_THREAD; ++r) {
#pragma unroll
    for (int j = 0; j < V::COLS_PER_LANE; ++j) {
      acc[r][j] = 0.0f;
    }
  }
#pragma unroll 4
  for (int k = 0; k < DIM; k += 4) {
    float4 w[V::COLS_PER_LANE];
#pragma unroll
    for (int j = 0; j < V::COLS_PER_LANE; ++j) {
      const float* w_row = tile + (lane_col + j * V::LANE_COLS) * TILE_STRIDE;
      w[j] = *reinterpret_cast<const float4*>(w_row + k);
    }
#pragma unroll
    for (int r = 0; r < V::ROWS_PER_THREAD; ++r) {
      const int row = first_row + r * V::ROW_STEP;
      if (row < rows) {
        const float4 a = *reinterpret_cast<const float4*>(act + row * DIM + k);
#pragma unroll
        for (int j = 0; j < V::COLS_PER_LANE; ++j) {
          float s = acc[r][j];
          s += a.x * w[j].x;
          s += a.y * w[j].y;
          s += a.z * w[j].z;
          s += a.w * w[j].w;
          acc[r][j] = s;
        }
      }
    }
  }
}

// One qkv output: q goes to scratch, k and v straight into slot p of the new cache.
__device__ __forceinline__ void store_qkv(const PrefixParams& p, int layer, int row, int col,
                                          float value) {
  if (col < INNER) {
    p.q[int64_t(row) * INNER + col] = value;
    return;
  }
  // Key or value column: (head, d) of slot p.
  int part = col - INNER;
  float* cache = p.k_out;
  if (part >= INNER) {
    part -= INNER;
    cache = p.v_out;
  }
  const int head = part / HEAD_DIM;
  const int d = part % HEAD_DIM;
  const int slots = p.position + 1;
  cache[cache_offset(layer, row, head, p.position, p.rows, slots) + d] = value;
}

// Phase B: qkv = t @ Wqkv^T.
template <class V>
__device__ __forceinline__ void qkv_phase(const PrefixParams& p, int layer, const float* act,
                                          float* tile) {
  const int first_row = tile_first_row<V>();
  const int lane_col = tile_lane_col<V>();
  const float* wqkv = p.wqkv + int64_t(layer) * QKV * DIM;
  for (int t = blockIdx.x; t < QKV / V::BE_TILE; t += gridDim.x) {
    const int col0 = t * V::BE_TILE;
    __syncthreads();  // the previous tile is no longer being read
    load_weight_tile<V>(wqkv, col0, tile);
    __syncthreads();
    float acc[V::ROWS_PER_THREAD][V::COLS_PER_LANE];
    tile_dot<V>(act, tile, p.rows, acc);

#pragma unroll
    for (int r = 0; r < V::ROWS_PER_THREAD; ++r) {
      const int row = first_row + r * V::ROW_STEP;
      if (row >= p.rows) {
        continue;
      }
#pragma unroll
      for (int j = 0; j < V::COLS_PER_LANE; ++j) {
        const int col = col0 + lane_col + j * V::LANE_COLS;
        store_qkv(p, layer, row, col, acc[r][j]);
      }
    }
  }
}

// Phase E (second half): u = gelu(h @ W1^T + b1).
template <class V>
__device__ __forceinline__ void mlp_up_phase(const PrefixParams& p, int layer, const float* act,
                                             float* tile) {
  const int first_row = tile_first_row<V>();
  const int lane_col = tile_lane_col<V>();
  const float* w1 = p.w1 + int64_t(layer) * HIDDEN * DIM;
  const float* b1 = p.b1 + int64_t(layer) * HIDDEN;
  for (int t = blockIdx.x; t < HIDDEN / V::BE_TILE; t += gridDim.x) {
    const int col0 = t * V::BE_TILE;
    __syncthreads();  // the previous tile is no longer being read
    load_weight_tile<V>(w1, col0, tile);
    __syncthreads();
    float acc[V::ROWS_PER_THREAD][V::COLS_PER_LANE];
    tile_dot<V>(act, tile, p.rows, acc);

#pragma unroll
    for (int j = 0; j < V::COLS_PER_LANE; ++j) {
      const int col = col0 + lane_col + j * V::LANE_COLS;
      const float bias = b1[col];
#pragma unroll
      for (int r = 0; r < V::ROWS_PER_THREAD; ++r) {
        const int row = first_row + r * V::ROW_STEP;
        if (row < p.rows) {
          p.u[int64_t(row) * HIDDEN + col] = gelu(acc[r][j] + bias);
        }
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------
// Phase C: attention of the new query over the p + 1 keys
// ------------------------------------------------------------------------------------------------

// Key / value vector of slot `slot`: slots before p come from the old cache, slot p from the new one.
__device__ __forceinline__ const float* kv_vector(const float* old_cache, const float* new_cache,
                                                  int layer, int row, int head, int slot,
                                                  const PrefixParams& p) {
  if (slot < p.position) {
    return old_cache + cache_offset(layer, row, head, slot, p.rows, p.position);
  }
  return new_cache + cache_offset(layer, row, head, p.position, p.rows, p.position + 1);
}

// One warp per (row, head) task; lane l owns head dimensions l and l + 32.
// Same math as optimized.explicit_attention with one query: scores = (q . k) * 0.125,
// max-subtracted softmax with expf, then the weighted sum of v in slot order.
template <class V>
__device__ __forceinline__ void attention_phase(const PrefixParams& p, int layer) {
  const int lane = threadIdx.x % WARP;
  const int warp_id = blockIdx.x * V::WARPS + threadIdx.x / WARP;
  const int warp_count = gridDim.x * V::WARPS;
  const int keys = p.position + 1;
  const int tasks = p.rows * HEADS;
  for (int task = warp_id; task < tasks; task += warp_count) {
    const int row = task / HEADS;
    const int head = task % HEADS;
    const float* q_head = p.q + int64_t(row) * INNER + head * HEAD_DIM;
    const float q0 = load_fresh(q_head + lane);
    const float q1 = load_fresh(q_head + lane + WARP);

    float scores[MAX_KEYS];
#pragma unroll
    for (int j = 0; j < MAX_KEYS; ++j) {
      scores[j] = 0.0f;
      if (j < keys) {  // the same for the whole warp
        const float* key = kv_vector(p.k_cache, p.k_out, layer, row, head, j, p);
        const float k0 = load_fresh(key + lane);
        const float k1 = load_fresh(key + lane + WARP);
        const float part = q0 * k0 + q1 * k1;
        scores[j] = warp_sum(part) * ATTN_SCALE;
      }
    }

    float best = scores[0];
#pragma unroll
    for (int j = 1; j < MAX_KEYS; ++j) {
      if (j < keys) {
        best = fmaxf(best, scores[j]);
      }
    }
    float weights[MAX_KEYS];
    float total = 0.0f;
#pragma unroll
    for (int j = 0; j < MAX_KEYS; ++j) {
      weights[j] = 0.0f;
      if (j < keys) {
        weights[j] = expf(scores[j] - best);
        total += weights[j];
      }
    }

    float out0 = 0.0f;
    float out1 = 0.0f;
#pragma unroll
    for (int j = 0; j < MAX_KEYS; ++j) {
      if (j < keys) {
        const float weight = weights[j] / total;
        const float* val = kv_vector(p.v_cache, p.v_out, layer, row, head, j, p);
        const float v0 = load_fresh(val + lane);
        const float v1 = load_fresh(val + lane + WARP);
        out0 += weight * v0;
        out1 += weight * v1;
      }
    }
    float* value_head = p.value + int64_t(row) * INNER + head * HEAD_DIM;
    value_head[lane] = out0;
    value_head[lane + WARP] = out1;
  }
}

// ------------------------------------------------------------------------------------------------
// Phases D and F: long-K GEMM tiles (K = 1024 or 2048)
// ------------------------------------------------------------------------------------------------

// Load columns [k0, k0 + 128) of rows [row0, row0 + DF_ROWS) of act [rows, K] and of rows
// [col0, col0 + DF_COLS) of weight [192, K] into registers. Activation rows at or past `rows` are
// zeros. When a matrix's float4 count does not split evenly over the threads, the last load of
// some threads is skipped (and so is its store in store_chunk).
template <class V>
__device__ __forceinline__ void load_chunk(const float* act, const float* __restrict__ weight,
                                           int k_total, int row0, int col0, int rows, int k0,
                                           float4 (&act_regs)[V::ACT_CHUNK_LOADS],
                                           float4 (&weight_regs)[V::WEIGHT_CHUNK_LOADS]) {
  constexpr int ROW_FLOAT4 = K_CHUNK / 4;  // 32
  constexpr bool ACT_EVEN = V::ACT_CHUNK_FLOAT4 % V::THREADS == 0;
  constexpr bool WEIGHT_EVEN = V::WEIGHT_CHUNK_FLOAT4 % V::THREADS == 0;
#pragma unroll
  for (int i = 0; i < V::ACT_CHUNK_LOADS; ++i) {
    const int index = threadIdx.x + i * V::THREADS;
    if (ACT_EVEN || index < V::ACT_CHUNK_FLOAT4) {
      const int row = row0 + index / ROW_FLOAT4;
      const int k = k0 + (index % ROW_FLOAT4) * 4;
      float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (row < rows) {
        a = load_fresh4(act + int64_t(row) * k_total + k);
      }
      act_regs[i] = a;
    }
  }
#pragma unroll
  for (int i = 0; i < V::WEIGHT_CHUNK_LOADS; ++i) {
    const int index = threadIdx.x + i * V::THREADS;
    if (WEIGHT_EVEN || index < V::WEIGHT_CHUNK_FLOAT4) {
      const int col = col0 + index / ROW_FLOAT4;
      const int k = k0 + (index % ROW_FLOAT4) * 4;
      weight_regs[i] = load_weight4<V>(weight + int64_t(col) * k_total + k);
    }
  }
}

// Registers from load_chunk -> the two padded shared chunks [DF_ROWS][132] and [DF_COLS][132].
template <class V>
__device__ __forceinline__ void store_chunk(const float4 (&act_regs)[V::ACT_CHUNK_LOADS],
                                            const float4 (&weight_regs)[V::WEIGHT_CHUNK_LOADS],
                                            float* act_chunk, float* weight_chunk) {
  constexpr int ROW_FLOAT4 = K_CHUNK / 4;
  constexpr bool ACT_EVEN = V::ACT_CHUNK_FLOAT4 % V::THREADS == 0;
  constexpr bool WEIGHT_EVEN = V::WEIGHT_CHUNK_FLOAT4 % V::THREADS == 0;
#pragma unroll
  for (int i = 0; i < V::ACT_CHUNK_LOADS; ++i) {
    const int index = threadIdx.x + i * V::THREADS;
    if (ACT_EVEN || index < V::ACT_CHUNK_FLOAT4) {
      const int r = index / ROW_FLOAT4;
      const int c = (index % ROW_FLOAT4) * 4;
      *reinterpret_cast<float4*>(act_chunk + r * CHUNK_STRIDE + c) = act_regs[i];
    }
  }
#pragma unroll
  for (int i = 0; i < V::WEIGHT_CHUNK_LOADS; ++i) {
    const int index = threadIdx.x + i * V::THREADS;
    if (WEIGHT_EVEN || index < V::WEIGHT_CHUNK_FLOAT4) {
      const int r = index / ROW_FLOAT4;
      const int c = (index % ROW_FLOAT4) * 4;
      *reinterpret_cast<float4*>(weight_chunk + r * CHUNK_STRIDE + c) = weight_regs[i];
    }
  }
}

// This thread's part of the dot product of activation row (row0 + out / DF_COLS) and weight row
// (col0 + out % DF_COLS) over k in [k_begin, k_end), with out = threadIdx.x % OUT. In every chunk,
// K-group g = threadIdx.x / OUT uses k in [g * GROUP_K, (g + 1) * GROUP_K). Four partial sums
// (k % 4 = 0, 1, 2, 3, each in k order) are added at the end in a fixed order. The next chunk is
// loaded into registers while the current one is used.
template <class V>
__device__ __forceinline__ float long_k_dot(const float* act, const float* __restrict__ weight,
                                            int k_total, int k_begin, int k_end, int row0,
                                            int col0, int rows, float* smem) {
  float* act_chunk = smem;
  float* weight_chunk = smem + V::ACT_CHUNK_FLOATS;
  const int out = threadIdx.x % V::OUT;
  const int group = threadIdx.x / V::OUT;
  const int group_start = group * V::GROUP_K;
  const float* a_row = act_chunk + (out / V::DF_COLS) * CHUNK_STRIDE + group_start;
  const float* w_row = weight_chunk + (out % V::DF_COLS) * CHUNK_STRIDE + group_start;

  float4 act_regs[V::ACT_CHUNK_LOADS];
  float4 weight_regs[V::WEIGHT_CHUNK_LOADS];
  load_chunk<V>(act, weight, k_total, row0, col0, rows, k_begin, act_regs, weight_regs);

  float sum0 = 0.0f;
  float sum1 = 0.0f;
  float sum2 = 0.0f;
  float sum3 = 0.0f;
  for (int k0 = k_begin; k0 < k_end; k0 += K_CHUNK) {
    __syncthreads();  // the previous chunk (or tile) is no longer being read
    store_chunk<V>(act_regs, weight_regs, act_chunk, weight_chunk);
    __syncthreads();
    if (k0 + K_CHUNK < k_end) {
      load_chunk<V>(act, weight, k_total, row0, col0, rows, k0 + K_CHUNK, act_regs, weight_regs);
    }
#pragma unroll 8
    for (int k = 0; k < V::GROUP_K; k += 4) {
      const float4 a = *reinterpret_cast<const float4*>(a_row + k);
      const float4 w = *reinterpret_cast<const float4*>(w_row + k);
      sum0 += a.x * w.x;
      sum1 += a.y * w.y;
      sum2 += a.z * w.z;
      sum3 += a.w * w.w;
    }
  }
  return (sum0 + sum1) + (sum2 + sum3);
}

// The dot product of this thread's output over k in [k_begin, k_end). GROUPS == 1: long_k_dot.
// GROUPS > 1: every K-group writes its part to shared memory, then the group-0 threads add the
// parts in the order g = 0, 1, ... Only threads with threadIdx.x < OUT get the full result.
// The next long_k_dot starts with a __syncthreads, so nobody overwrites the parts while the
// group-0 threads still read them.
template <class V>
__device__ __forceinline__ float tile_output_dot(const float* act, const float* __restrict__ weight,
                                                 int k_total, int k_begin, int k_end, int row0,
                                                 int col0, int rows, float* smem) {
  const float part = long_k_dot<V>(act, weight, k_total, k_begin, k_end, row0, col0, rows, smem);
  if constexpr (V::GROUPS == 1) {
    return part;
  } else {
    float* parts = smem + V::ACT_CHUNK_FLOATS + V::WEIGHT_CHUNK_FLOATS;  // [GROUPS][OUT]
    parts[threadIdx.x] = part;  // = parts[group * OUT + out]
    __syncthreads();
    float total = 0.0f;
    if (threadIdx.x < V::OUT) {
      total = parts[threadIdx.x];
      for (int g = 1; g < V::GROUPS; ++g) {
        total += parts[g * V::OUT + threadIdx.x];
      }
    }
    return total;
  }
}

// SPLIT_K == 1: x_out[row][col] = residual[row][col] + gate[row][col] * (act[row] . weight[col] +
// bias[col]) for every (row, col) of the tiles owned by this block.
template <class V>
__device__ __forceinline__ void gated_residual_phase(const PrefixParams& p, int layer,
                                                     const float* act, const float* weight,
                                                     const float* bias, int k_total,
                                                     int gate_chunk, const float* residual,
                                                     float* smem) {
  const int row_tiles = ceil_div(p.rows, V::DF_ROWS);
  const int tasks = row_tiles * V::COL_TILES;
  for (int t = blockIdx.x; t < tasks; t += gridDim.x) {
    const int row0 = (t / V::COL_TILES) * V::DF_ROWS;
    const int col0 = (t % V::COL_TILES) * V::DF_COLS;
    const float dot = tile_output_dot<V>(act, weight, k_total, 0, k_total, row0, col0, p.rows, smem);
    if (V::GROUPS == 1 || threadIdx.x < V::OUT) {
      const int row = row0 + threadIdx.x / V::DF_COLS;
      const int col = col0 + threadIdx.x % V::DF_COLS;
      if (row < p.rows) {
        const float branch = dot + bias[col];
        const float gate = mod_row(p.mods, row, layer, gate_chunk)[col];
        const int64_t index = int64_t(row) * DIM + col;
        const float old_x = load_fresh(residual + index);
        p.x_out[index] = old_x + gate * branch;
      }
    }
  }
}

// SPLIT_K > 1: task (output tile, K part s) writes the raw dot product over
// k in [s * K / S, (s + 1) * K / S) to partial[s] [rows, 192]. Bias, gate and residual are added
// later by the consumer (split_k_update).
template <class V>
__device__ __forceinline__ void split_k_phase(const PrefixParams& p, const float* act,
                                              const float* weight, int k_total, float* smem) {
  const int row_tiles = ceil_div(p.rows, V::DF_ROWS);
  const int tiles = row_tiles * V::COL_TILES;
  const int tasks = tiles * V::SPLIT_K;
  const int k_part = k_total / V::SPLIT_K;
  const int64_t part_size = int64_t(p.rows) * DIM;
  for (int t = blockIdx.x; t < tasks; t += gridDim.x) {
    const int tile_index = t / V::SPLIT_K;
    const int s = t % V::SPLIT_K;
    const int row0 = (tile_index / V::COL_TILES) * V::DF_ROWS;
    const int col0 = (tile_index % V::COL_TILES) * V::DF_COLS;
    const int k_begin = s * k_part;
    const int k_end = k_begin + k_part;
    const float dot =
        tile_output_dot<V>(act, weight, k_total, k_begin, k_end, row0, col0, p.rows, smem);
    if (V::GROUPS == 1 || threadIdx.x < V::OUT) {
      const int row = row0 + threadIdx.x / V::DF_COLS;
      const int col = col0 + threadIdx.x % V::DF_COLS;
      if (row < p.rows) {
        p.partial[s * part_size + int64_t(row) * DIM + col] = dot;
      }
    }
  }
}

// Phase D (attention output) or F (MLP output) of `layer`.
template <class V>
__device__ __forceinline__ void long_k_phase(const PrefixParams& p, int layer, const float* act,
                                             const float* weight, const float* bias, int k_total,
                                             int gate_chunk, const float* residual, float* smem) {
  if constexpr (V::SPLIT_K == 1) {
    gated_residual_phase<V>(p, layer, act, weight, bias, k_total, gate_chunk, residual, smem);
  } else {
    split_k_phase<V>(p, act, weight, k_total, smem);
  }
}

// SPLIT_K > 1, after the last phase F and its grid.sync:
// x_out = Y + gate_ff * (W2 partials + b2) of the last layer, one element per thread.
template <class V>
__device__ __forceinline__ void split_k_final_phase(const PrefixParams& p) {
  const int layer = LAYERS - 1;
  const float* b2 = p.b2 + layer * DIM;
  const int total = p.rows * DIM;
  const int start = blockIdx.x * V::THREADS + threadIdx.x;
  const int stride = gridDim.x * V::THREADS;
  for (int i = start; i < total; i += stride) {
    const int row = i / DIM;
    const int col = i % DIM;
    const float gate = mod_row(p.mods, row, layer, GATE_FF)[col];
    p.x_out[i] = split_k_update<V>(p, p.x_mid, i, gate, b2[col]);
  }
}

// ------------------------------------------------------------------------------------------------
// Kernel
// ------------------------------------------------------------------------------------------------

// Slots 0..p-1 of the new cache are the old cache: [6, M, 16, p, 64] -> [6, M, 16, p + 1, 64].
// Only the next prefix step reads them (phase C reads the old keys from the inputs), so no sync.
__device__ __forceinline__ void copy_old_cache(const PrefixParams& p) {
  if (p.position == 0) {
    return;
  }
  const int64_t total = int64_t(LAYERS) * p.rows * HEADS * p.position * HEAD_DIM;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  const int64_t start = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  for (int64_t i = start; i < total; i += stride) {
    const int64_t d = i % HEAD_DIM;
    const int64_t slot = (i / HEAD_DIM) % p.position;
    const int64_t head_index = i / (int64_t(HEAD_DIM) * p.position);  // (layer * M + row) * 16 + head
    const int64_t dst = (head_index * (p.position + 1) + slot) * HEAD_DIM + d;
    p.k_out[dst] = p.k_cache[i];
    p.v_out[dst] = p.v_cache[i];
  }
}

// Split-K buffers (SPLIT_K > 1), with X = x_out and Y = x_mid. Per layer L:
//   A  reads Y and partial (F of L - 1), writes X (layers > 0, row owners only)
//   D  writes partial
//   E  reads X (x0 for layer 0) and partial (D of L), writes Y (row owners only)
//   F  writes partial
// and after the last F one extra grid.sync, then the final phase reads Y and partial and writes X.
// Every write is separated from every earlier read of the same buffer by at least one grid.sync:
// D's partial writes come after B's and C's syncs (A's reads are done), F's after E's sync (E's
// reads are done), A's X writes after E's and F's syncs of the previous layer (its E reads of X
// are done), and E's Y writes after B, C, D syncs (A's reads of Y are done). So one partial
// buffer and one Y buffer are enough.
//
// LN_ONCE buffer: t_buf is written before the extra grid.sync of phase A / E and read after it by
// every block; the next write (phase E, or phase A of the next layer) comes after at least one
// more grid.sync, so all reads are done by then. t_buf does not alias q, value or u.
template <class V>
__global__ void __launch_bounds__(V::THREADS, V::BLOCKS_PER_SM)
persistent_prefix_kernel(PrefixParams p) {
  block_stamp(p, TIMING_START);
  extern __shared__ float4 smem_raw[];  // float4: 16-byte aligned
  float* smem = reinterpret_cast<float*>(smem_raw);
  float* act = smem;                    // [rows][192] (phases A, B, E)
  float* tile = smem + p.rows * DIM;    // [BE_TILE][196] (phases B, E)
  float* chunks = smem;                 // D / F chunks and K-group sums (phases D, F)
  cg::grid_group grid = cg::this_grid();

  copy_old_cache(p);

  for (int layer = 0; layer < LAYERS; ++layer) {
    // Layer 0 starts from x0; later layers update x_out in place.
    const float* x_in = p.x_out;
    if (layer == 0) {
      x_in = p.x0;
    }
    const float* wout = p.wout + int64_t(layer) * DIM * INNER;
    const float* bout = p.bout + int64_t(layer) * DIM;
    const float* w2 = p.w2 + int64_t(layer) * DIM * HIDDEN;
    const float* b2 = p.b2 + int64_t(layer) * DIM;

    // A: attention input of every row.
    layer_norm_phase<V>(grid, p, layer, false, act, stamp_slot(layer, STAMP_A));
    // B: q, k, v.
    qkv_phase<V>(p, layer, act, tile);
    phase_sync(grid, p, stamp_slot(layer, STAMP_B));
    // C: attention.
    attention_phase<V>(p, layer);
    phase_sync(grid, p, stamp_slot(layer, STAMP_C));
    // D: x += gate * to_out(value) (split-K: partial sums only).
    long_k_phase<V>(p, layer, p.value, wout, bout, INNER, GATE, x_in, chunks);
    phase_sync(grid, p, stamp_slot(layer, STAMP_D));
    // E: MLP input of every row, then the hidden layer.
    layer_norm_phase<V>(grid, p, layer, true, act, stamp_slot(layer, STAMP_E_NORM));
    mlp_up_phase<V>(p, layer, act, tile);
    phase_sync(grid, p, stamp_slot(layer, STAMP_E));
    // F: x += gate_ff * mlp_out (split-K: partial sums only).
    long_k_phase<V>(p, layer, p.u, w2, b2, HIDDEN, GATE_FF, p.x_out, chunks);
    const int f_slot = stamp_slot(layer, STAMP_F);
    if (layer + 1 < LAYERS || V::SPLIT_K > 1) {
      phase_sync(grid, p, f_slot);  // split-K: the extra sync before the final phase
    } else if (p.timing != nullptr) {
      __syncthreads();
      block_stamp(p, f_slot);
    }
  }

  if constexpr (V::SPLIT_K > 1) {
    split_k_final_phase<V>(p);
  }
  if (p.timing != nullptr) {
    __syncthreads();
    block_stamp(p, TIMING_END);
  }
}

// Variant names in index order; persistent_prefix.VARIANT_NAMES must be the same list.
constexpr const char* VARIANT_NAMES[] = {
    "default", "df8x16", "df4x32", "splitk2", "splitk4", "t128x2",
    "t512",    "be16",   "be64",   "lnonce",  "scalar",  "be16_df8x16",
};
constexpr int VARIANT_COUNT = sizeof(VARIANT_NAMES) / sizeof(VARIANT_NAMES[0]);
static_assert(VARIANT_COUNT == 12, "one name per explicit instantiation below");

// One kernel per variant, in VARIANT_NAMES order.
template __global__ void persistent_prefix_kernel<VariantDefault>(PrefixParams);
template __global__ void persistent_prefix_kernel<VariantDf8x16>(PrefixParams);
template __global__ void persistent_prefix_kernel<VariantDf4x32>(PrefixParams);
template __global__ void persistent_prefix_kernel<VariantSplitK2>(PrefixParams);
template __global__ void persistent_prefix_kernel<VariantSplitK4>(PrefixParams);
template __global__ void persistent_prefix_kernel<VariantT128x2>(PrefixParams);
template __global__ void persistent_prefix_kernel<VariantT512>(PrefixParams);
template __global__ void persistent_prefix_kernel<VariantBe16>(PrefixParams);
template __global__ void persistent_prefix_kernel<VariantBe64>(PrefixParams);
template __global__ void persistent_prefix_kernel<VariantLnOnce>(PrefixParams);
template __global__ void persistent_prefix_kernel<VariantScalar>(PrefixParams);
template __global__ void persistent_prefix_kernel<VariantBe16Df8x16>(PrefixParams);

// ==== DEVICE CODE END ====

// ------------------------------------------------------------------------------------------------
// Host side
// ------------------------------------------------------------------------------------------------

// What the host needs to launch one variant.
struct VariantInfo {
  const void* kernel;
  int threads;
  int blocks_per_sm;
  size_t (*smem_bytes)(int rows);
  int split_k;
  bool ln_once;
};

template <class V>
VariantInfo make_variant_info() {
  const void* kernel = reinterpret_cast<const void*>(&persistent_prefix_kernel<V>);
  return VariantInfo{kernel, V::THREADS, V::BLOCKS_PER_SM, &smem_bytes<V>, V::SPLIT_K, V::LN_ONCE};
}

// The variant table, in VARIANT_NAMES order.
const VariantInfo& variant_info(int64_t variant) {
  static const VariantInfo table[] = {
      make_variant_info<VariantDefault>(), make_variant_info<VariantDf8x16>(),
      make_variant_info<VariantDf4x32>(),  make_variant_info<VariantSplitK2>(),
      make_variant_info<VariantSplitK4>(), make_variant_info<VariantT128x2>(),
      make_variant_info<VariantT512>(),    make_variant_info<VariantBe16>(),
      make_variant_info<VariantBe64>(),    make_variant_info<VariantLnOnce>(),
      make_variant_info<VariantScalar>(),  make_variant_info<VariantBe16Df8x16>(),
  };
  static_assert(sizeof(table) / sizeof(table[0]) == VARIANT_COUNT,
                "one table row per name in VARIANT_NAMES");
  TORCH_CHECK(variant >= 0 && variant < VARIANT_COUNT,
              "lewm persistent prefix: variant index must be in [0, ", VARIANT_COUNT, "), got ",
              variant);
  return table[variant];
}

// Global scratch of one launch, in floats: q, value [M, 1024], u [M, 2048], then t_buf [M, 192]
// (LN_ONCE) or x_mid [M, 192] and partial [SPLIT_K, M, 192] (SPLIT_K > 1).
int64_t scratch_floats(const VariantInfo& info, int64_t rows) {
  int64_t total = rows * (INNER + INNER + HIDDEN);
  if (info.ln_once) {
    total += rows * DIM;
  }
  if (info.split_k > 1) {
    total += rows * DIM;
    total += info.split_k * rows * DIM;
  }
  return total;
}

void check_tensor(const at::Tensor& tensor, const char* name, at::IntArrayRef shape,
                  const at::Device& device) {
  TORCH_CHECK(tensor.is_cuda(), "lewm persistent prefix: ", name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.device() == device, "lewm persistent prefix: ", name, " is on ",
              tensor.device(), ", x0 is on ", device);
  TORCH_CHECK(tensor.scalar_type() == at::kFloat, "lewm persistent prefix: ", name,
              " must be float32, got ", tensor.scalar_type());
  TORCH_CHECK(tensor.is_contiguous(), "lewm persistent prefix: ", name, " must be contiguous");
  TORCH_CHECK(tensor.sizes() == shape, "lewm persistent prefix: ", name, " has shape ",
              tensor.sizes(), ", expected ", shape);
}

// Largest grid whose blocks can all be resident at once (a cooperative launch needs that):
// SMs x min(BLOCKS_PER_SM, blocks of `smem` bytes that fit on an SM). The first call for a
// (device, variant) also checks cooperative launch support and opts the kernel in to its MAX_ROWS
// shared memory size. Grids are cached per (device, variant, smem bytes).
int cooperative_grid_size(int device, int64_t variant, size_t smem) {
  static std::mutex mutex;
  static std::set<std::pair<int, int64_t>> opted_in;
  static std::map<std::tuple<int, int64_t, size_t>, int> grids;
  std::lock_guard<std::mutex> lock(mutex);
  const auto key = std::make_tuple(device, variant, smem);
  const auto found = grids.find(key);
  if (found != grids.end()) {
    return found->second;
  }

  const VariantInfo& info = variant_info(variant);
  const auto kernel_key = std::make_pair(device, variant);
  if (opted_in.count(kernel_key) == 0) {
    int cooperative = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
    TORCH_CHECK(cooperative == 1, "lewm persistent prefix: device ", device,
                " does not support cooperative launches");
    const int max_smem = static_cast<int>(info.smem_bytes(MAX_ROWS));
    C10_CUDA_CHECK(cudaFuncSetAttribute(info.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        max_smem));
    opted_in.insert(kernel_key);
  }

  int fit = 0;
  C10_CUDA_CHECK(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit, info.kernel, info.threads, smem));
  TORCH_CHECK(fit >= 1, "lewm persistent prefix: one block of variant ", VARIANT_NAMES[variant],
              " (", info.threads, " threads, ", smem, " bytes of shared memory) does not fit on an SM");
  const int blocks_per_sm = std::min(fit, info.blocks_per_sm);
  const int sm_count = at::cuda::getDeviceProperties(device)->multiProcessorCount;
  const int grid = sm_count * blocks_per_sm;
  grids[key] = grid;
  return grid;
}

std::vector<at::Tensor> persistent_prefix_forward(
    const at::Tensor& x0, const at::Tensor& mods, const at::Tensor& k_cache,
    const at::Tensor& v_cache, const at::Tensor& ln, const at::Tensor& wqkv,
    const at::Tensor& wout, const at::Tensor& bout, const at::Tensor& w1, const at::Tensor& b1,
    const at::Tensor& w2, const at::Tensor& b2, int64_t position, int64_t variant,
    const at::Tensor& timing) {
  const VariantInfo& info = variant_info(variant);
  TORCH_CHECK(position >= 0 && position <= MAX_POSITION,
              "lewm persistent prefix: position must be 0, 1 or 2, got ", position);
  TORCH_CHECK(x0.dim() == 2 && x0.size(1) == DIM,
              "lewm persistent prefix: x0 must be [M, 192], got ", x0.sizes());
  const int64_t rows = x0.size(0);
  TORCH_CHECK(rows >= 1 && rows <= MAX_ROWS,
              "lewm persistent prefix: needs 1 <= M <= 64 rows, got ", rows);

  const at::Device device = x0.device();
  check_tensor(x0, "x0", {rows, DIM}, device);
  check_tensor(mods, "mods", {rows, LAYERS, CHUNKS, DIM}, device);
  check_tensor(k_cache, "k_cache", {LAYERS, rows, HEADS, position, HEAD_DIM}, device);
  check_tensor(v_cache, "v_cache", {LAYERS, rows, HEADS, position, HEAD_DIM}, device);
  check_tensor(ln, "ln", {LAYERS, LN_ROWS, DIM}, device);
  check_tensor(wqkv, "wqkv", {LAYERS, QKV, DIM}, device);
  check_tensor(wout, "wout", {LAYERS, DIM, INNER}, device);
  check_tensor(bout, "bout", {LAYERS, DIM}, device);
  check_tensor(w1, "w1", {LAYERS, HIDDEN, DIM}, device);
  check_tensor(b1, "b1", {LAYERS, HIDDEN}, device);
  check_tensor(w2, "w2", {LAYERS, DIM, HIDDEN}, device);
  check_tensor(b2, "b2", {LAYERS, DIM}, device);

  const c10::cuda::CUDAGuard guard(device);
  const size_t smem = info.smem_bytes(static_cast<int>(rows));
  const int grid = cooperative_grid_size(device.index(), variant, smem);

  // Timing buffer: empty = off, otherwise int64 [timing_numel(grid)] on the same device.
  long long* timing_ptr = nullptr;
  if (timing.numel() > 0) {
    TORCH_CHECK(timing.is_cuda() && timing.device() == device,
                "lewm persistent prefix: timing must be on ", device, ", got ", timing.device());
    TORCH_CHECK(timing.scalar_type() == at::kLong,
                "lewm persistent prefix: timing must be int64, got ", timing.scalar_type());
    TORCH_CHECK(timing.is_contiguous(), "lewm persistent prefix: timing must be contiguous");
    TORCH_CHECK(timing.numel() == timing_numel(grid), "lewm persistent prefix: timing must have ",
                timing_numel(grid), " elements for a grid of ", grid, " blocks, got ",
                timing.numel());
    timing_ptr = reinterpret_cast<long long*>(timing.data_ptr<int64_t>());
  }

  const auto options = x0.options();
  at::Tensor x_out = at::empty({rows, DIM}, options);
  at::Tensor k_out = at::empty({LAYERS, rows, HEADS, position + 1, HEAD_DIM}, options);
  at::Tensor v_out = at::empty({LAYERS, rows, HEADS, position + 1, HEAD_DIM}, options);
  at::Tensor scratch = at::empty({scratch_floats(info, rows)}, options);

  PrefixParams params;
  params.x0 = x0.data_ptr<float>();
  params.mods = mods.data_ptr<float>();
  // Empty when position == 0 (data_ptr may then be null); the kernel does not read them.
  params.k_cache = k_cache.data_ptr<float>();
  params.v_cache = v_cache.data_ptr<float>();
  params.ln = ln.data_ptr<float>();
  params.wqkv = wqkv.data_ptr<float>();
  params.wout = wout.data_ptr<float>();
  params.bout = bout.data_ptr<float>();
  params.w1 = w1.data_ptr<float>();
  params.b1 = b1.data_ptr<float>();
  params.w2 = w2.data_ptr<float>();
  params.b2 = b2.data_ptr<float>();
  params.x_out = x_out.data_ptr<float>();
  params.k_out = k_out.data_ptr<float>();
  params.v_out = v_out.data_ptr<float>();

  // Scratch layout: see scratch_floats.
  float* next = scratch.data_ptr<float>();
  params.q = next;
  next += rows * INNER;
  params.value = next;
  next += rows * INNER;
  params.u = next;
  next += rows * HIDDEN;
  params.t_buf = nullptr;
  params.x_mid = nullptr;
  params.partial = nullptr;
  if (info.ln_once) {
    params.t_buf = next;
    next += rows * DIM;
  }
  if (info.split_k > 1) {
    params.x_mid = next;
    next += rows * DIM;
    params.partial = next;
    next += info.split_k * rows * DIM;
  }
  params.timing = timing_ptr;
  params.rows = static_cast<int>(rows);
  params.position = static_cast<int>(position);

  // The current stream, so the launch is captured with the rest of a CUDA graph.
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
  void* args[] = {&params};
  const cudaError_t error = cudaLaunchCooperativeKernel(info.kernel, dim3(grid), dim3(info.threads),
                                                        args, smem, stream);
  if (error != cudaSuccess) {
    cudaGetLastError();  // clear the error so later CUDA calls do not report it again
    TORCH_CHECK(false, "lewm persistent prefix: cooperative launch of variant ",
                VARIANT_NAMES[variant], " failed (grid ", grid, " x ", info.threads, " threads, ",
                smem, " bytes of shared memory): ", cudaGetErrorString(error));
  }
  return {x_out, k_out, v_out};
}

// (grid, threads, dynamic shared memory bytes) of a launch of `variant` with `rows` rows.
std::tuple<int64_t, int64_t, int64_t> launch_info(int64_t variant, int64_t rows,
                                                  int64_t device_index) {
  const VariantInfo& info = variant_info(variant);
  TORCH_CHECK(rows >= 1 && rows <= MAX_ROWS,
              "lewm persistent prefix: needs 1 <= M <= 64 rows, got ", rows);
  const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
  const size_t smem = info.smem_bytes(static_cast<int>(rows));
  const int grid = cooperative_grid_size(static_cast<int>(device_index), variant, smem);
  return std::make_tuple(int64_t(grid), int64_t(info.threads), static_cast<int64_t>(smem));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &persistent_prefix_forward,
        "One LeWM prefix step (6 blocks) as one cooperative kernel: (x_out, k_full, v_full). "
        "Arguments: the 12 tensors, position, variant index, int64 timing buffer (empty = off)");
  m.def("launch_info", &launch_info,
        "(grid, threads, shared memory bytes) of a launch: (variant index, rows, device index)");
  std::vector<std::string> names(VARIANT_NAMES, VARIANT_NAMES + VARIANT_COUNT);
  m.attr("variant_names") = names;
  m.attr("timing_stamps") = STAMPS;
}
