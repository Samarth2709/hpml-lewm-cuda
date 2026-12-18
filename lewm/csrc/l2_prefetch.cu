// L2 prefetch of read-only weight ranges (I34, used by lewm/l2_prefetch.py).
//
// The kernel walks a list of (start address, bytes) ranges in order and asks for every `step`-byte chunk to be
// brought into L2. It never writes memory, so it cannot change any value the model computes, only what is in L2.
//
// Hints (same order as l2_prefetch.HINTS):
//   0 prefetch    prefetch.global.L2 [a]
//   1 evict_last  prefetch.global.L2::evict_last [a]                (sm_80+)
//   2 load        ld.global.cg.f32 r, [a]                           (L2 only; see `sink` below)
//   3 demote      applypriority.global.L2::evict_normal [a], 128    (step 128 only; undoes an evict_last prefetch)
//
// The grid is small (l2_prefetch.BLOCKS_PER_SM CTAs per SM) so it takes little compute from the main stream.
// Every CTA walks the ranges in order, so layer 0's weights are requested first.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace {

constexpr int HINT_PREFETCH = 0;
constexpr int HINT_EVICT_LAST = 1;
constexpr int HINT_LOAD = 2;
constexpr int HINT_DEMOTE = 3;
constexpr int NUM_HINTS = 4;

__device__ __forceinline__ void prefetch_l2(const char* address) {
  asm volatile("prefetch.global.L2 [%0];" : : "l"(address));
}

__device__ __forceinline__ void prefetch_l2_evict_last(const char* address) {
  asm volatile("prefetch.global.L2::evict_last [%0];" : : "l"(address));
}

// The address must be 128-byte aligned (the range starts are, and the host forces step 128).
__device__ __forceinline__ void demote_l2(const char* address) {
  asm volatile("applypriority.global.L2::evict_normal [%0], 128;" : : "l"(address));
}

__device__ __forceinline__ float load_l2(const char* address) {
  float value;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(value) : "l"(address));
  return value;
}

// ranges: [num_ranges, 2] int64 rows (start address, bytes); the starts are aligned to 128 bytes.
// sink: always nullptr from the host. The loaded values are summed and stored only if sink is set, so ptxas
// cannot drop the loads, yet nothing is written.
__global__ void l2_prefetch_kernel(const int64_t* ranges, int num_ranges, int hint, int step, float* sink) {
  int64_t first = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t stride = (int64_t)gridDim.x * blockDim.x;
  float loaded = 0.0f;
  for (int r = 0; r < num_ranges; ++r) {
    const char* start = reinterpret_cast<const char*>(ranges[2 * r]);
    int64_t bytes = ranges[2 * r + 1];
    int64_t chunks = (bytes + step - 1) / step;
    for (int64_t chunk = first; chunk < chunks; chunk += stride) {
      const char* address = start + chunk * step;
      if (hint == HINT_PREFETCH) {
        prefetch_l2(address);
      } else if (hint == HINT_EVICT_LAST) {
        prefetch_l2_evict_last(address);
      } else if (hint == HINT_DEMOTE) {
        demote_l2(address);
      } else {
        loaded += load_l2(address);
      }
    }
  }
  if (sink != nullptr) {
    sink[0] = loaded;
  }
}

}  // namespace

// Launch on the current CUDA stream (a side stream in the planner; captured like any kernel).
void prefetch(torch::Tensor ranges, int64_t hint, int64_t step, int64_t blocks, int64_t threads) {
  TORCH_CHECK(ranges.is_cuda(), "l2_prefetch: ranges must be a CUDA tensor");
  TORCH_CHECK(ranges.scalar_type() == torch::kInt64, "l2_prefetch: ranges must be int64");
  TORCH_CHECK(ranges.dim() == 2 && ranges.size(1) == 2, "l2_prefetch: ranges must be [n, 2]");
  TORCH_CHECK(ranges.is_contiguous(), "l2_prefetch: ranges must be contiguous");
  TORCH_CHECK(hint >= 0 && hint < NUM_HINTS, "l2_prefetch: unknown hint ", hint);
  TORCH_CHECK(step == 32 || step == 64 || step == 128, "l2_prefetch: step must be 32, 64 or 128, got ", step);
  TORCH_CHECK(hint != HINT_DEMOTE || step == 128, "l2_prefetch: the demote hint needs step 128, got ", step);
  TORCH_CHECK(blocks >= 1 && blocks <= 65535, "l2_prefetch: bad block count ", blocks);
  TORCH_CHECK(threads >= 32 && threads <= 1024 && threads % 32 == 0, "l2_prefetch: bad thread count ", threads);
  int num_ranges = (int)ranges.size(0);
  if (num_ranges == 0) {
    return;
  }
  const c10::cuda::CUDAGuard guard(ranges.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(ranges.get_device()).stream();
  float* sink = nullptr;  // the kernel never writes
  l2_prefetch_kernel<<<(int)blocks, (int)threads, 0, stream>>>(ranges.data_ptr<int64_t>(), num_ranges, (int)hint,
                                                               (int)step, sink);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prefetch", &prefetch, "L2 prefetch of [n, 2] (address, bytes) ranges on the current stream",
        py::arg("ranges"), py::arg("hint"), py::arg("step"), py::arg("blocks"), py::arg("threads"));
  std::vector<std::string> hint_names = {"prefetch", "evict_last", "load", "demote"};
  m.attr("hint_names") = hint_names;
}
