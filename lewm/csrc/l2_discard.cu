// L2 discard of dead intermediates (T26, used by lewm/l2_discard.py).
//
// Each thread discards 128-byte L2 lines (grid-stride) with `discard.global.L2 [a], 128;` (sm_80+). This drops
// the line from L2 without writing it back to DRAM, so a later read of those bytes is undefined. The host only
// passes whole lines inside a dead tensor (every reader is ordered before this launch); partial first and last
// lines are dropped by l2_discard.whole_line_range. No value a later kernel reads changes; only DRAM write-back
// of dirty lines is saved.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int64_t LINE_BYTES = 128;

// The address must be 128-byte aligned (the host checks it).
__device__ __forceinline__ void discard_line(char* address) {
  asm volatile("discard.global.L2 [%0], 128;" : : "l"(address) : "memory");
}

// first: the first whole line (128-byte aligned); lines: the number of whole lines from there.
__global__ void l2_discard_kernel(char* first, int64_t lines) {
  int64_t line = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t stride = (int64_t)gridDim.x * blockDim.x;
  while (line < lines) {
    discard_line(first + line * LINE_BYTES);
    line += stride;
  }
}

}  // namespace

// Launch on the current CUDA stream of `device_index` (captured like any kernel inside a CUDA graph).
void discard(int64_t first, int64_t lines, int64_t device_index, int64_t blocks, int64_t threads) {
  TORCH_CHECK(first % LINE_BYTES == 0, "l2_discard: the first line address must be 128-byte aligned, got ", first);
  TORCH_CHECK(lines >= 0, "l2_discard: bad line count ", lines);
  TORCH_CHECK(device_index >= 0, "l2_discard: bad device index ", device_index);
  TORCH_CHECK(blocks >= 1 && blocks <= 65535, "l2_discard: bad block count ", blocks);
  TORCH_CHECK(threads >= 32 && threads <= 1024 && threads % 32 == 0, "l2_discard: bad thread count ", threads);
  if (lines == 0) {
    return;
  }
  const c10::cuda::CUDAGuard guard((c10::DeviceIndex)device_index);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream((c10::DeviceIndex)device_index).stream();
  char* start = reinterpret_cast<char*>(first);
  l2_discard_kernel<<<(int)blocks, (int)threads, 0, stream>>>(start, lines);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("discard", &discard, "discard.global.L2 of `lines` whole 128-byte lines from `first` on the current stream",
        py::arg("first"), py::arg("lines"), py::arg("device_index"), py::arg("blocks"), py::arg("threads"));
  m.attr("line_bytes") = LINE_BYTES;
}
