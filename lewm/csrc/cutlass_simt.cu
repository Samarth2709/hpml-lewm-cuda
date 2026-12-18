// CUTLASS 2.x FP32 SIMT GEMM candidates for lt_gemm's per-shape tuner (T09), and the same tiles with a fused
// bias + exact GELU epilogue (T10). Built and loaded by lewm/cutlass_gemm.py.
//
//   y [M, N] = x [M, K] @ w [N, K]^T (+ bias [N])        T09 kernels
//   y [M, N] = GELU(x [M, K] @ w [N, K]^T + bias [N])    T10 kernels
//
// Strict FP32: OpClassSimt, instruction shape 1x1x1, OpMultiplyAdd on float. One FP32 FMA per step, the same math
// as cuBLAS's SIMT SGEMM. No tensor cores; the static_asserts in `candidate` check this at compile time.
//
// Layouts (CUTLASS computes D [M, N] = A [M, K] * B [K, N] + C):
//   A = x    row-major, lda = x.stride(0) >= K, so a row-strided slice is read in place. Alignment 1 (single
//            float loads), so any row stride works.
//   B = w^T  w row-major [N, K] is column-major [K, N] with leading dimension K.
//   D = y    row-major, leading dimension N.
//   C        with a bias: the bias with leading dimension 0 (C(m, n) = bias[n]) and beta = 1, so the bias is added
//            with one rounding like a cuBLAS bias GEMM. Without a bias: C = y with beta = 0 (never read).
//
// GELU epilogue: CUTLASS 3.5.1's GELU<float> is 0.5f * x * (1 + erff(x * sqrt(2) / 2)), the same formula as
// F.gelu(approximate='none'). GELU kernels have no split-K, so the epilogue runs once on the full K sum.
//
// Split-K: T09 kernels use SplitKSerial. Slices of one output tile take turns through an int semaphore per tile
// in a workspace that Python registers once per device (outside capture). The GEMM zeroes it with
// cudaMemsetAsync on the current stream, so graph capture records the memset too.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/version.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/thread/linear_combination_generic.h"
#include "cutlass/epilogue/thread/scale_type.h"

namespace {

using LayoutX = cutlass::layout::RowMajor;     // A = x [M, K]
using LayoutW = cutlass::layout::ColumnMajor;  // B = w^T [K, N] (w row-major [N, K])
using LayoutY = cutlass::layout::RowMajor;     // C / D = y [M, N]

// D = alpha * accumulator + beta * C on one float at a time (SIMT epilogues work on scalars).
using EpilogueOp = cutlass::epilogue::thread::LinearCombination<float, 1, float, float>;

// T10: D = GELU(alpha * accumulator + beta * C) with the exact erf GELU functor. This is what
// LinearCombinationGELU<float, 1, float, float> expands to, written out so the functor is visible.
using GeluEpilogueOp = cutlass::epilogue::thread::LinearCombinationGeneric<
    cutlass::epilogue::thread::GELU, float, 1, float, float, cutlass::epilogue::thread::ScaleType::Default,
    cutlass::FloatRoundStyle::round_to_nearest, true>;

using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

// One FP32 SIMT kernel: threadblock tile TileM x TileN x TileK, warp tile WarpM x WarpN x WarpK, `Stages` cp.async
// pipeline stages (the sm80 multistage SIMT main loop), alignment 1 for x and w. Epilogue: EpilogueOp (T09) or
// GeluEpilogueOp (T10). SplitKSerial: split-K serial supported (T09 kernels) or not (T10 GELU kernels).
template <int TileM, int TileN, int TileK, int WarpM, int WarpN, int WarpK, int Stages,
          typename Epilogue = EpilogueOp, bool SplitKSerial = true>
using SimtGemm = cutlass::gemm::device::Gemm<
    float, LayoutX,
    float, LayoutW,
    float, LayoutY,
    float,
    cutlass::arch::OpClassSimt,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<TileM, TileN, TileK>,
    cutlass::gemm::GemmShape<WarpM, WarpN, WarpK>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    Epilogue,
    Swizzle,
    Stages,
    1,     // alignment of x (elements)
    1,     // alignment of w (elements)
    SplitKSerial,
    cutlass::arch::OpMultiplyAdd>;

// Everything one GEMM call needs.
struct Problem {
  int m = 0;
  int n = 0;
  int k = 0;
  const float* x = nullptr;
  int64_t lda = 0;
  const float* w = nullptr;
  int64_t ldb = 0;
  const float* bias = nullptr;  // nullptr: no bias
  float* y = nullptr;
  int64_t ldd = 0;
  int split_k = 1;
  void* workspace = nullptr;
  cudaStream_t stream = nullptr;
};

template <typename Gemm>
typename Gemm::Arguments make_arguments(const Problem& p) {
  cutlass::gemm::GemmCoord size(p.m, p.n, p.k);
  typename Gemm::TensorRefA ref_x(p.x, LayoutX(p.lda));
  typename Gemm::TensorRefB ref_w(p.w, LayoutW(p.ldb));
  typename Gemm::TensorRefD ref_y(p.y, LayoutY(p.ldd));
  // Without a bias, C is y with beta = 0 (not read). With a bias, C is the bias with leading dimension 0.
  const float* c_ptr = p.y;
  int64_t ldc = p.ldd;
  float beta = 0.0f;
  if (p.bias != nullptr) {
    c_ptr = p.bias;
    ldc = 0;
    beta = 1.0f;
  }
  typename Gemm::TensorRefC ref_c(c_ptr, LayoutY(ldc));
  // LinearCombination and LinearCombinationGeneric (GELU) both take (alpha, beta).
  typename Gemm::EpilogueOutputOp::Params epilogue(1.0f, beta);
  return typename Gemm::Arguments(size, ref_x, ref_w, ref_c, ref_y, epilogue, p.split_k);
}

template <typename Gemm>
cutlass::Status run_gemm(const Problem& p) {
  typename Gemm::Arguments args = make_arguments<Gemm>(p);
  cutlass::Status status = Gemm::can_implement(args);
  if (status != cutlass::Status::kSuccess) {
    return status;
  }
  Gemm gemm;
  // With split_k > 1 this zeroes the semaphores in the workspace on the stream (cudaMemsetAsync).
  status = gemm.initialize(args, p.workspace, p.stream);
  if (status != cutlass::Status::kSuccess) {
    return status;
  }
  return gemm.run(p.stream);
}

template <typename Gemm>
size_t gemm_workspace_bytes(int m, int n, int k, int split_k) {
  Problem p;
  p.m = m;
  p.n = n;
  p.k = k;
  p.lda = k;
  p.ldb = k;
  p.ldd = n;
  p.split_k = split_k;
  return Gemm::get_workspace_size(make_arguments<Gemm>(p));
}

struct Candidate {
  int tile_m = 0;
  int tile_n = 0;
  int tile_k = 0;
  int warp_m = 0;
  int warp_n = 0;
  int warp_k = 0;
  int stages = 0;
  int split_k = 1;
  int threads = 0;
  int64_t smem_bytes = 0;
  cutlass::Status (*run)(const Problem&) = nullptr;
  size_t (*workspace)(int, int, int, int) = nullptr;
};

// The table row of one kernel type. Every kernel (T09 and T10) goes through these strict-FP32 checks.
template <typename Gemm>
Candidate make_candidate(int split_k) {
  // Strict FP32: SIMT FP32 multiply-add on float inputs, float accumulator, float output.
  static_assert(std::is_same<typename Gemm::OperatorClass, cutlass::arch::OpClassSimt>::value,
                "only SIMT kernels (no tensor cores)");
  static_assert(std::is_same<typename Gemm::Operator, cutlass::arch::OpMultiplyAdd>::value,
                "only the plain FP32 multiply-add");
  static_assert(std::is_same<typename Gemm::ElementA, float>::value, "x must be float");
  static_assert(std::is_same<typename Gemm::ElementB, float>::value, "w must be float");
  static_assert(std::is_same<typename Gemm::ElementC, float>::value, "y must be float");
  static_assert(std::is_same<typename Gemm::ElementAccumulator, float>::value, "the accumulator must be float");
  Candidate c;
  c.tile_m = Gemm::ThreadblockShape::kM;
  c.tile_n = Gemm::ThreadblockShape::kN;
  c.tile_k = Gemm::ThreadblockShape::kK;
  c.warp_m = Gemm::WarpShape::kM;
  c.warp_n = Gemm::WarpShape::kN;
  c.warp_k = Gemm::WarpShape::kK;
  c.stages = Gemm::kStages;
  c.split_k = split_k;
  c.threads = Gemm::GemmKernel::kThreadCount;
  c.smem_bytes = static_cast<int64_t>(sizeof(typename Gemm::GemmKernel::SharedStorage));
  c.run = &run_gemm<Gemm>;
  c.workspace = &gemm_workspace_bytes<Gemm>;
  return c;
}

// A T09 kernel: bias epilogue, split-K serial supported.
template <int TileM, int TileN, int TileK, int WarpM, int WarpN, int WarpK, int Stages>
Candidate candidate(int split_k) {
  using Gemm = SimtGemm<TileM, TileN, TileK, WarpM, WarpN, WarpK, Stages>;
  return make_candidate<Gemm>(split_k);
}

// A T10 kernel: the same tiles with the bias + exact GELU epilogue and no split-K.
template <int TileM, int TileN, int TileK, int WarpM, int WarpN, int WarpK, int Stages>
Candidate gelu_kernel() {
  using Gemm = SimtGemm<TileM, TileN, TileK, WarpM, WarpN, WarpK, Stages, GeluEpilogueOp, false>;
  return make_candidate<Gemm>(1);
}

// The candidate table in index order: candidate<tile M, N, K, warp M, N, K, stages>(split-K slices).
// lewm/cutlass_gemm.py KERNEL_TABLE lists the same rows (checked at load). The tiles are CUTLASS's own sm80 SIMT
// SGEMM configurations (cutlass_library GenerateSM80_Simt_f32). Rows with split_k > 1 reuse an earlier tile.
const std::vector<Candidate>& table() {
  static const std::vector<Candidate> kernels = {
      candidate<256, 128, 8, 64, 64, 8, 4>(1),
      candidate<128, 256, 8, 64, 64, 8, 4>(1),
      candidate<128, 128, 8, 32, 64, 8, 4>(1),
      candidate<128, 128, 8, 32, 64, 8, 5>(1),
      candidate<64, 128, 8, 32, 64, 8, 5>(1),
      candidate<128, 64, 8, 64, 32, 8, 5>(1),
      candidate<64, 64, 8, 32, 64, 8, 5>(1),
      candidate<128, 32, 8, 64, 32, 8, 5>(1),
      candidate<128, 128, 8, 32, 64, 8, 4>(2),
      candidate<128, 64, 8, 64, 32, 8, 5>(2),
      candidate<64, 64, 8, 32, 64, 8, 5>(2),
      candidate<64, 64, 8, 32, 64, 8, 5>(4),
  };
  return kernels;
}

// T10: the GELU-epilogue kernels in index order (the tiles of table() rows 0, 1, 2, 4, 5 and 6).
// lewm/cutlass_gemm.py GELU_KERNEL_TABLE lists the same rows (checked at load).
const std::vector<Candidate>& gelu_table() {
  static const std::vector<Candidate> kernels = {
      gelu_kernel<256, 128, 8, 64, 64, 8, 4>(),
      gelu_kernel<128, 256, 8, 64, 64, 8, 4>(),
      gelu_kernel<128, 128, 8, 32, 64, 8, 4>(),
      gelu_kernel<64, 128, 8, 32, 64, 8, 5>(),
      gelu_kernel<128, 64, 8, 64, 32, 8, 5>(),
      gelu_kernel<64, 64, 8, 32, 64, 8, 5>(),
  };
  return kernels;
}

// The epilogue argument of cutlass_linear (the values of lewm/lt_gemm.py EPILOGUE_AUTO and EPILOGUE_GELU_BIAS).
constexpr int64_t kEpilogueAuto = -1;     // a table() kernel: y = x @ w^T (+ bias)
constexpr int64_t kEpilogueGeluBias = 2;  // a gelu_table() kernel: y = GELU(x @ w^T + bias)

std::mutex g_mutex;
std::map<int64_t, void*> g_workspace_ptr;     // device index -> split-K workspace pointer (owned by Python)
std::map<int64_t, size_t> g_workspace_bytes;  // device index -> workspace size

void check_device_index(int64_t device) {
  TORCH_CHECK(device >= 0 && device < c10::cuda::device_count(), "cutlass_linear: bad CUDA device index ", device);
}

// Kernel `index` of table() (gelu = false) or of gelu_table() (gelu = true).
const Candidate& candidate_at(int64_t index, bool gelu) {
  const std::vector<Candidate>& kernels = gelu ? gelu_table() : table();
  int64_t count = static_cast<int64_t>(kernels.size());
  const char* which = gelu ? "GELU kernel" : "kernel";
  TORCH_CHECK(index >= 0 && index < count, "cutlass_linear: ", which, " index ", index, " out of range [0, ", count,
              ")");
  return kernels[static_cast<size_t>(index)];
}

std::pair<void*, size_t> workspace_for(int64_t device) {
  std::lock_guard<std::mutex> lock(g_mutex);
  auto found = g_workspace_ptr.find(device);
  TORCH_CHECK(found != g_workspace_ptr.end(), "cutlass_linear: no split-K workspace for CUDA device ", device,
              " (cutlass_gemm.ensure_workspace must run first, outside CUDA graph capture)");
  return {found->second, g_workspace_bytes[device]};
}

py::list triple(int a, int b, int c) {
  py::list out;
  out.append(a);
  out.append(b);
  out.append(c);
  return out;
}

int to_int(int64_t value, const char* name) {
  TORCH_CHECK(value > 0 && value <= std::numeric_limits<int>::max(), "cutlass_linear: ", name, " = ", value,
              " is out of range");
  return static_cast<int>(value);
}

// The rows of a kernel table as Python dicts.
py::list describe_table(const std::vector<Candidate>& kernels) {
  py::list out;
  for (size_t i = 0; i < kernels.size(); ++i) {
    const Candidate& c = kernels[i];
    py::dict info;
    info["index"] = static_cast<int64_t>(i);
    info["tile"] = triple(c.tile_m, c.tile_n, c.tile_k);
    info["warp"] = triple(c.warp_m, c.warp_n, c.warp_k);
    info["stages"] = c.stages;
    info["split_k"] = c.split_k;
    info["threads"] = c.threads;
    info["smem_bytes"] = c.smem_bytes;
    out.append(info);
  }
  return out;
}

}  // namespace

py::list candidates() {
  return describe_table(table());
}

py::list gelu_candidates() {
  return describe_table(gelu_table());
}

// Register the split-K workspace of `device` (a contiguous uint8 CUDA tensor). Python keeps the tensor alive; this
// side only stores its pointer and size.
void set_workspace(int64_t device, const at::Tensor& workspace) {
  check_device_index(device);
  TORCH_CHECK(workspace.is_cuda() && workspace.get_device() == device, "set_workspace: needs a tensor on device ",
              device);
  TORCH_CHECK(workspace.scalar_type() == at::kByte && workspace.is_contiguous(),
              "set_workspace: needs a contiguous uint8 tensor");
  std::lock_guard<std::mutex> lock(g_mutex);
  g_workspace_ptr[device] = workspace.data_ptr();
  g_workspace_bytes[device] = static_cast<size_t>(workspace.numel());
}

int64_t workspace_bytes(int64_t M, int64_t N, int64_t K, int64_t index) {
  const Candidate& kernel = candidate_at(index, false);
  int m = to_int(M, "M");
  int n = to_int(N, "N");
  int k = to_int(K, "K");
  return static_cast<int64_t>(kernel.workspace(m, n, k, kernel.split_k));
}

// y = x @ w^T (+ bias) with candidate `index` (epilogue -1), or y = GELU(x @ w^T + bias) with GELU kernel `index`
// (epilogue 2, T10). x [M, K] needs a contiguous inner dimension and a row stride >= K to be read in place (else it
// is copied to a contiguous tensor). w [N, K] contiguous; bias [N] contiguous, or an empty tensor for no bias (not
// with the GELU epilogue). Runs on the current CUDA stream and allocates only the output.
at::Tensor cutlass_linear(const at::Tensor& x_in, const at::Tensor& w, const at::Tensor& bias, int64_t index,
                          int64_t epilogue) {
  TORCH_CHECK(epilogue == kEpilogueAuto || epilogue == kEpilogueGeluBias, "cutlass_linear: epilogue must be ",
              kEpilogueAuto, " (bias) or ", kEpilogueGeluBias, " (bias + GELU), got ", epilogue);
  bool gelu = epilogue == kEpilogueGeluBias;
  TORCH_CHECK(x_in.is_cuda(), "cutlass_linear: x must be a CUDA tensor");
  TORCH_CHECK(x_in.scalar_type() == at::kFloat, "cutlass_linear: x must be float32");
  TORCH_CHECK(x_in.dim() == 2, "cutlass_linear: x must be 2-D, got ", x_in.dim(), "-D");
  TORCH_CHECK(w.is_cuda() && w.get_device() == x_in.get_device(), "cutlass_linear: w must be on x's device");
  TORCH_CHECK(w.scalar_type() == at::kFloat, "cutlass_linear: w must be float32");
  TORCH_CHECK(w.dim() == 2 && w.is_contiguous(), "cutlass_linear: w must be a contiguous 2-D tensor");
  int64_t M = x_in.size(0);
  int64_t K = x_in.size(1);
  int64_t N = w.size(0);
  TORCH_CHECK(w.size(1) == K, "cutlass_linear: x is [", M, ", ", K, "] but w is [", N, ", ", w.size(1), "]");
  int m = to_int(M, "M");
  int n = to_int(N, "N");
  int k = to_int(K, "K");
  const Candidate& kernel = candidate_at(index, gelu);

  // Read x in place when CUTLASS can: rows contiguous, row stride >= K (a single row needs no row stride).
  at::Tensor x = x_in;
  int64_t lda = x.stride(0);
  bool inner_ok = x.stride(1) == 1 || K == 1;
  if (M == 1) {
    lda = K;
  }
  if (!inner_ok || lda < K) {
    x = x_in.contiguous();
    lda = K;
  }

  bool has_bias = bias.numel() > 0;
  TORCH_CHECK(has_bias || !gelu, "cutlass_linear: the GELU epilogue needs a bias");
  if (has_bias) {
    TORCH_CHECK(bias.is_cuda() && bias.get_device() == x.get_device(), "cutlass_linear: bias must be on x's device");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "cutlass_linear: bias must be float32");
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == N && bias.is_contiguous(),
                "cutlass_linear: bias must be a contiguous [", N, "] tensor");
  }

  int64_t device = x.get_device();
  c10::cuda::CUDAGuard guard(x.device());
  void* workspace = nullptr;
  if (kernel.split_k > 1) {
    size_t need = kernel.workspace(m, n, k, kernel.split_k);
    std::pair<void*, size_t> registered = workspace_for(device);
    TORCH_CHECK(need <= registered.second, "cutlass_linear: kernel ", index, " needs a ", need,
                "-byte split-K workspace, the registered one has ", registered.second, " bytes");
    workspace = registered.first;
  }
  at::Tensor y = at::empty({M, N}, x.options().memory_format(at::MemoryFormat::Contiguous));

  Problem p;
  p.m = m;
  p.n = n;
  p.k = k;
  p.x = x.data_ptr<float>();
  p.lda = lda;
  p.w = w.data_ptr<float>();
  p.ldb = K;
  if (has_bias) {
    p.bias = bias.data_ptr<float>();
  }
  p.y = y.data_ptr<float>();
  p.ldd = N;
  p.split_k = kernel.split_k;
  p.workspace = workspace;
  p.stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
  cutlass::Status status = kernel.run(p);
  const char* which = gelu ? "GELU kernel " : "kernel ";
  TORCH_CHECK(status == cutlass::Status::kSuccess, "cutlass_linear: ", which, index, " failed for M=", M, " N=", N,
              " K=", K, ": ", cutlass::cutlassGetStatusString(status));
  return y;
}

int64_t candidate_count() {
  return static_cast<int64_t>(table().size());
}

int64_t gelu_candidate_count() {
  return static_cast<int64_t>(gelu_table().size());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("candidates", &candidates, "The CUTLASS SIMT candidates in index order (list of dicts)");
  m.def("candidate_count", &candidate_count, "How many candidates the table has");
  m.def("gelu_candidates", &gelu_candidates, "T10: the GELU-epilogue kernels in index order (list of dicts)");
  m.def("gelu_candidate_count", &gelu_candidate_count, "T10: how many GELU-epilogue kernels the table has");
  m.def("set_workspace", &set_workspace, "Register the split-K workspace: (device index, uint8 CUDA tensor)");
  m.def("workspace_bytes", &workspace_bytes, "Split-K workspace bytes of one problem: (M, N, K, kernel index)");
  m.def("cutlass_linear", &cutlass_linear,
        "y = x @ w^T (+ bias) with one candidate (epilogue -1), or y = GELU(x @ w^T + bias) with one GELU kernel "
        "(epilogue 2): (x [M, K] (row stride >= K), w [N, K], bias [N] or empty, index, epilogue)");
  m.attr("operator_class") = "OpClassSimt";
  m.attr("math_operator") = "OpMultiplyAdd";
  m.attr("element") = "float32";
  m.attr("arch_tag") = "Sm80";
  m.attr("gelu_functor") = "cutlass::epilogue::thread::GELU";
  m.attr("cutlass_version") = std::to_string(CUTLASS_MAJOR) + "." + std::to_string(CUTLASS_MINOR) + "." +
                              std::to_string(CUTLASS_PATCH);
}
