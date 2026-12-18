// cuBLASLt FP32 linear layer with an explicit algorithm per GEMM shape (I08). Built and tuned by lewm/lt_gemm.py,
// which wraps lt_linear as the custom op lewm::lt_linear.
//
//   y [M, N] = x [M, K] @ w [N, K]^T (+ bias [N])      all FP32, row-major
//
// Strict FP32: every matmul descriptor uses CUBLAS_COMPUTE_32F (never TF32), scale type CUDA_R_32F, and FP32
// A / B / C / D.
//
// Row-major trick: cuBLASLt is column-major, and row-major y [M, N] is column-major y^T [N, M] = w * x^T. So
// A = w (TRANSA = T), B = x (TRANSB = N), C = D = y, and the cuBLASLt problem is m = N, n = M, k = K (the same "TN"
// GEMM torch runs for F.linear). CUBLASLT_EPILOGUE_BIAS adds bias[i] to row i of D, i.e. bias[n] to column n of y.
//
// Epilogue modes (I14): 0 none, 1 bias, 2 bias + GELU. cuBLASLt's GELU may be the tanh approximation, so
// lt_gemm.gelu_gate checks it against the exact erf GELU before mode 2 is used.
//
// Entry points:
//   set_workspace                 register the persistent workspace (allocated once in Python)
//   lt_candidates                 up to 64 heuristic algorithms per (device, shape, epilogue), stored in a host table;
//                                 later calls pass only an index into that table
//   lt_linear                     one GEMM with algorithm `index` (contiguous x)
//   lt_linear_rows                the same for a row-strided x, leading dimension x.stride(0) (I17)
//   lt_linear_out                 the bias GEMM written into a given strided output view, no allocation (I53)
//   lt_candidates_exhaustive      heuristic candidates plus hand-built configurations (algorithm id x tile x stages x
//                                 split-K x reduction x swizzle x custom option) that cublasLtMatmulAlgoCheck accepts
//                                 and that are plain FP32 (I18, I19)
//   lt_candidates_partials        candidates of the strided-batched K-slice partials GEMM (I26)
//   lt_linear_partials            out[s] = x[:, s*k:(s+1)*k] @ w[:, s*k:(s+1)*k]^T as one batched GEMM, no bias (I26)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>

#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr int MAX_CANDIDATES = 64;
// Every pointer passed to cuBLASLt is at least this aligned (lt_linear copies a tensor that is not),
// and the heuristic is told so (CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_*_BYTES).
constexpr int MIN_ALIGNMENT = 16;

constexpr int64_t EPILOGUE_AUTO = -1;  // lt_linear only: EPILOGUE_BIAS with a bias, else EPILOGUE_NONE
constexpr int64_t EPILOGUE_NONE = 0;
constexpr int64_t EPILOGUE_BIAS = 1;
constexpr int64_t EPILOGUE_GELU_BIAS = 2;

// (device index, M, N, K, epilogue)
using ShapeKey = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>;

struct Candidate {
  cublasLtMatmulAlgo_t algo;
  size_t workspace_bytes;
  float waves;
};

// I18 exhaustive search.
constexpr int MAX_ALGO_IDS = 256;              // size of the cublasLtMatmulAlgoGetIds buffer
constexpr int64_t MAX_CHECKS = 20000;          // default cap of cublasLtMatmulAlgoCheck calls per list (I18)
constexpr int64_t RETIRE_AFTER = 2000;         // even order (I19): an id stops after this many failed checks in a row
constexpr uint64_t SAMPLE_SEED = 20261128ULL;  // seed of the deterministic sampling order
const int32_t SPLITK_VALUES[] = {1, 2, 3, 4, 6, 8, 12, 16};
const uint32_t SPLIT_REDUCTIONS[] = {CUBLASLT_REDUCTION_SCHEME_INPLACE, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE,
                                     CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE};

// What lt_candidates_exhaustive did for one list.
struct ExhaustiveStats {
  std::vector<int> algo_ids;      // ids from cublasLtMatmulAlgoGetIds that cublasLtMatmulAlgoInit accepted
  std::vector<int64_t> added_per_id;  // hand-built configurations added per id (same order as algo_ids)
  int64_t max_checks = 0;         // the cap of cublasLtMatmulAlgoCheck calls of this list
  bool even = false;              // I19 order: the ids take turns by added configuration
  int64_t combinations = 0;       // size of the whole configuration space
  int64_t checked = 0;            // configurations given to cublasLtMatmulAlgoCheck (or failing to configure)
  int64_t configure_failed = 0;   // cublasLtMatmulAlgoConfigSetAttribute refused a value
  int64_t check_failed = 0;       // cublasLtMatmulAlgoCheck refused the configuration
  int64_t workspace_too_big = 0;  // needs more workspace than we have
  int64_t misaligned = 0;         // needs more than MIN_ALIGNMENT bytes of alignment
  int64_t not_fp32 = 0;           // a tensor-core or reduced-precision implementation (never kept)
  int64_t duplicates = 0;         // the same configuration as a candidate already in the list
  int64_t heuristic_repeats = 0;  // heuristic candidates left out: an earlier one has the same configuration
  int64_t retired = 0;            // even order: ids stopped after RETIRE_AFTER failed checks in a row
  int64_t added = 0;              // hand-built configurations in the list
};

std::mutex g_mutex;
std::map<ShapeKey, std::vector<Candidate>> g_candidates;
std::map<ShapeKey, size_t> g_heuristic_count;  // how many of an entry's candidates came from the heuristic
std::map<int64_t, void*> g_workspace_ptr;      // device index -> workspace pointer (owned by Python)
std::map<int64_t, size_t> g_workspace_bytes;   // device index -> workspace size
int64_t g_aligned_copies = 0;                  // inputs that lt_linear had to copy for alignment

void check_cublas(cublasStatus_t status, const char* what) {
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "lt_linear: ", what, " failed with cuBLAS status ",
              static_cast<int>(status));
}

void check_epilogue(int64_t epilogue) {
  TORCH_CHECK(epilogue == EPILOGUE_NONE || epilogue == EPILOGUE_BIAS || epilogue == EPILOGUE_GELU_BIAS,
              "lt_linear: epilogue must be 0 (none), 1 (bias) or 2 (gelu_bias), got ", epilogue);
}

// The cuBLASLt epilogue of a mode (EPILOGUE_NONE has none: the descriptor keeps its default).
cublasLtEpilogue_t cublaslt_epilogue(int64_t epilogue) {
  if (epilogue == EPILOGUE_GELU_BIAS) {
    return CUBLASLT_EPILOGUE_GELU_BIAS;
  }
  return CUBLASLT_EPILOGUE_BIAS;
}

// I26: make `layout` a strided batch of `count` matrices, `offset` elements apart.
void set_batch(cublasLtMatrixLayout_t layout, int32_t count, int64_t offset) {
  check_cublas(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)),
               "set BATCH_COUNT");
  check_cublas(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &offset,
                                                sizeof(offset)),
               "set STRIDED_BATCH_OFFSET");
}

// The cuBLASLt descriptors of one problem. They are host-side objects: they are created for each call
// and destroyed when the call returns (the launched kernel does not keep them).
struct Problem {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t c = nullptr;

  // M, N, K in the torch sense (x [M, K], w [N, K], y [M, N]). epilogue: EPILOGUE_NONE / _BIAS /
  // _GELU_BIAS. bias may be nullptr even with a bias epilogue (the heuristic query only needs the type).
  // ldb: the row stride of x in elements (I17 lt_linear_rows); -1 (the default) means K (contiguous x).
  // The one matmul descriptor of every problem: strict FP32 compute and scale type, TRANSA = T, TRANSB = N.
  void create_op() {
    check_cublas(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescCreate");
    cublasOperation_t trans_a = CUBLAS_OP_T;
    cublasOperation_t trans_b = CUBLAS_OP_N;
    check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)),
                 "set TRANSA");
    check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)),
                 "set TRANSB");
  }

  // ldc (I53 lt_linear_out): the row stride of y in elements; -1 (the default) means N (a contiguous y).
  void init(int64_t M, int64_t N, int64_t K, int64_t epilogue, const float* bias, int64_t ldb = -1,
            int64_t ldc = -1) {
    create_op();
    if (epilogue != EPILOGUE_NONE) {
      cublasLtEpilogue_t mode = cublaslt_epilogue(epilogue);
      check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &mode, sizeof(mode)),
                   "set EPILOGUE");
      if (bias != nullptr) {
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)),
                     "set BIAS_POINTER");
      }
    }
    // A = w: column-major [K, N], leading dimension K.
    check_cublas(cublasLtMatrixLayoutCreate(&a, CUDA_R_32F, K, N, K), "layout A");
    // B = x: column-major [K, M], leading dimension K (or the row stride ldb of a row-strided x).
    if (ldb < 0) {
      ldb = K;
    }
    check_cublas(cublasLtMatrixLayoutCreate(&b, CUDA_R_32F, K, M, ldb), "layout B");
    // C = D = y: column-major [N, M], leading dimension N (or the row stride ldc of a strided y).
    if (ldc < 0) {
      ldc = N;
    }
    check_cublas(cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, N, M, ldc), "layout C");
  }

  // I26 lt_linear_partials: S = splits strided batches, no bias, no epilogue. With k = K / S, batch s is
  //   out[s] [M, N] = x[:, s*k:(s+1)*k] @ w[:, s*k:(s+1)*k]^T
  // in the same column-major trick as init: A = w slice (column-major [k, N], leading dimension K, batch offset k),
  // B = x slice (column-major [k, M], leading dimension ldb = row stride of x, batch offset k), C = D = out[s]
  // (column-major [N, M], leading dimension N, batch offset M * N: the output [S, M, N] is contiguous).
  void init_partials(int64_t M, int64_t N, int64_t K, int64_t splits, int64_t ldb) {
    int64_t k = K / splits;
    int32_t count = static_cast<int32_t>(splits);
    create_op();  // no epilogue
    check_cublas(cublasLtMatrixLayoutCreate(&a, CUDA_R_32F, k, N, K), "layout A (partials)");
    set_batch(a, count, k);
    check_cublas(cublasLtMatrixLayoutCreate(&b, CUDA_R_32F, k, M, ldb), "layout B (partials)");
    set_batch(b, count, k);
    check_cublas(cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, N, M, N), "layout C (partials)");
    set_batch(c, count, M * N);
  }

  ~Problem() {
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (a != nullptr) cublasLtMatrixLayoutDestroy(a);
    if (op != nullptr) cublasLtMatmulDescDestroy(op);
  }
};

// One algorithm configuration attribute as an int64 (-1 when it cannot be read).
template <typename T>
int64_t algo_attribute(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attribute) {
  T value = 0;
  size_t written = 0;
  cublasStatus_t status = cublasLtMatmulAlgoConfigGetAttribute(&algo, attribute, &value, sizeof(value), &written);
  if (status != CUBLAS_STATUS_SUCCESS) {
    return -1;
  }
  return static_cast<int64_t>(value);
}

py::dict describe(const Candidate& candidate, int64_t index) {
  const cublasLtMatmulAlgo_t& algo = candidate.algo;
  py::dict info;
  info["index"] = index;
  info["algo_id"] = algo_attribute<int32_t>(algo, CUBLASLT_ALGO_CONFIG_ID);
  info["tile"] = algo_attribute<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_TILE_ID);
  info["stages"] = algo_attribute<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_STAGES_ID);
  info["splitk"] = algo_attribute<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM);
  info["reduction"] = algo_attribute<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME);
  info["swizzle"] = algo_attribute<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING);
  info["custom"] = algo_attribute<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION);
  info["workspace_bytes"] = static_cast<int64_t>(candidate.workspace_bytes);
  info["waves"] = candidate.waves;
  return info;
}

void check_device_index(int64_t device) {
  TORCH_CHECK(device >= 0 && device < c10::cuda::device_count(), "lt_linear: bad CUDA device index ", device);
}

// The workspace of `device`: (pointer, bytes). set_workspace must have been called.
std::pair<void*, size_t> workspace_for(int64_t device) {
  std::lock_guard<std::mutex> lock(g_mutex);
  auto found = g_workspace_ptr.find(device);
  TORCH_CHECK(found != g_workspace_ptr.end(), "lt_linear: no workspace for CUDA device ", device,
              " (lt_gemm.ensure_workspace must run first, outside CUDA graph capture)");
  return {found->second, g_workspace_bytes[device]};
}

bool is_aligned(const at::Tensor& tensor) {
  uintptr_t address = reinterpret_cast<uintptr_t>(tensor.data_ptr());
  return address % MIN_ALIGNMENT == 0;
}

// `tensor`, or an aligned copy when its data pointer is not MIN_ALIGNMENT-aligned (a view with an
// odd storage offset). New allocations of the caching allocator are always aligned.
at::Tensor aligned(const at::Tensor& tensor) {
  if (is_aligned(tensor)) {
    return tensor;
  }
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_aligned_copies += 1;
  }
  return tensor.clone(at::MemoryFormat::Contiguous);
}

void check_matrix(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), "lt_linear: ", name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == at::kFloat, "lt_linear: ", name, " must be float32");
  TORCH_CHECK(tensor.dim() == 2, "lt_linear: ", name, " must be 2-D, got ", tensor.dim(), "-D");
  TORCH_CHECK(tensor.is_contiguous(), "lt_linear: ", name, " must be contiguous");
}

}  // namespace

// Register the persistent workspace of `device` (a contiguous uint8 CUDA tensor). Python keeps the
// tensor alive for the whole process; this side only stores its pointer and size.
void set_workspace(int64_t device, const at::Tensor& workspace) {
  check_device_index(device);
  TORCH_CHECK(workspace.is_cuda() && workspace.get_device() == device, "set_workspace: needs a tensor on device ",
              device);
  TORCH_CHECK(workspace.scalar_type() == at::kByte && workspace.is_contiguous(),
              "set_workspace: needs a contiguous uint8 tensor");
  TORCH_CHECK(is_aligned(workspace), "set_workspace: the workspace must be aligned");
  std::lock_guard<std::mutex> lock(g_mutex);
  g_workspace_ptr[device] = workspace.data_ptr();
  g_workspace_bytes[device] = static_cast<size_t>(workspace.numel());
}

// Ask the cuBLASLt heuristic for up to MAX_CANDIDATES algorithms of one (shape, epilogue) and store the
// usable ones (state success, workspace fits) in the table. A key that is already in the table keeps its
// candidates, so the indices stay valid. Returns the descriptions, in table order.
py::list lt_candidates(int64_t M, int64_t N, int64_t K, int64_t epilogue, int64_t device) {
  check_device_index(device);
  check_epilogue(epilogue);
  TORCH_CHECK(M > 0 && N > 0 && K > 0, "lt_candidates: M, N and K must be positive");
  ShapeKey key(device, M, N, K, epilogue);

  bool known = false;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    known = g_candidates.count(key) > 0;
  }
  if (!known) {
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    std::pair<void*, size_t> workspace = workspace_for(device);
    Problem problem;
    problem.init(M, N, K, epilogue, nullptr);

    cublasLtMatmulPreference_t preference = nullptr;
    check_cublas(cublasLtMatmulPreferenceCreate(&preference), "cublasLtMatmulPreferenceCreate");
    uint64_t max_workspace = workspace.second;
    uint32_t alignment = MIN_ALIGNMENT;
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace,
                                         sizeof(max_workspace));
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &alignment,
                                         sizeof(alignment));
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &alignment,
                                         sizeof(alignment));
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &alignment,
                                         sizeof(alignment));
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &alignment,
                                         sizeof(alignment));

    std::vector<cublasLtMatmulHeuristicResult_t> results(MAX_CANDIDATES);
    int returned = 0;
    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(handle, problem.op, problem.a, problem.b, problem.c,
                                                           problem.c, preference, MAX_CANDIDATES, results.data(),
                                                           &returned);
    cublasLtMatmulPreferenceDestroy(preference);
    check_cublas(status, "cublasLtMatmulAlgoGetHeuristic");

    std::vector<Candidate> usable;
    for (int i = 0; i < returned; ++i) {
      const cublasLtMatmulHeuristicResult_t& result = results[i];
      if (result.state != CUBLAS_STATUS_SUCCESS) {
        continue;
      }
      if (result.workspaceSize > workspace.second) {
        continue;
      }
      Candidate candidate;
      candidate.algo = result.algo;
      candidate.workspace_bytes = result.workspaceSize;
      candidate.waves = result.wavesCount;
      usable.push_back(candidate);
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_candidates.count(key) == 0) {
      g_candidates[key] = usable;
      g_heuristic_count[key] = usable.size();
    }
  }

  std::vector<Candidate> stored;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    stored = g_candidates[key];
    // I18: lt_candidates_exhaustive may have appended configurations; only the heuristic's part is returned.
    size_t heuristic_count = g_heuristic_count[key];
    if (stored.size() > heuristic_count) {
      stored.resize(heuristic_count);
    }
  }
  py::list out;
  for (size_t i = 0; i < stored.size(); ++i) {
    out.append(describe(stored[i], static_cast<int64_t>(i)));
  }
  return out;
}

// --------------------------------------------------------------------------------------------------
// I18: exhaustive candidates (algorithm ids x tiles x stages x split-K x reduction x swizzle x custom)
// --------------------------------------------------------------------------------------------------

namespace {

// One hand-built configuration of an algorithm id.
struct Config {
  int32_t algo_id = 0;
  uint32_t tile = CUBLASLT_MATMUL_TILE_UNDEFINED;
  uint32_t stages = CUBLASLT_MATMUL_STAGES_UNDEFINED;
  int32_t splitk = 1;
  uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_NONE;
  uint32_t swizzle = 0;
  uint32_t custom = 0;
};

// The configuration space of one algorithm id (from its capability attributes).
struct AlgoSpace {
  int32_t id = 0;
  cublasLtMatmulAlgo_t base;                         // cublasLtMatmulAlgoInit result
  std::vector<uint32_t> tiles;
  std::vector<uint32_t> stages;
  std::vector<std::pair<int32_t, uint32_t>> splits;  // (split-K, reduction scheme)
  std::vector<uint32_t> swizzles;
  int64_t custom_count = 1;                          // custom options 0 .. CUSTOM_OPTION_MAX

  int64_t size() const {
    int64_t count = static_cast<int64_t>(tiles.size());
    count *= static_cast<int64_t>(stages.size());
    count *= static_cast<int64_t>(splits.size());
    count *= static_cast<int64_t>(swizzles.size());
    count *= custom_count;
    return count;
  }
};

// (algo id, tile, stages, split-K, reduction, swizzle, custom): what makes two candidates the same.
using ConfigKey = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;

ConfigKey config_key(const cublasLtMatmulAlgo_t& algo) {
  int64_t id = algo_attribute<int32_t>(algo, CUBLASLT_ALGO_CONFIG_ID);
  int64_t tile = algo_attribute<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_TILE_ID);
  int64_t stages = algo_attribute<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_STAGES_ID);
  int64_t splitk = algo_attribute<int32_t>(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM);
  int64_t reduction = algo_attribute<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME);
  int64_t swizzle = algo_attribute<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING);
  int64_t custom = algo_attribute<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION);
  return ConfigKey(id, tile, stages, splitk, reduction, swizzle, custom);
}

// A scalar capability attribute. Returns false when cuBLASLt cannot report it.
template <typename T>
bool cap_value(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoCapAttributes_t attribute, T* value) {
  size_t written = 0;
  cublasStatus_t status = cublasLtMatmulAlgoCapGetAttribute(&algo, attribute, value, sizeof(T), &written);
  return status == CUBLAS_STATUS_SUCCESS;
}

// An array capability attribute (TILE_IDS, STAGES_IDS). An empty list means only `undefined` is allowed.
std::vector<uint32_t> cap_list(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoCapAttributes_t attribute,
                               uint32_t undefined) {
  std::vector<uint32_t> values;
  size_t needed = 0;
  cublasStatus_t status = cublasLtMatmulAlgoCapGetAttribute(&algo, attribute, nullptr, 0, &needed);
  size_t count = needed / sizeof(uint32_t);
  if (status == CUBLAS_STATUS_SUCCESS && count > 0) {
    values.resize(count);
    size_t written = 0;
    status = cublasLtMatmulAlgoCapGetAttribute(&algo, attribute, values.data(), count * sizeof(uint32_t), &written);
    if (status == CUBLAS_STATUS_SUCCESS) {
      values.resize(written / sizeof(uint32_t));
    } else {
      values.clear();
    }
  }
  if (values.empty()) {
    values.push_back(undefined);
  }
  return values;
}

template <typename T>
bool set_config(cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoConfigAttributes_t attribute, T value) {
  cublasStatus_t status = cublasLtMatmulAlgoConfigSetAttribute(algo, attribute, &value, sizeof(value));
  return status == CUBLAS_STATUS_SUCCESS;
}

// The configuration space of every algorithm id of the strict FP32 type combination (CUBLAS_COMPUTE_32F,
// scale type and A / B / C / D all CUDA_R_32F; the same as the heuristic's problem).
std::vector<AlgoSpace> algo_spaces(cublasLtHandle_t handle) {
  std::vector<int> ids(MAX_ALGO_IDS);
  int returned = 0;
  check_cublas(cublasLtMatmulAlgoGetIds(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
                                        CUDA_R_32F, MAX_ALGO_IDS, ids.data(), &returned),
               "cublasLtMatmulAlgoGetIds");
  std::vector<AlgoSpace> spaces;
  for (int i = 0; i < returned; ++i) {
    AlgoSpace space;
    space.id = ids[i];
    cublasStatus_t status = cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
                                                   CUDA_R_32F, CUDA_R_32F, space.id, &space.base);
    if (status != CUBLAS_STATUS_SUCCESS) {
      continue;
    }
    space.tiles = cap_list(space.base, CUBLASLT_ALGO_CAP_TILE_IDS, CUBLASLT_MATMUL_TILE_UNDEFINED);
    space.stages = cap_list(space.base, CUBLASLT_ALGO_CAP_STAGES_IDS, CUBLASLT_MATMUL_STAGES_UNDEFINED);

    // Split-K 1 has no reduction. Larger splits need one of the reduction schemes the algorithm allows.
    space.splits.push_back(std::make_pair(1, static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE)));
    int32_t splitk_support = 0;
    cap_value<int32_t>(space.base, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &splitk_support);
    uint32_t reduction_mask = 0;
    cap_value<uint32_t>(space.base, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, &reduction_mask);
    if (splitk_support != 0) {
      for (int32_t splitk : SPLITK_VALUES) {
        if (splitk == 1) {
          continue;
        }
        for (uint32_t scheme : SPLIT_REDUCTIONS) {
          if ((reduction_mask & scheme) != 0) {
            space.splits.push_back(std::make_pair(splitk, scheme));
          }
        }
      }
    }

    space.swizzles.push_back(0);
    uint32_t swizzle_support = 0;
    cap_value<uint32_t>(space.base, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, &swizzle_support);
    if (swizzle_support != 0) {
      space.swizzles.push_back(1);
    }

    int32_t custom_max = 0;
    cap_value<int32_t>(space.base, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX, &custom_max);
    if (custom_max < 0) {
      custom_max = 0;
    }
    space.custom_count = static_cast<int64_t>(custom_max) + 1;
    spaces.push_back(space);
  }
  return spaces;
}

// Position `position` of a space (0 .. size - 1) as a configuration. The custom option varies fastest.
Config decode(const AlgoSpace& space, int64_t position) {
  int64_t rest = position;
  int64_t custom = rest % space.custom_count;
  rest = rest / space.custom_count;
  int64_t swizzle_count = static_cast<int64_t>(space.swizzles.size());
  int64_t swizzle_index = rest % swizzle_count;
  rest = rest / swizzle_count;
  int64_t split_count = static_cast<int64_t>(space.splits.size());
  int64_t split_index = rest % split_count;
  rest = rest / split_count;
  int64_t stage_count = static_cast<int64_t>(space.stages.size());
  int64_t stage_index = rest % stage_count;
  int64_t tile_index = rest / stage_count;

  Config config;
  config.algo_id = space.id;
  config.tile = space.tiles[tile_index];
  config.stages = space.stages[stage_index];
  config.splitk = space.splits[split_index].first;
  config.reduction = space.splits[split_index].second;
  config.swizzle = space.swizzles[swizzle_index];
  config.custom = static_cast<uint32_t>(custom);
  return config;
}

// The space's base algorithm with `config` set. Returns false when cuBLASLt refuses a value.
bool configure(const AlgoSpace& space, const Config& config, cublasLtMatmulAlgo_t* algo) {
  *algo = space.base;
  if (!set_config<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_TILE_ID, config.tile)) {
    return false;
  }
  if (!set_config<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, config.stages)) {
    return false;
  }
  if (!set_config<int32_t>(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, config.splitk)) {
    return false;
  }
  if (!set_config<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, config.reduction)) {
    return false;
  }
  if (!set_config<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, config.swizzle)) {
    return false;
  }
  if (!set_config<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, config.custom)) {
    return false;
  }
  return true;
}

// True when the algorithm needs at most MIN_ALIGNMENT bytes of alignment for A, B, C and D (the alignment
// that lt_linear guarantees and that the heuristic was asked for). An unreported value counts as fine.
bool alignment_ok(const cublasLtMatmulAlgo_t& algo) {
  const cublasLtMatmulAlgoCapAttributes_t attributes[] = {
      CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES,
      CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES};
  for (cublasLtMatmulAlgoCapAttributes_t attribute : attributes) {
    uint32_t bytes = 0;
    bool known = cap_value<uint32_t>(algo, attribute, &bytes);
    if (known && bytes > static_cast<uint32_t>(MIN_ALIGNMENT)) {
      return false;
    }
  }
  return true;
}

// The CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS of an algorithm (0 when it is not reported).
uint64_t impl_flags(const cublasLtMatmulAlgo_t& algo) {
  uint64_t flags = 0;
  if (!cap_value<uint64_t>(algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &flags)) {
    return 0;
  }
  return flags;
}

// Strict FP32 guard on top of CUBLAS_COMPUTE_32F: no tensor-core instructions and no input type other than
// FP32. Flags that are not reported (0) pass; the compute type alone already rules out TF32.
bool plain_fp32(const cublasLtMatmulAlgo_t& algo) {
  uint64_t flags = impl_flags(algo);
  uint64_t tensor_ops = flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_TENSOR_OP_MASK;
  if (tensor_ops != 0) {
    return false;
  }
  uint64_t inputs = flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_OP_INPUT_TYPE_MASK;
  if (inputs != 0 && inputs != CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_32F) {
    return false;
  }
  return true;
}

// Configure `config` and keep it (in `out`) when cuBLASLt accepts it for this problem with our workspace,
// its alignment needs are met and it is a plain FP32 implementation. Counts the reason in `stats` otherwise.
bool try_config(cublasLtHandle_t handle, const Problem& problem, const AlgoSpace& space, const Config& config,
                size_t workspace_bytes, Candidate* out, ExhaustiveStats* stats) {
  cublasLtMatmulAlgo_t algo;
  if (!configure(space, config, &algo)) {
    stats->configure_failed += 1;
    return false;
  }
  cublasLtMatmulHeuristicResult_t result;
  std::memset(&result, 0, sizeof(result));
  cublasStatus_t status = cublasLtMatmulAlgoCheck(handle, problem.op, problem.a, problem.b, problem.c, problem.c,
                                                  &algo, &result);
  if (status != CUBLAS_STATUS_SUCCESS) {
    stats->check_failed += 1;
    return false;
  }
  if (result.workspaceSize > workspace_bytes) {
    stats->workspace_too_big += 1;
    return false;
  }
  if (!alignment_ok(algo)) {
    stats->misaligned += 1;
    return false;
  }
  if (!plain_fp32(algo)) {
    stats->not_fp32 += 1;
    return false;
  }
  out->algo = algo;
  out->workspace_bytes = result.workspaceSize;
  out->waves = result.wavesCount;
  return true;
}

// Positions 0 .. count - 1 in a deterministic pseudo-random order: all of them when count <= limit, else
// `limit` distinct ones. Uses the raw mt19937_64 output (the same sequence on every platform).
std::vector<int64_t> sample_positions(int64_t count, int64_t limit, std::mt19937_64& rng) {
  std::vector<int64_t> positions;
  if (count <= limit) {
    for (int64_t i = 0; i < count; ++i) {
      positions.push_back(i);
    }
    // Fisher-Yates shuffle.
    for (int64_t i = count - 1; i > 0; --i) {
      uint64_t pick = rng() % static_cast<uint64_t>(i + 1);
      std::swap(positions[i], positions[static_cast<int64_t>(pick)]);
    }
    return positions;
  }
  std::set<int64_t> seen;
  while (static_cast<int64_t>(positions.size()) < limit) {
    int64_t position = static_cast<int64_t>(rng() % static_cast<uint64_t>(count));
    bool is_new = seen.insert(position).second;
    if (is_new) {
      positions.push_back(position);
    }
  }
  return positions;
}

py::dict stats_dict(const ExhaustiveStats& stats) {
  py::dict info;
  py::list ids;
  for (int id : stats.algo_ids) {
    ids.append(id);
  }
  py::list added_per_id;
  for (int64_t count : stats.added_per_id) {
    added_per_id.append(count);
  }
  info["algo_ids"] = ids;
  info["added_per_id"] = added_per_id;
  info["combinations"] = stats.combinations;
  info["checked"] = stats.checked;
  info["configure_failed"] = stats.configure_failed;
  info["check_failed"] = stats.check_failed;
  info["workspace_too_big"] = stats.workspace_too_big;
  info["misaligned"] = stats.misaligned;
  info["not_fp32"] = stats.not_fp32;
  info["duplicates"] = stats.duplicates;
  info["heuristic_repeats"] = stats.heuristic_repeats;
  info["retired"] = stats.retired;
  info["added"] = stats.added;
  info["max_checks"] = stats.max_checks;
  info["even"] = stats.even;
  return info;
}

// The state of one enumeration (enumerate_configs).
struct Enumeration {
  cublasLtHandle_t handle = nullptr;
  const Problem* problem = nullptr;
  std::vector<AlgoSpace> spaces;
  std::vector<std::vector<int64_t>> orders;  // per space: its positions in a deterministic pseudo-random order
  size_t workspace_bytes = 0;
  int64_t wanted = 0;                        // configurations to add at most
  int64_t max_checks = 0;                    // cublasLtMatmulAlgoCheck calls at most
  std::set<ConfigKey> seen;                  // configurations already in the list
  std::vector<Candidate> added;
  ExhaustiveStats* stats = nullptr;

  bool full() const {
    if (static_cast<int64_t>(added.size()) >= wanted) {
      return true;
    }
    return stats->checked >= max_checks;
  }

  // Check configuration orders[i][step] of space i. True when it is usable and new (then it is added).
  bool check(size_t i, size_t step) {
    const AlgoSpace& space = spaces[i];
    Config config = decode(space, orders[i][step]);
    stats->checked += 1;
    Candidate candidate;
    if (!try_config(handle, *problem, space, config, workspace_bytes, &candidate, stats)) {
      return false;
    }
    ConfigKey key = config_key(candidate.algo);
    if (seen.count(key) > 0) {
      stats->duplicates += 1;
      return false;
    }
    seen.insert(key);
    added.push_back(candidate);
    stats->added_per_id[i] += 1;
    return true;
  }
};

// I18 order: the ids take turns by CHECK (one check per id per turn), so every id gets the same number of checks.
void run_round_robin(Enumeration* e) {
  size_t step = 0;
  bool more = true;
  while (more && !e->full()) {
    more = false;
    for (size_t i = 0; i < e->spaces.size(); ++i) {
      if (e->full()) {
        break;
      }
      if (step >= e->orders[i].size()) {
        continue;
      }
      more = true;
      e->check(i, step);
    }
    step += 1;
  }
}

// I19 order: the ids take turns by ADDED configuration. In its turn an id checks its next configurations until one
// is added, so every id with usable configurations gets the same share of the list. An id stops when its order runs
// out, or after RETIRE_AFTER failed checks in a row (counted in stats->retired).
void run_even(Enumeration* e) {
  size_t count = e->spaces.size();
  std::vector<size_t> next(count, 0);
  std::vector<bool> active(count, true);
  bool any_active = true;
  while (any_active && !e->full()) {
    any_active = false;
    for (size_t i = 0; i < count; ++i) {
      if (e->full()) {
        break;
      }
      if (!active[i]) {
        continue;
      }
      int64_t misses = 0;
      bool added = false;
      while (!added && !e->full()) {
        if (next[i] >= e->orders[i].size()) {
          active[i] = false;
          break;
        }
        if (misses >= RETIRE_AFTER) {
          active[i] = false;
          e->stats->retired += 1;
          break;
        }
        added = e->check(i, next[i]);
        next[i] += 1;
        if (!added) {
          misses += 1;
        }
      }
      if (active[i]) {
        any_active = true;
      }
    }
  }
}

// Enumerate configurations of every algorithm id and return the usable ones that are not in `known` (at most
// `wanted`, with at most `max_checks` cublasLtMatmulAlgoCheck calls). Each id has its own deterministic
// pseudo-random order (at most max_checks positions). even = false: run_round_robin (I18), true: run_even (I19).
std::vector<Candidate> enumerate_configs(int64_t M, int64_t N, int64_t K, int64_t epilogue, size_t workspace_bytes,
                                         const std::set<ConfigKey>& known, int64_t wanted, int64_t max_checks,
                                         bool even, ExhaustiveStats* stats) {
  Problem problem;
  problem.init(M, N, K, epilogue, nullptr);
  Enumeration e;
  e.handle = at::cuda::getCurrentCUDABlasLtHandle();
  e.problem = &problem;
  e.spaces = algo_spaces(e.handle);
  e.workspace_bytes = workspace_bytes;
  e.wanted = wanted;
  e.max_checks = max_checks;
  e.seen = known;
  e.stats = stats;

  std::mt19937_64 rng(SAMPLE_SEED);
  for (const AlgoSpace& space : e.spaces) {
    stats->algo_ids.push_back(space.id);
    stats->added_per_id.push_back(0);
    stats->combinations += space.size();
    e.orders.push_back(sample_positions(space.size(), max_checks, rng));
  }
  if (even) {
    run_even(&e);
  } else {
    run_round_robin(&e);
  }
  stats->added = static_cast<int64_t>(e.added.size());
  return e.added;
}

// (device index, M, N, K, epilogue, max_candidates, max_checks, even): one exhaustive list.
using ListKey = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;

// One exhaustive list: indices into the shape's table (the heuristic's candidates first) and how it was built.
struct ExhaustiveList {
  std::vector<int64_t> indices;
  size_t heuristic_count = 0;  // how many of `indices` (at the front) are heuristic candidates
  ExhaustiveStats stats;
};

std::map<ListKey, ExhaustiveList> g_lists;
// ShapeKey -> (configuration -> its index in the table). A list reuses the index of a configuration that another
// list (another cap) appended already, so the table never holds a hand-built configuration twice.
std::map<ShapeKey, std::map<ConfigKey, int64_t>> g_table_index;

}  // namespace

// I18: the heuristic's candidates of one (shape, epilogue), each configuration once at its first index, followed by
// usable hand-built configurations, max_candidates in all. Each (max_candidates, max_checks, even) list is built once
// per process; new configurations are appended to the shared table, so lt_linear runs them by index.
// Returns {"candidates": [descriptions with table "index", "source" and "impl_flags"], "heuristic_count", "stats"}.
py::dict lt_candidates_exhaustive(int64_t M, int64_t N, int64_t K, int64_t epilogue, int64_t max_candidates,
                                  int64_t max_checks, bool even, int64_t device) {
  TORCH_CHECK(max_candidates > 0, "lt_candidates_exhaustive: max_candidates must be positive");
  TORCH_CHECK(max_checks > 0, "lt_candidates_exhaustive: max_checks must be positive");
  lt_candidates(M, N, K, epilogue, device);  // checks the arguments and stores the heuristic's candidates first
  ShapeKey key(device, M, N, K, epilogue);
  int64_t even_flag = 0;
  if (even) {
    even_flag = 1;
  }
  ListKey list_key(device, M, N, K, epilogue, max_candidates, max_checks, even_flag);

  bool done = false;
  std::vector<Candidate> heuristic;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    done = g_lists.count(list_key) > 0;
    const std::vector<Candidate>& table = g_candidates[key];
    size_t heuristic_count = g_heuristic_count[key];
    for (size_t i = 0; i < heuristic_count; ++i) {
      heuristic.push_back(table[i]);
    }
  }
  if (!done) {
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    std::pair<void*, size_t> workspace = workspace_for(device);
    ExhaustiveList list;
    list.stats.max_checks = max_checks;
    list.stats.even = even;

    // 1. The heuristic's candidates, each configuration once (the first one keeps its index).
    std::set<ConfigKey> known;
    for (size_t i = 0; i < heuristic.size(); ++i) {
      ConfigKey config = config_key(heuristic[i].algo);
      if (known.count(config) > 0) {
        list.stats.heuristic_repeats += 1;
        continue;
      }
      known.insert(config);
      list.indices.push_back(static_cast<int64_t>(i));
    }
    list.heuristic_count = list.indices.size();

    // 2. Hand-built configurations that are not among them.
    int64_t wanted = max_candidates - static_cast<int64_t>(heuristic.size());
    std::vector<Candidate> added;
    if (wanted > 0) {
      added = enumerate_configs(M, N, K, epilogue, workspace.second, known, wanted, max_checks, even, &list.stats);
    }

    // 3. Their table indices: a configuration already in the table keeps its index, a new one is appended.
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_lists.count(list_key) == 0) {
      std::vector<Candidate>& table = g_candidates[key];
      std::map<ConfigKey, int64_t>& index_of = g_table_index[key];
      if (index_of.empty()) {
        // First list of this shape: the table holds only the heuristic's candidates (first index of each).
        for (size_t i = 0; i < table.size(); ++i) {
          index_of.emplace(config_key(table[i].algo), static_cast<int64_t>(i));
        }
      }
      for (const Candidate& candidate : added) {
        ConfigKey config = config_key(candidate.algo);
        int64_t index = -1;
        auto found = index_of.find(config);
        if (found != index_of.end()) {
          index = found->second;
        } else {
          index = static_cast<int64_t>(table.size());
          table.push_back(candidate);
          index_of[config] = index;
        }
        list.indices.push_back(index);
      }
      g_lists[list_key] = list;
    }
  }

  ExhaustiveList list;
  std::vector<Candidate> table;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    list = g_lists[list_key];
    table = g_candidates[key];
  }
  py::list descriptions;
  for (size_t position = 0; position < list.indices.size(); ++position) {
    int64_t index = list.indices[position];
    py::dict info = describe(table[static_cast<size_t>(index)], index);
    if (position < list.heuristic_count) {
      info["source"] = "heuristic";
    } else {
      info["source"] = "exhaustive";
    }
    info["impl_flags"] = static_cast<int64_t>(impl_flags(table[static_cast<size_t>(index)].algo));
    descriptions.append(info);
  }
  py::dict out;
  out["candidates"] = descriptions;
  out["heuristic_count"] = static_cast<int64_t>(heuristic.size());
  out["stats"] = stats_dict(list.stats);
  return out;
}

// y = x @ w^T (+ bias, + GELU) with algorithm `index` of the table entry of this shape and epilogue
// (lt_candidates first). bias: a [N] tensor, or an empty tensor for no bias. epilogue: EPILOGUE_AUTO
// (-1: EPILOGUE_BIAS with a bias, else EPILOGUE_NONE), or an explicit mode that must match the bias
// (EPILOGUE_NONE without, EPILOGUE_BIAS / EPILOGUE_GELU_BIAS with). Runs on the current CUDA stream and
// allocates only the output (no allocation of its own inside CUDA graph capture).
at::Tensor lt_linear(const at::Tensor& x, const at::Tensor& w, const at::Tensor& bias, int64_t index,
                     int64_t epilogue) {
  check_matrix(x, "x");
  check_matrix(w, "w");
  TORCH_CHECK(x.get_device() == w.get_device(), "lt_linear: x and w must be on the same device");
  int64_t M = x.size(0);
  int64_t K = x.size(1);
  int64_t N = w.size(0);
  TORCH_CHECK(M > 0, "lt_linear: x must have at least one row");
  TORCH_CHECK(w.size(1) == K, "lt_linear: x is [", M, ", ", K, "] but w is [", N, ", ", w.size(1), "]");
  bool has_bias = bias.numel() > 0;
  if (has_bias) {
    TORCH_CHECK(bias.is_cuda() && bias.get_device() == x.get_device(), "lt_linear: bias must be on x's device");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "lt_linear: bias must be float32");
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == N && bias.is_contiguous(),
                "lt_linear: bias must be a contiguous [", N, "] tensor");
  }

  if (epilogue == EPILOGUE_AUTO) {
    epilogue = has_bias ? EPILOGUE_BIAS : EPILOGUE_NONE;
  }
  check_epilogue(epilogue);
  if (has_bias) {
    TORCH_CHECK(epilogue != EPILOGUE_NONE, "lt_linear: epilogue 0 (none) takes no bias");
  } else {
    TORCH_CHECK(epilogue == EPILOGUE_NONE, "lt_linear: epilogue ", epilogue, " needs a bias");
  }

  int64_t device = x.get_device();
  c10::cuda::CUDAGuard guard(x.device());
  ShapeKey key(device, M, N, K, epilogue);
  Candidate candidate;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto found = g_candidates.find(key);
    TORCH_CHECK(found != g_candidates.end(), "lt_linear: shape M=", M, " N=", N, " K=", K, " epilogue=", epilogue,
                " has no candidates (call lt_candidates first)");
    int64_t count = static_cast<int64_t>(found->second.size());
    TORCH_CHECK(index >= 0 && index < count, "lt_linear: algorithm index ", index, " out of range [0, ", count,
                ") for M=", M, " N=", N, " K=", K, " epilogue=", epilogue);
    candidate = found->second[index];
  }
  std::pair<void*, size_t> workspace = workspace_for(device);

  at::Tensor x_use = aligned(x);
  at::Tensor w_use = aligned(w);
  at::Tensor bias_use = bias;
  const float* bias_ptr = nullptr;
  if (has_bias) {
    bias_use = aligned(bias);
    bias_ptr = bias_use.data_ptr<float>();
  }
  at::Tensor y = at::empty({M, N}, x.options());

  Problem problem;
  problem.init(M, N, K, epilogue, bias_ptr);
  float alpha = 1.0f;
  float beta = 0.0f;
  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
  cublasStatus_t status = cublasLtMatmul(handle, problem.op, &alpha,
                                         w_use.data_ptr<float>(), problem.a,
                                         x_use.data_ptr<float>(), problem.b,
                                         &beta,
                                         y.data_ptr<float>(), problem.c,
                                         y.data_ptr<float>(), problem.c,
                                         &candidate.algo, workspace.first, workspace.second, stream);
  check_cublas(status, "cublasLtMatmul");
  return y;
}

// I17: lt_linear for a row-strided x (x.stride(1) == 1, ldb = x.stride(0) >= K), so a slice such as y[:, -1, :] is
// read in place. The data pointer and the row stride in bytes must be MIN_ALIGNMENT-aligned (what the heuristic was
// promised); otherwise x is copied first. Same table, index, epilogue rules and output as lt_linear.
at::Tensor lt_linear_rows(const at::Tensor& x_in, const at::Tensor& w, const at::Tensor& bias, int64_t index,
                          int64_t epilogue) {
  TORCH_CHECK(x_in.is_cuda(), "lt_linear_rows: x must be a CUDA tensor");
  TORCH_CHECK(x_in.scalar_type() == at::kFloat, "lt_linear_rows: x must be float32");
  TORCH_CHECK(x_in.dim() == 2, "lt_linear_rows: x must be 2-D, got ", x_in.dim(), "-D");
  check_matrix(w, "w");
  TORCH_CHECK(x_in.get_device() == w.get_device(), "lt_linear_rows: x and w must be on the same device");
  int64_t M = x_in.size(0);
  int64_t K = x_in.size(1);
  int64_t N = w.size(0);
  TORCH_CHECK(M > 0, "lt_linear_rows: x must have at least one row");
  TORCH_CHECK(w.size(1) == K, "lt_linear_rows: x is [", M, ", ", K, "] but w is [", N, ", ", w.size(1), "]");

  // Use x in place only when cuBLASLt can read it with leading dimension ldb at the promised alignment.
  at::Tensor x = x_in;
  int64_t ldb = x.stride(0);
  bool inner_ok = x.stride(1) == 1 || K == 1;
  bool rows_ok = ldb >= K && (ldb * static_cast<int64_t>(sizeof(float))) % MIN_ALIGNMENT == 0;
  if (M == 1) {
    rows_ok = true;  // a single row: the row stride is never used
    ldb = K;
  }
  if (!inner_ok || !rows_ok || !is_aligned(x)) {
    x = x_in.contiguous();
    x = aligned(x);
    ldb = K;
  }

  bool has_bias = bias.numel() > 0;
  if (has_bias) {
    TORCH_CHECK(bias.is_cuda() && bias.get_device() == x.get_device(), "lt_linear_rows: bias must be on x's device");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "lt_linear_rows: bias must be float32");
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == N && bias.is_contiguous(),
                "lt_linear_rows: bias must be a contiguous [", N, "] tensor");
  }
  if (epilogue == EPILOGUE_AUTO) {
    epilogue = has_bias ? EPILOGUE_BIAS : EPILOGUE_NONE;
  }
  check_epilogue(epilogue);
  if (has_bias) {
    TORCH_CHECK(epilogue != EPILOGUE_NONE, "lt_linear_rows: epilogue 0 (none) takes no bias");
  } else {
    TORCH_CHECK(epilogue == EPILOGUE_NONE, "lt_linear_rows: epilogue ", epilogue, " needs a bias");
  }

  int64_t device = x.get_device();
  c10::cuda::CUDAGuard guard(x.device());
  ShapeKey key(device, M, N, K, epilogue);
  Candidate candidate;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto found = g_candidates.find(key);
    TORCH_CHECK(found != g_candidates.end(), "lt_linear_rows: shape M=", M, " N=", N, " K=", K, " epilogue=",
                epilogue, " has no candidates (call lt_candidates first)");
    int64_t count = static_cast<int64_t>(found->second.size());
    TORCH_CHECK(index >= 0 && index < count, "lt_linear_rows: algorithm index ", index, " out of range [0, ", count,
                ") for M=", M, " N=", N, " K=", K, " epilogue=", epilogue);
    candidate = found->second[index];
  }
  std::pair<void*, size_t> workspace = workspace_for(device);

  at::Tensor w_use = aligned(w);
  at::Tensor bias_use = bias;
  const float* bias_ptr = nullptr;
  if (has_bias) {
    bias_use = aligned(bias);
    bias_ptr = bias_use.data_ptr<float>();
  }
  at::Tensor y = at::empty({M, N}, x.options().memory_format(at::MemoryFormat::Contiguous));

  Problem problem;
  problem.init(M, N, K, epilogue, bias_ptr, ldb);
  float alpha = 1.0f;
  float beta = 0.0f;
  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
  cublasStatus_t status = cublasLtMatmul(handle, problem.op, &alpha,
                                         w_use.data_ptr<float>(), problem.a,
                                         x.data_ptr<float>(), problem.b,
                                         &beta,
                                         y.data_ptr<float>(), problem.c,
                                         y.data_ptr<float>(), problem.c,
                                         &candidate.algo, workspace.first, workspace.second, stream);
  check_cublas(status, "cublasLtMatmul (row-strided x)");
  return y;
}

// I53: lt_linear (bias epilogue) written into a given view out [M, N] (out.stride(1) == 1, ldc = out.stride(0) >= N,
// e.g. a block of a larger table). Pointers and the row stride in bytes must be MIN_ALIGNMENT-aligned; no copy is
// made because a copy could not write back. Same per-element math as lt_linear; allocates nothing.
void lt_linear_out(const at::Tensor& x, const at::Tensor& w, const at::Tensor& bias, const at::Tensor& out,
                   int64_t index) {
  check_matrix(x, "x");
  check_matrix(w, "w");
  TORCH_CHECK(x.get_device() == w.get_device(), "lt_linear_out: x and w must be on the same device");
  int64_t M = x.size(0);
  int64_t K = x.size(1);
  int64_t N = w.size(0);
  TORCH_CHECK(M > 0, "lt_linear_out: x must have at least one row");
  TORCH_CHECK(w.size(1) == K, "lt_linear_out: x is [", M, ", ", K, "] but w is [", N, ", ", w.size(1), "]");
  TORCH_CHECK(bias.is_cuda() && bias.get_device() == x.get_device(), "lt_linear_out: bias must be on x's device");
  TORCH_CHECK(bias.scalar_type() == at::kFloat, "lt_linear_out: bias must be float32");
  TORCH_CHECK(bias.dim() == 1 && bias.size(0) == N && bias.is_contiguous(),
              "lt_linear_out: bias must be a contiguous [", N, "] tensor");
  TORCH_CHECK(out.is_cuda() && out.get_device() == x.get_device(), "lt_linear_out: out must be on x's device");
  TORCH_CHECK(out.scalar_type() == at::kFloat, "lt_linear_out: out must be float32");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == M && out.size(1) == N, "lt_linear_out: out must be [", M, ", ", N,
              "]");
  int64_t ldc = out.stride(0);
  bool inner_ok = out.stride(1) == 1 || N == 1;
  bool rows_ok = ldc >= N && (ldc * static_cast<int64_t>(sizeof(float))) % MIN_ALIGNMENT == 0;
  if (M == 1) {
    rows_ok = true;  // a single row: the row stride is never used
    ldc = N;
  }
  TORCH_CHECK(inner_ok && rows_ok, "lt_linear_out: out needs stride(1) == 1 and a 16-byte row stride >= N, got "
              "strides (", out.stride(0), ", ", out.stride(1), ")");
  TORCH_CHECK(is_aligned(x) && is_aligned(w) && is_aligned(bias) && is_aligned(out),
              "lt_linear_out: x, w, bias and out must be 16-byte aligned");

  int64_t epilogue = EPILOGUE_BIAS;
  int64_t device = x.get_device();
  c10::cuda::CUDAGuard guard(x.device());
  ShapeKey key(device, M, N, K, epilogue);
  Candidate candidate;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto found = g_candidates.find(key);
    TORCH_CHECK(found != g_candidates.end(), "lt_linear_out: shape M=", M, " N=", N, " K=", K,
                " has no candidates (call lt_candidates first)");
    int64_t count = static_cast<int64_t>(found->second.size());
    TORCH_CHECK(index >= 0 && index < count, "lt_linear_out: algorithm index ", index, " out of range [0, ", count,
                ") for M=", M, " N=", N, " K=", K);
    candidate = found->second[index];
  }
  std::pair<void*, size_t> workspace = workspace_for(device);

  Problem problem;
  problem.init(M, N, K, epilogue, bias.data_ptr<float>(), -1, ldc);
  float alpha = 1.0f;
  float beta = 0.0f;
  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
  float* y = out.data_ptr<float>();
  cublasStatus_t status = cublasLtMatmul(handle, problem.op, &alpha,
                                         w.data_ptr<float>(), problem.a,
                                         x.data_ptr<float>(), problem.b,
                                         &beta,
                                         y, problem.c,
                                         y, problem.c,
                                         &candidate.algo, workspace.first, workspace.second, stream);
  check_cublas(status, "cublasLtMatmul (output view)");
}

// --------------------------------------------------------------------------------------------------
// I26: strided-batched K-slice partial products (lt_linear_partials) and their own candidate table
// --------------------------------------------------------------------------------------------------

namespace {

// (device index, M, N, K, splits). A separate map from g_candidates, so it never mixes with the plain GEMMs.
using PartialsKey = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>;

// The candidates of one partials problem: the heuristic's split-K 1 algorithms first, then hand-built ones.
struct PartialsList {
  std::vector<Candidate> candidates;
  size_t heuristic_count = 0;
  int64_t heuristic_splitk_skipped = 0;  // heuristic algorithms left out because they use split-K > 1
  int64_t max_candidates = 0;
  int64_t max_checks = 0;
  ExhaustiveStats stats;
};

std::map<PartialsKey, PartialsList> g_partials;

// splits must divide K, and every K slice must start 16 bytes after the previous one (k a multiple of 4 floats).
void check_splits(int64_t K, int64_t splits) {
  TORCH_CHECK(splits >= 1, "lt_linear_partials: splits must be at least 1, got ", splits);
  TORCH_CHECK(K % splits == 0, "lt_linear_partials: splits ", splits, " does not divide K = ", K);
  int64_t k = K / splits;
  TORCH_CHECK(k % 4 == 0, "lt_linear_partials: the K slice ", k, " is not a multiple of 4 (16-byte offsets)");
}

// The heuristic's usable algorithms of a partials problem with split-K 1 (state success, workspace fits).
// An algorithm with split-K > 1 would bring a reduction back, so it is left out (counted in *splitk_skipped).
std::vector<Candidate> partials_heuristic(const Problem& problem, size_t workspace_bytes, int64_t* splitk_skipped) {
  cublasLtMatmulPreference_t preference = nullptr;
  check_cublas(cublasLtMatmulPreferenceCreate(&preference), "cublasLtMatmulPreferenceCreate");
  uint64_t max_workspace = workspace_bytes;
  uint32_t alignment = MIN_ALIGNMENT;
  cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace,
                                       sizeof(max_workspace));
  cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &alignment,
                                       sizeof(alignment));
  cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &alignment,
                                       sizeof(alignment));
  cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &alignment,
                                       sizeof(alignment));
  cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &alignment,
                                       sizeof(alignment));

  std::vector<cublasLtMatmulHeuristicResult_t> results(MAX_CANDIDATES);
  int returned = 0;
  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(handle, problem.op, problem.a, problem.b, problem.c,
                                                         problem.c, preference, MAX_CANDIDATES, results.data(),
                                                         &returned);
  cublasLtMatmulPreferenceDestroy(preference);
  std::vector<Candidate> usable;
  if (status != CUBLAS_STATUS_SUCCESS) {
    // No heuristic algorithm for this batched problem (e.g. CUBLAS_STATUS_NOT_SUPPORTED): the hand-built
    // configurations are still tried. An empty list keeps the existing lt_gemm path on the Python side.
    return usable;
  }
  for (int i = 0; i < returned; ++i) {
    const cublasLtMatmulHeuristicResult_t& result = results[i];
    if (result.state != CUBLAS_STATUS_SUCCESS) {
      continue;
    }
    if (result.workspaceSize > workspace_bytes) {
      continue;
    }
    int64_t splitk = algo_attribute<int32_t>(result.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM);
    if (splitk > 1) {
      *splitk_skipped += 1;
      continue;
    }
    Candidate candidate;
    candidate.algo = result.algo;
    candidate.workspace_bytes = result.workspaceSize;
    candidate.waves = result.wavesCount;
    usable.push_back(candidate);
  }
  return usable;
}

// The I18 enumeration (round-robin order) on a partials problem, with split-K fixed to 1: every algorithm id x
// tile x stages x swizzle x custom option, kept by the same try_config rules (workspace, alignment, plain FP32).
std::vector<Candidate> enumerate_partials(const Problem& problem, size_t workspace_bytes,
                                          const std::set<ConfigKey>& known, int64_t wanted, int64_t max_checks,
                                          ExhaustiveStats* stats) {
  Enumeration e;
  e.handle = at::cuda::getCurrentCUDABlasLtHandle();
  e.problem = &problem;
  e.spaces = algo_spaces(e.handle);
  for (AlgoSpace& space : e.spaces) {
    space.splits.resize(1);  // the first entry is always (split-K 1, no reduction scheme)
  }
  e.workspace_bytes = workspace_bytes;
  e.wanted = wanted;
  e.max_checks = max_checks;
  e.seen = known;
  e.stats = stats;

  std::mt19937_64 rng(SAMPLE_SEED);
  for (const AlgoSpace& space : e.spaces) {
    stats->algo_ids.push_back(space.id);
    stats->added_per_id.push_back(0);
    stats->combinations += space.size();
    e.orders.push_back(sample_positions(space.size(), max_checks, rng));
  }
  run_round_robin(&e);
  stats->added = static_cast<int64_t>(e.added.size());
  return e.added;
}

}  // namespace

// I26: candidates of one partials problem (x [M, K], w [N, K], S splits): the heuristic's split-K 1 algorithms, then
// hand-built split-K 1 configurations, max_candidates in all. Built once per (device, M, N, K, S); a later call must
// pass the same caps. Returns {"candidates", "heuristic_count", "heuristic_splitk_skipped", "stats"}.
py::dict lt_candidates_partials(int64_t M, int64_t N, int64_t K, int64_t splits, int64_t max_candidates,
                                int64_t max_checks, int64_t device) {
  check_device_index(device);
  TORCH_CHECK(M > 0 && N > 0 && K > 0, "lt_candidates_partials: M, N and K must be positive");
  check_splits(K, splits);
  TORCH_CHECK(max_candidates > 0, "lt_candidates_partials: max_candidates must be positive");
  TORCH_CHECK(max_checks > 0, "lt_candidates_partials: max_checks must be positive");
  PartialsKey key(device, M, N, K, splits);

  bool known = false;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto found = g_partials.find(key);
    if (found != g_partials.end()) {
      known = true;
      bool same_caps = found->second.max_candidates == max_candidates && found->second.max_checks == max_checks;
      TORCH_CHECK(same_caps, "lt_candidates_partials: the list of M=", M, " N=", N, " K=", K, " S=", splits,
                  " was built with other caps");
    }
  }
  if (!known) {
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    std::pair<void*, size_t> workspace = workspace_for(device);
    Problem problem;
    problem.init_partials(M, N, K, splits, K);
    PartialsList list;
    list.max_candidates = max_candidates;
    list.max_checks = max_checks;
    list.stats.max_checks = max_checks;
    list.stats.even = false;

    // 1. The heuristic's split-K 1 algorithms, each configuration once.
    std::vector<Candidate> heuristic = partials_heuristic(problem, workspace.second, &list.heuristic_splitk_skipped);
    std::set<ConfigKey> seen;
    for (const Candidate& candidate : heuristic) {
      if (static_cast<int64_t>(list.candidates.size()) >= max_candidates) {
        break;
      }
      ConfigKey config = config_key(candidate.algo);
      if (seen.count(config) > 0) {
        list.stats.heuristic_repeats += 1;
        continue;
      }
      seen.insert(config);
      list.candidates.push_back(candidate);
    }
    list.heuristic_count = list.candidates.size();

    // 2. Hand-built split-K 1 configurations that are not among them.
    int64_t wanted = max_candidates - static_cast<int64_t>(list.candidates.size());
    if (wanted > 0) {
      std::vector<Candidate> added = enumerate_partials(problem, workspace.second, seen, wanted, max_checks,
                                                        &list.stats);
      for (const Candidate& candidate : added) {
        list.candidates.push_back(candidate);
      }
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_partials.count(key) == 0) {
      g_partials[key] = list;
    }
  }

  PartialsList list;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    list = g_partials[key];
  }
  py::list descriptions;
  for (size_t position = 0; position < list.candidates.size(); ++position) {
    const Candidate& candidate = list.candidates[position];
    py::dict info = describe(candidate, static_cast<int64_t>(position));
    if (position < list.heuristic_count) {
      info["source"] = "heuristic";
    } else {
      info["source"] = "exhaustive";
    }
    info["impl_flags"] = static_cast<int64_t>(impl_flags(candidate.algo));
    descriptions.append(info);
  }
  py::dict out;
  out["candidates"] = descriptions;
  out["heuristic_count"] = static_cast<int64_t>(list.heuristic_count);
  out["heuristic_splitk_skipped"] = list.heuristic_splitk_skipped;
  out["stats"] = stats_dict(list.stats);
  return out;
}

// I26: out [S, M, N] with out[s] = x[:, s*k:(s+1)*k] @ w[:, s*k:(s+1)*k]^T, k = K / S, as one strided-batched
// cuBLASLt GEMM (candidate `index` of lt_candidates_partials). No bias, no reduction. x may be row-strided, with the
// same in-place rule as lt_linear_rows. Allocates only the output.
at::Tensor lt_linear_partials(const at::Tensor& x_in, const at::Tensor& w, int64_t splits, int64_t index) {
  TORCH_CHECK(x_in.is_cuda(), "lt_linear_partials: x must be a CUDA tensor");
  TORCH_CHECK(x_in.scalar_type() == at::kFloat, "lt_linear_partials: x must be float32");
  TORCH_CHECK(x_in.dim() == 2, "lt_linear_partials: x must be 2-D, got ", x_in.dim(), "-D");
  check_matrix(w, "w");
  TORCH_CHECK(x_in.get_device() == w.get_device(), "lt_linear_partials: x and w must be on the same device");
  int64_t M = x_in.size(0);
  int64_t K = x_in.size(1);
  int64_t N = w.size(0);
  TORCH_CHECK(M > 0, "lt_linear_partials: x must have at least one row");
  TORCH_CHECK(w.size(1) == K, "lt_linear_partials: x is [", M, ", ", K, "] but w is [", N, ", ", w.size(1), "]");
  check_splits(K, splits);

  // Same in-place rule as lt_linear_rows.
  at::Tensor x = x_in;
  int64_t ldb = x.stride(0);
  bool inner_ok = x.stride(1) == 1 || K == 1;
  bool rows_ok = ldb >= K && (ldb * static_cast<int64_t>(sizeof(float))) % MIN_ALIGNMENT == 0;
  if (M == 1) {
    rows_ok = true;  // a single row: the row stride is never used
    ldb = K;
  }
  if (!inner_ok || !rows_ok || !is_aligned(x)) {
    x = x_in.contiguous();
    x = aligned(x);
    ldb = K;
  }

  int64_t device = x.get_device();
  c10::cuda::CUDAGuard guard(x.device());
  PartialsKey key(device, M, N, K, splits);
  Candidate candidate;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto found = g_partials.find(key);
    TORCH_CHECK(found != g_partials.end(), "lt_linear_partials: M=", M, " N=", N, " K=", K, " S=", splits,
                " has no candidates (call lt_candidates_partials first)");
    int64_t count = static_cast<int64_t>(found->second.candidates.size());
    TORCH_CHECK(index >= 0 && index < count, "lt_linear_partials: algorithm index ", index, " out of range [0, ",
                count, ") for M=", M, " N=", N, " K=", K, " S=", splits);
    candidate = found->second.candidates[index];
  }
  std::pair<void*, size_t> workspace = workspace_for(device);

  at::Tensor w_use = aligned(w);
  at::Tensor y = at::empty({splits, M, N}, x.options().memory_format(at::MemoryFormat::Contiguous));

  Problem problem;
  problem.init_partials(M, N, K, splits, ldb);
  float alpha = 1.0f;
  float beta = 0.0f;
  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
  cublasStatus_t status = cublasLtMatmul(handle, problem.op, &alpha,
                                         w_use.data_ptr<float>(), problem.a,
                                         x.data_ptr<float>(), problem.b,
                                         &beta,
                                         y.data_ptr<float>(), problem.c,
                                         y.data_ptr<float>(), problem.c,
                                         &candidate.algo, workspace.first, workspace.second, stream);
  check_cublas(status, "cublasLtMatmul (partials)");
  return y;
}

int64_t candidate_count(int64_t M, int64_t N, int64_t K, int64_t epilogue, int64_t device) {
  std::lock_guard<std::mutex> lock(g_mutex);
  auto found = g_candidates.find(ShapeKey(device, M, N, K, epilogue));
  if (found == g_candidates.end()) {
    return -1;
  }
  return static_cast<int64_t>(found->second.size());
}

int64_t aligned_copies() {
  std::lock_guard<std::mutex> lock(g_mutex);
  return g_aligned_copies;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("set_workspace", &set_workspace, "Register the persistent workspace: (device index, uint8 CUDA tensor)");
  m.def("lt_candidates", &lt_candidates,
        "Heuristic algorithms of one shape and epilogue, stored in the table: (M, N, K, epilogue, device index) "
        "-> list of dicts");
  m.def("lt_linear", &lt_linear,
        "y = x @ w^T (+ bias, + GELU) with a stored algorithm: (x [M, K], w [N, K], bias [N] or empty, "
        "algorithm index, epilogue: -1 from the bias, 0 none, 1 bias, 2 gelu_bias)");
  m.def("lt_linear_rows", &lt_linear_rows,
        "lt_linear for a row-strided x (I17): x [M, K] with x.stride(1) == 1 and x.stride(0) >= K is read with "
        "leading dimension x.stride(0) (copied first only when that breaks the 16-byte alignment)");
  m.def("lt_linear_out", &lt_linear_out,
        "I53: lt_linear with the bias epilogue written into a given output view: (x [M, K], w [N, K], bias [N], "
        "out [M, N] with stride(1) == 1 and a 16-byte row stride >= N, algorithm index); allocates nothing");
  m.def("lt_candidates_exhaustive", &lt_candidates_exhaustive,
        "I18: the heuristic's candidates (each configuration once) plus usable hand-built configurations "
        "(algorithm ids x tiles x stages x split-K x reduction x swizzle x custom option), appended to the same "
        "table: (M, N, K, epilogue, max_candidates, max_checks, even (I19 order), device index) -> "
        "{candidates, heuristic_count, stats}");
  m.def("lt_candidates_partials", &lt_candidates_partials,
        "I26: candidates of a strided-batched K-slice partials GEMM (heuristic split-K 1 + hand-built split-K 1), "
        "in their own table: (M, N, K, splits, max_candidates, max_checks, device index) -> "
        "{candidates, heuristic_count, heuristic_splitk_skipped, stats}");
  m.def("lt_linear_partials", &lt_linear_partials,
        "I26: out [S, M, N] = per-K-slice products x[:, s*k:(s+1)*k] @ w[:, s*k:(s+1)*k]^T as one strided-batched "
        "GEMM: (x [M, K] row-strided ok, w [N, K], splits, algorithm index)");
  m.def("candidate_count", &candidate_count,
        "Stored candidates of a shape and epilogue: (M, N, K, epilogue, device index), -1 when unknown");
  m.def("aligned_copies", &aligned_copies, "How many inputs lt_linear copied because they were misaligned");
  m.attr("compute_type") = "CUBLAS_COMPUTE_32F";
  m.attr("max_candidates") = MAX_CANDIDATES;
  m.attr("min_alignment") = MIN_ALIGNMENT;
  m.attr("cublaslt_version") = static_cast<int64_t>(cublasLtGetVersion());
  m.attr("epilogue_none") = EPILOGUE_NONE;
  m.attr("epilogue_bias") = EPILOGUE_BIAS;
  m.attr("epilogue_gelu_bias") = EPILOGUE_GELU_BIAS;
  m.attr("exhaustive_max_checks") = MAX_CHECKS;
  m.attr("exhaustive_retire_after") = RETIRE_AFTER;
  py::list splitk_values;
  for (int32_t splitk : SPLITK_VALUES) {
    splitk_values.append(splitk);
  }
  m.attr("exhaustive_splitk_values") = splitk_values;
}
