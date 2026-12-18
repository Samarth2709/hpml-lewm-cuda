// L2 persistence controls for the predictor weights (I12). Host-only CUDA runtime calls.
//
// The L4 has a 48 MiB L2. Part of it (the "persisting" carve-out, cudaLimitPersistingL2CacheSize) can be
// reserved for cache lines that an access policy window marks as persisting. A window is an address
// range [base_ptr, base_ptr + num_bytes) plus a hit ratio: that fraction of the range's lines gets
// hitProp (persisting), the rest gets missProp (streaming).
//
// Pieces (all called from lewm/l2_policy.py):
//   l2_info(device)                         L2 size, max persisting size, max window size, current limit
//   set_persisting_limit(device, bytes)     cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize); returns the
//                                           value read back (the driver may round it)
//   reset_persisting_lines()                cudaCtxResetPersistingL2Cache: every persisting line becomes normal
//   set_stream_window(ptr, bytes, ratio)    access policy window of the CURRENT torch CUDA stream
//   clear_stream_window()                   window of the current stream with num_bytes = 0
//   stream_window()                         the current stream's window (debug)
//   set_graph_kernel_windows(graph, ...)    the same window on every kernel node of a captured cudaGraph_t
//                                           (also inside child graphs), before it is instantiated
//   graph_kernel_windows(graph)             read back the windows of the kernel nodes (debug)
//
// Why the graph function: stream capture does not reliably copy the stream's window into the kernel nodes. So
// the runner captures with torch.cuda.CUDAGraph(keep_graph=True), calls set_graph_kernel_windows on
// raw_cuda_graph(), and only then instantiates the graph, which keeps the node attribute.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace {

void check_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    cudaGetLastError();  // clear the (non-sticky) error so later calls do not see it
    TORCH_CHECK(false, "l2_policy: ", what, " failed: ", cudaGetErrorString(status));
  }
}

int device_attribute(cudaDeviceAttr attribute, int device, const char* what) {
  int value = 0;
  check_cuda(cudaDeviceGetAttribute(&value, attribute, device), what);
  return value;
}

int64_t current_persisting_limit() {
  size_t value = 0;
  check_cuda(cudaDeviceGetLimit(&value, cudaLimitPersistingL2CacheSize), "cudaDeviceGetLimit");
  return static_cast<int64_t>(value);
}

// A window that marks `num_bytes` from `ptr` as persisting with probability `hit_ratio`.
cudaAccessPolicyWindow make_window(int64_t ptr, int64_t num_bytes, double hit_ratio) {
  TORCH_CHECK(num_bytes >= 0, "l2_policy: num_bytes must be >= 0, got ", num_bytes);
  TORCH_CHECK(hit_ratio >= 0.0 && hit_ratio <= 1.0, "l2_policy: hit_ratio must be in [0, 1], got ", hit_ratio);
  cudaAccessPolicyWindow window = {};
  window.base_ptr = reinterpret_cast<void*>(ptr);
  window.num_bytes = static_cast<size_t>(num_bytes);
  window.hitRatio = static_cast<float>(hit_ratio);
  window.hitProp = cudaAccessPropertyPersisting;
  window.missProp = cudaAccessPropertyStreaming;
  return window;
}

// The "no window" value: zero bytes, normal properties.
cudaAccessPolicyWindow empty_window() {
  cudaAccessPolicyWindow window = {};
  window.base_ptr = nullptr;
  window.num_bytes = 0;
  window.hitRatio = 0.0f;
  window.hitProp = cudaAccessPropertyNormal;
  window.missProp = cudaAccessPropertyNormal;
  return window;
}

py::dict window_dict(const cudaAccessPolicyWindow& window) {
  py::dict out;
  out["base_ptr"] = static_cast<int64_t>(reinterpret_cast<uintptr_t>(window.base_ptr));
  out["num_bytes"] = static_cast<int64_t>(window.num_bytes);
  out["hit_ratio"] = static_cast<double>(window.hitRatio);
  out["hit_prop"] = static_cast<int>(window.hitProp);
  out["miss_prop"] = static_cast<int>(window.missProp);
  return out;
}

void apply_stream_window(const cudaAccessPolicyWindow& window) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  cudaStreamAttrValue value = {};
  value.accessPolicyWindow = window;
  check_cuda(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &value),
             "cudaStreamSetAttribute(AccessPolicyWindow)");
}

// All nodes of a graph.
std::vector<cudaGraphNode_t> graph_nodes(cudaGraph_t graph) {
  size_t count = 0;
  check_cuda(cudaGraphGetNodes(graph, nullptr, &count), "cudaGraphGetNodes (count)");
  std::vector<cudaGraphNode_t> nodes(count);
  if (count > 0) {
    check_cuda(cudaGraphGetNodes(graph, nodes.data(), &count), "cudaGraphGetNodes");
  }
  nodes.resize(count);
  return nodes;
}

struct NodeCounts {
  int64_t nodes = 0;
  int64_t kernel_nodes = 0;
  int64_t child_graphs = 0;
  int64_t set_ok = 0;
  int64_t set_failed = 0;
  int64_t with_window = 0;      // read back: kernel nodes with num_bytes > 0
  int64_t matching_base = 0;    // read back: ... whose base_ptr equals the expected pointer
};

// Set (set == true) or read back (set == false) the window of every kernel node, recursing into child graphs.
void visit_graph(cudaGraph_t graph, bool set, const cudaAccessPolicyWindow& window, NodeCounts& counts) {
  std::vector<cudaGraphNode_t> nodes = graph_nodes(graph);
  for (cudaGraphNode_t node : nodes) {
    counts.nodes += 1;
    cudaGraphNodeType type;
    check_cuda(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType");
    if (type == cudaGraphNodeTypeGraph) {
      cudaGraph_t child = nullptr;
      check_cuda(cudaGraphChildGraphNodeGetGraph(node, &child), "cudaGraphChildGraphNodeGetGraph");
      counts.child_graphs += 1;
      visit_graph(child, set, window, counts);
      continue;
    }
    if (type != cudaGraphNodeTypeKernel) {
      continue;  // memset / memcpy / event nodes do not take a window
    }
    counts.kernel_nodes += 1;
    if (set) {
      cudaKernelNodeAttrValue value = {};
      value.accessPolicyWindow = window;
      cudaError_t status = cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeAccessPolicyWindow, &value);
      if (status == cudaSuccess) {
        counts.set_ok += 1;
      } else {
        cudaGetLastError();  // count it and go on; the caller reports set_failed
        counts.set_failed += 1;
      }
    } else {
      cudaKernelNodeAttrValue value = {};
      check_cuda(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeAccessPolicyWindow, &value),
                 "cudaGraphKernelNodeGetAttribute(AccessPolicyWindow)");
      if (value.accessPolicyWindow.num_bytes > 0) {
        counts.with_window += 1;
        if (value.accessPolicyWindow.base_ptr == window.base_ptr) {
          counts.matching_base += 1;
        }
      }
    }
  }
}

py::dict counts_dict(const NodeCounts& counts) {
  py::dict out;
  out["nodes"] = counts.nodes;
  out["kernel_nodes"] = counts.kernel_nodes;
  out["child_graphs"] = counts.child_graphs;
  out["set_ok"] = counts.set_ok;
  out["set_failed"] = counts.set_failed;
  out["with_window"] = counts.with_window;
  out["matching_base"] = counts.matching_base;
  return out;
}

cudaGraph_t graph_from_handle(int64_t handle) {
  TORCH_CHECK(handle != 0, "l2_policy: the cudaGraph_t handle is null");
  return reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(handle));
}

}  // namespace

py::dict l2_info(int64_t device) {
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  int index = static_cast<int>(device);
  py::dict out;
  out["device"] = device;
  out["l2_cache_bytes"] = device_attribute(cudaDevAttrL2CacheSize, index, "cudaDevAttrL2CacheSize");
  out["max_persisting_l2_bytes"] =
      device_attribute(cudaDevAttrMaxPersistingL2CacheSize, index, "cudaDevAttrMaxPersistingL2CacheSize");
  out["max_access_policy_window_bytes"] =
      device_attribute(cudaDevAttrMaxAccessPolicyWindowSize, index, "cudaDevAttrMaxAccessPolicyWindowSize");
  out["persisting_l2_limit_bytes"] = current_persisting_limit();
  int runtime_version = 0;
  check_cuda(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
  out["cuda_runtime_version"] = runtime_version;
  return out;
}

int64_t set_persisting_limit(int64_t device, int64_t bytes) {
  TORCH_CHECK(bytes >= 0, "l2_policy: the persisting limit must be >= 0, got ", bytes);
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  check_cuda(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(bytes)),
             "cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize)");
  return current_persisting_limit();
}

void reset_persisting_lines() {
  check_cuda(cudaCtxResetPersistingL2Cache(), "cudaCtxResetPersistingL2Cache");
}

void set_stream_window(int64_t ptr, int64_t num_bytes, double hit_ratio) {
  apply_stream_window(make_window(ptr, num_bytes, hit_ratio));
}

void clear_stream_window() {
  apply_stream_window(empty_window());
}

py::dict stream_window() {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  cudaStreamAttrValue value = {};
  check_cuda(cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &value),
             "cudaStreamGetAttribute(AccessPolicyWindow)");
  return window_dict(value.accessPolicyWindow);
}

py::dict set_graph_kernel_windows(int64_t graph_handle, int64_t ptr, int64_t num_bytes, double hit_ratio) {
  NodeCounts counts;
  visit_graph(graph_from_handle(graph_handle), true, make_window(ptr, num_bytes, hit_ratio), counts);
  return counts_dict(counts);
}

py::dict graph_kernel_windows(int64_t graph_handle, int64_t expected_ptr) {
  NodeCounts counts;
  cudaAccessPolicyWindow expected = empty_window();
  expected.base_ptr = reinterpret_cast<void*>(expected_ptr);
  visit_graph(graph_from_handle(graph_handle), false, expected, counts);
  return counts_dict(counts);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("l2_info", &l2_info, "L2 sizes and the current persisting limit of a device");
  m.def("set_persisting_limit", &set_persisting_limit, "Set cudaLimitPersistingL2CacheSize; returns the read-back value");
  m.def("reset_persisting_lines", &reset_persisting_lines, "cudaCtxResetPersistingL2Cache");
  m.def("set_stream_window", &set_stream_window, "Access policy window of the current torch CUDA stream");
  m.def("clear_stream_window", &clear_stream_window, "Remove the current stream's window (num_bytes = 0)");
  m.def("stream_window", &stream_window, "The current stream's access policy window (debug)");
  m.def("set_graph_kernel_windows", &set_graph_kernel_windows,
        "Set the window on every kernel node of a cudaGraph_t (int handle); returns node counts");
  m.def("graph_kernel_windows", &graph_kernel_windows,
        "Read back the kernel node windows of a cudaGraph_t (int handle); returns node counts");
}
