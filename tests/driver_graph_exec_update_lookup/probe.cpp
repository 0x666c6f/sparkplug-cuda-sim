// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <initializer_list>

using Legacy = CUresult (CUDAAPI *)(CUgraphExec, CUgraph, CUgraphNode*, CUgraphExecUpdateResult*);
static int value;
static void CUDA_CB set_value(void* arg) { value = *static_cast<int*>(arg); }

static void* lookup(const char* name, int version) {
  void* fn = nullptr;
  CUdriverProcAddressQueryResult detail{};
  const auto status = cuGetProcAddress(name, &fn, version, 0, &detail);
  std::printf("lookup %s %d %d %d %d\n", name, version, status, detail, fn != nullptr);
  return fn;
}

static void update(Legacy fn, const char* name, CUgraphExec exec, CUgraph graph,
                   CUgraphNode expected, bool node_enabled = true, bool result_enabled = true) {
  CUgraphNode error = reinterpret_cast<CUgraphNode>(1);
  CUgraphExecUpdateResult result = CU_GRAPH_EXEC_UPDATE_ERROR_ATTRIBUTES_CHANGED;
  const auto status = fn(exec, graph, node_enabled ? &error : nullptr, result_enabled ? &result : nullptr);
  std::printf("update %s %d %d %d %d\n", name, status, result,
              error == nullptr, error == expected);
}

static bool replay(const char* name, CUgraphExec exec) {
  value = -1;
  const auto start = cuGraphLaunch(exec, nullptr);
  const auto sync = cuCtxSynchronize();
  std::printf("launch %s %d %d %d\n", name, start, sync, value);
  return !start && !sync;
}

int main() {
  CUdevice dev{};
  CUcontext ctx{};
  if (cuInit(0) || cuDeviceGet(&dev, 0) || cuDevicePrimaryCtxRetain(&ctx, dev) ||
      cuCtxSetCurrent(ctx)) return 1;
  lookup("cuGraphExecUpdate", 10019);
  auto old = lookup("cuGraphExecUpdate", 10020);
  auto old_last = lookup("cuGraphExecUpdate", 11999);
  auto modern = lookup("cuGraphExecUpdate", 12000);
  auto current = lookup("cuGraphExecUpdate", 13000);
  lookup("cuGraphExecUpdate_v2", 12000);
  auto linked = reinterpret_cast<void*>(&cuGraphExecUpdate);
  std::printf("identity %d %d %d %d\n", old == old_last, old != modern, modern == current, old != linked);
  if (!old || old == linked || old == modern) return 2;
  auto legacy = reinterpret_cast<Legacy>(old);
  CUgraph graph{}, replacement{}, different_type{}, different_edge{};
  CUgraphNode first{}, replacement_first{}, extra{};
  CUgraphExec exec{};
  int initial = 11, next = 29;
  CUDA_HOST_NODE_PARAMS params{set_value, &initial};
  if (cuGraphCreate(&graph, 0) || cuGraphAddHostNode(&first, graph, nullptr, 0, &params) ||
      cuGraphInstantiate(&exec, graph, 0) || cuGraphClone(&replacement, graph) ||
      cuGraphNodeFindInClone(&replacement_first, first, replacement)) return 3;
  params.userData = &next;
  if (cuGraphHostNodeSetParams(replacement_first, &params)) return 4;
  if (!replay("original", exec)) return 5;
  update(legacy, "success", exec, replacement, nullptr);
  if (!replay("updated", exec)) return 5;
  update(legacy, "null-node", exec, replacement, nullptr, false);
  update(legacy, "null-result", exec, replacement, nullptr, true, false);
  update(legacy, "null-graph", exec, nullptr, nullptr);
  update(legacy, "null-exec", nullptr, replacement, nullptr);
  if (cuGraphAddEmptyNode(&extra, replacement, &replacement_first, 1)) return 6;
  update(legacy, "topology", exec, replacement, extra);
  CUgraphExecUpdateResultInfo invalid{CU_GRAPH_EXEC_UPDATE_ERROR_ATTRIBUTES_CHANGED,
                                         reinterpret_cast<CUgraphNode>(1),
                                         reinterpret_cast<CUgraphNode>(1)};
  const auto invalid_status = cuGraphExecUpdate(exec, nullptr, &invalid);
  std::printf("modern invalid %d %d %d %d\n", invalid_status, invalid.result,
              invalid.errorNode == nullptr, invalid.errorFromNode == nullptr);
  CUgraphExecUpdateResultInfo modern_result{};
  const auto modern_status = cuGraphExecUpdate(exec, replacement, &modern_result);
  std::printf("modern topology %d %d %d %d\n", modern_status, modern_result.result,
              modern_result.errorNode == extra, modern_result.errorFromNode == nullptr);
  CUgraphNode type_node{};
  if (cuGraphCreate(&different_type, 0) ||
      cuGraphAddEmptyNode(&type_node, different_type, nullptr, 0)) return 8;
  update(legacy, "node-type", exec, different_type, type_node);
  const auto type_status = cuGraphExecUpdate(exec, different_type, &modern_result);
  std::printf("modern type %d %d %d %d\n", type_status, modern_result.result,
              modern_result.errorNode == type_node, modern_result.errorFromNode == nullptr);
  if (cuGraphClone(&different_edge, replacement)) return 8;
  CUgraphExec two_nodes{};
  if (cuGraphInstantiate(&two_nodes, different_edge, 0)) return 8;
  CUgraphNode from{}, to{};
  size_t edge_count = 1;
  CUgraph replaced_edge{};
  if (cuGraphClone(&replaced_edge, different_edge) ||
      cuGraphGetEdges(replaced_edge, &from, &to, nullptr, &edge_count) || edge_count != 1 ||
      cuGraphRemoveDependencies(replaced_edge, &from, &to, nullptr, 1)) return 8;
  update(legacy, "removed-edge", two_nodes, replaced_edge, from);
  const auto edge_status = cuGraphExecUpdate(two_nodes, replaced_edge, &modern_result);
  std::printf("modern edge %d %d %d %d\n", edge_status, modern_result.result,
              modern_result.errorNode == to, modern_result.errorFromNode == nullptr);
  if (cuGraphExecDestroy(two_nodes) || cuGraphDestroy(replaced_edge) ||
      cuGraphDestroy(different_edge) || cuGraphDestroy(different_type)) return 8;
  if (!replay("after-refusal", exec)) return 5;
  if (cuGraphExecDestroy(exec) || cuGraphDestroy(replacement) || cuGraphDestroy(graph) ||
      cuCtxSetCurrent(nullptr) || cuDevicePrimaryCtxRelease(dev)) return 7;
}
