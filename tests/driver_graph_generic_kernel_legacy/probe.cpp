// SPDX-License-Identifier: Apache-2.0
#include "kernel_payload.h"
#include <cstdio>

static constexpr char ptx[] =
    ".version 8.0\n.target sm_80\n.address_size 64\n"
    ".visible .entry noop() { ret; }\n";

static bool ok(CUresult status) {
  if (status == CUDA_SUCCESS) return true;
  std::fprintf(stderr, "setup failed: %d\n", int(status));
  return false;
}

static void inspect(const char* label, CUgraphNode node, CUfunction expected) {
  CUDA_KERNEL_NODE_PARAMS params{};
  const auto status = cuGraphKernelNodeGetParams(node, &params);
  std::printf("%s: %d %u %u %u %d\n", label, int(status), params.gridDimX,
              params.blockDimX, params.sharedMemBytes, params.func == expected);
}

int main() {
  CUdevice device{};
  CUcontext ctx{};
  CUgraph graph{};
  CUmodule module{};
  CUfunction func{};
  CUgraphNode empty{};
  if (!ok(cuInit(0)) || !ok(cuDeviceGet(&device, 0)) ||
      !ok(cuDevicePrimaryCtxRetain(&ctx, device)) || !ok(cuCtxSetCurrent(ctx)) ||
      !ok(cuModuleLoadData(&module, ptx)) || !ok(cuModuleGetFunction(&func, module, "noop")) ||
      !ok(cuGraphCreate(&graph, 0)) || !ok(cuGraphAddEmptyNode(&empty, graph, nullptr, 0))) {
    return 1;
  }
  CUgraphNodeParams params{};
  params.type = CU_GRAPH_NODE_TYPE_KERNEL;
  CUDA_KERNEL_NODE_PARAMS kernel{};
  kernel.func = func;
  kernel.gridDimX = 1;
  kernel.gridDimY = 1;
  kernel.gridDimZ = 1;
  kernel.blockDimX = 32;
  kernel.blockDimY = 1;
  kernel.blockDimZ = 1;
  set_kernel_payload(params, kernel);

  CUgraphNode node{};
  const auto add = cuGraphAddNode(&node, graph, &empty, nullptr, 1, &params);
  std::printf("add: %d %d\n", int(add), node != nullptr);
  if (add == CUDA_SUCCESS) {
    inspect("original", node, func);
    kernel.gridDimX = 2;
    kernel.blockDimX = 64;
    kernel.sharedMemBytes = 128;
    set_kernel_payload(params, kernel);
    const auto set = cuGraphNodeSetParams(node, &params);
    std::printf("set: %d\n", int(set));
    inspect("updated", node, func);

    auto invalid = params;
    auto invalid_kernel = kernel;
    invalid_kernel.blockDimX = 0;
    set_kernel_payload(invalid, invalid_kernel);
    const auto bad_set = cuGraphNodeSetParams(node, &invalid);
    std::printf("bad geometry update: %d\n", int(bad_set));
    inspect("after refused update", node, func);

    const auto wrong_node = cuGraphNodeSetParams(empty, &params);
    std::printf("wrong node type update: %d\n", int(wrong_node));
  }
  auto invalid = params;
  auto invalid_kernel = kernel;
  invalid_kernel.func = nullptr;
  set_kernel_payload(invalid, invalid_kernel);
  CUgraphNode refused{};
  const auto bad_add = cuGraphAddNode(&refused, graph, nullptr, nullptr, 0, &invalid);
  std::printf("missing kernel add: %d %d\n", int(bad_add), refused != nullptr);
  CUgraphNode repeated{};
  const CUgraphNode duplicate[] = {empty, empty};
  const auto duplicate_add = cuGraphAddNode(&repeated, graph, duplicate, nullptr, 2, &params);
  std::printf("duplicate edge add: %d %d\n", int(duplicate_add), repeated != nullptr);
  size_t count = 0;
  const auto nodes = cuGraphGetNodes(graph, nullptr, &count);
  std::printf("node count: %d %zu\n", int(nodes), count);
  return !(ok(cuGraphDestroy(graph)) && ok(cuModuleUnload(module)) &&
           ok(cuDevicePrimaryCtxRelease(device)));
}
