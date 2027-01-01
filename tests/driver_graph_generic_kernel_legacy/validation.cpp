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
  std::printf("%s: %d %u %u %u %u %u %d\n", label, int(status), params.gridDimX,
              params.blockDimX, params.blockDimY, params.blockDimZ, params.sharedMemBytes,
              params.func == expected);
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
  if (!ok(cuGraphAddNode(&node, graph, nullptr, nullptr, 0, &params))) return 1;
  for (int test = 0; test != 11; ++test) {
    auto input = params;
    auto input_kernel = kernel;
    switch (test) {
      case 0: input_kernel.func = nullptr; break;
      case 1: input_kernel.blockDimX = 1025; break;
      case 2: input_kernel.blockDimZ = 65; break;
      case 3: input.reserved0[0] = 1; break;
      case 4: input.reserved2 = 1; break;
      case 5: input_kernel.ctx = ctx; break;
      case 6: input_kernel.blockDimX = 1024; break;
      case 7: input_kernel.blockDimX = 1; input_kernel.blockDimY = 1025; break;
      case 8: input_kernel.blockDimY = 32; break;
      case 9: input_kernel.blockDimY = 33; break;
      case 10: input_kernel.blockDimX = 1; input_kernel.blockDimZ = 64; break;
    }
    set_kernel_payload(input, input_kernel);
    CUgraphNode added{};
    const auto add = cuGraphAddNode(&added, graph, nullptr, nullptr, 0, &input);
    const auto set = cuGraphNodeSetParams(node, &input);
    std::printf("validation %d: %d %d %d\n", test, int(add), added != nullptr, int(set));
    inspect("after", node, func);
    if (added && !ok(cuGraphDestroyNode(added))) return 1;
    if (!ok(cuGraphNodeSetParams(node, &params))) return 1;
  }
  return !(ok(cuGraphDestroy(graph)) && ok(cuModuleUnload(module)) &&
           ok(cuDevicePrimaryCtxRelease(device)));
}
