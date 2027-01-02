// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "setup CUDA status %d\n", status);
    std::exit(1);
  }
}

static CUcontext current() {
  CUcontext ctx = nullptr;
  check(cuCtxGetCurrent(&ctx));
  return ctx;
}

static void clear_current() {
  for (int i = 0; i < 4; ++i) {
    if (!current()) return;
    CUcontext ctx = nullptr;
    check(cuCtxPopCurrent(&ctx));
  }
  std::abort();
}

static void alloc(const char* label, CUgraphNode node, CUdeviceptr ptr, CUcontext expected,
                   bool pass_output = true) {
  CUDA_MEM_ALLOC_NODE_PARAMS output;
  std::memset(&output, 0x5a, sizeof(output));
  unsigned char sentinel[sizeof(output)];
  std::memcpy(sentinel, &output, sizeof(output));
  const auto status = cuGraphMemAllocNodeGetParams(node, pass_output ? &output : nullptr);
  const bool same = current() == expected;
  if (status == CUDA_SUCCESS) {
    std::printf("%s %d %d %d %zu %d %d %d %zu %d\n", label, status, same,
                output.dptr == ptr, output.bytesize, output.poolProps.allocType,
                output.poolProps.location.type, output.poolProps.location.id,
                output.accessDescCount, output.accessDescs == nullptr);
  } else {
    std::printf("%s %d %d %d\n", label, status, same, std::memcmp(sentinel, &output, sizeof(output)) == 0);
  }
}

static void free_node(const char* label, CUgraphNode node, CUdeviceptr ptr, CUcontext expected,
                      bool pass_output = true) {
  constexpr CUdeviceptr sentinel = 0x51627384;
  CUdeviceptr output = sentinel;
  const auto status = cuGraphMemFreeNodeGetParams(node, pass_output ? &output : nullptr);
  std::printf("%s %d %d %d %d\n", label, status, current() == expected, output == ptr, output == sentinel);
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph graph;
  CUgraphNode allocation, freeing;
  CUDA_MEM_ALLOC_NODE_PARAMS params{};
  params.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  params.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  params.poolProps.location.id = device;
  params.bytesize = 4096;
  check(cuGraphCreate(&graph, 0));
  check(cuGraphAddMemAllocNode(&allocation, graph, nullptr, 0, &params));
  check(cuGraphAddMemFreeNode(&freeing, graph, &allocation, 1, params.dptr));
  check(cuCtxCreate(&other, nullptr, 0, device));
  alloc("alloc-other", allocation, params.dptr, other);
  free_node("free-other", freeing, params.dptr, other);
  clear_current();
  alloc("alloc-no-context", allocation, params.dptr, nullptr);
  clear_current();
  free_node("free-no-context", freeing, params.dptr, nullptr);
  clear_current();
  alloc("alloc-wrong-type", freeing, params.dptr, nullptr);
  clear_current();
  free_node("free-wrong-type", allocation, params.dptr, nullptr);
  clear_current();
  alloc("alloc-null-node", nullptr, params.dptr, nullptr);
  free_node("free-null-node", nullptr, params.dptr, nullptr);
  alloc("alloc-null-output", allocation, params.dptr, nullptr, false);
  free_node("free-null-output", freeing, params.dptr, nullptr, false);
  clear_current();
  alloc("alloc-after-errors", allocation, params.dptr, nullptr);
  clear_current();
  free_node("free-after-errors", freeing, params.dptr, nullptr);
  clear_current();
  check(cuCtxSetCurrent(owner));
  check(cuGraphDestroy(graph));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
