// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <cstdlib>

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

static constexpr CUdeviceptr ptr_sentinel = 0x51627384;

static CUgraphNode alloc(const char* label, CUgraph graph, const CUgraphNode* deps, size_t count,
                         CUdevice dev, size_t size, CUgraphNode sentinel, CUcontext expected,
                         CUdeviceptr* reserved = nullptr) {
  CUDA_MEM_ALLOC_NODE_PARAMS params{};
  params.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  params.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  params.poolProps.location.id = dev;
  params.bytesize = size;
  params.dptr = ptr_sentinel;
  CUgraphNode output = sentinel;
  const auto status = cuGraphAddMemAllocNode(&output, graph, deps, count, &params);
  std::printf("%s %d %d %d %d %d %d\n", label, status, current() == expected,
              output == sentinel, output == nullptr, params.dptr == ptr_sentinel, params.dptr == 0);
  if (status != CUDA_SUCCESS || output == sentinel || output == nullptr) return nullptr;
  if (reserved) *reserved = params.dptr;
  return output;
}

static CUgraphNode free_node(const char* label, CUgraph graph, const CUgraphNode* deps, size_t count,
                             CUdeviceptr ptr, CUgraphNode sentinel, CUcontext expected) {
  CUgraphNode output = sentinel;
  const auto status = cuGraphAddMemFreeNode(&output, graph, deps, count, ptr);
  std::printf("%s %d %d %d %d\n", label, status, current() == expected,
              output == sentinel, output == nullptr);
  return status == CUDA_SUCCESS && output != sentinel ? output : nullptr;
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph graph, different;
  CUgraphNode prior, sentinel;
  check(cuGraphCreate(&graph, 0));
  check(cuGraphCreate(&different, 0));
  check(cuGraphAddEmptyNode(&prior, graph, nullptr, 0));
  check(cuGraphAddEmptyNode(&sentinel, different, nullptr, 0));
  check(cuCtxCreate(&other, nullptr, 0, device));
  CUdeviceptr other_ptr = 0;
  auto other_alloc = alloc("alloc-other", graph, &prior, 1, device, 4096, sentinel, other, &other_ptr);
  if (!other_alloc) return 2;
  if (!free_node("free-other", graph, &other_alloc, 1, other_ptr, sentinel, other)) return 2;
  clear_current();

  (void)alloc("alloc-wrong-dep", graph, &sentinel, 1, device, 4096, sentinel, nullptr);
  clear_current();
  (void)alloc("alloc-zero-size", graph, nullptr, 0, device, 0, sentinel, nullptr);
  clear_current();
  CUdeviceptr reserved = 0;
  auto allocation = alloc("alloc-after-errors", graph, &prior, 1, device, 4096, sentinel, nullptr, &reserved);
  if (!allocation) return 2;
  clear_current();
  (void)free_node("free-wrong-dep", graph, &sentinel, 1, reserved, sentinel, nullptr);
  clear_current();
  (void)free_node("free-interior", graph, &allocation, 1, reserved + 1, sentinel, nullptr);
  clear_current();
  (void)free_node("free-null-address", graph, &allocation, 1, 0, sentinel, nullptr);
  clear_current();
  auto freeing = free_node("free-after-errors", graph, &allocation, 1, reserved, sentinel, nullptr);
  if (!freeing) return 2;
  clear_current();
  (void)free_node("free-duplicate", graph, &allocation, 1, reserved, sentinel, nullptr);
  clear_current();

  check(cuCtxSetCurrent(owner));
  size_t count = 0, deps = 0;
  check(cuGraphGetNodes(graph, nullptr, &count));
  check(cuGraphNodeGetDependencies(freeing, nullptr, nullptr, &deps));
  CUdeviceptr observed = 0;
  check(cuGraphMemFreeNodeGetParams(freeing, &observed));
  std::printf("graph %zu %zu %d\n", count, deps, observed == reserved);
  check(cuGraphDestroy(different));
  check(cuGraphDestroy(graph));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
