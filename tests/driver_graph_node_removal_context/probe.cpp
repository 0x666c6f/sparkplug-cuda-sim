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

static void erase(const char* label, CUgraphNode node, CUcontext expected) {
  const auto status = cuGraphDestroyNode(node);
  std::printf("%s %d %d\n", label, status, current() == expected);
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph graph;
  CUgraphNode first, middle, last, independent;
  check(cuGraphCreate(&graph, 0));
  check(cuGraphAddEmptyNode(&first, graph, nullptr, 0));
  check(cuGraphAddEmptyNode(&middle, graph, &first, 1));
  check(cuGraphAddEmptyNode(&last, graph, &middle, 1));
  check(cuGraphAddEmptyNode(&independent, graph, nullptr, 0));
  check(cuCtxCreate(&other, nullptr, 0, device));
  erase("other-context", independent, other);
  clear_current();
  erase("null-node", nullptr, nullptr);
  clear_current();
  erase("middle-no-context", middle, nullptr);
  clear_current();

  check(cuCtxSetCurrent(owner));
  size_t nodes = 0, roots = 0, deps = 0, dependents = 0;
  check(cuGraphGetNodes(graph, nullptr, &nodes));
  check(cuGraphGetRootNodes(graph, nullptr, &roots));
  check(cuGraphNodeGetDependencies(last, nullptr, nullptr, &deps));
  check(cuGraphNodeGetDependentNodes(first, nullptr, nullptr, &dependents));
  std::printf("survivors %zu %zu %zu %zu\n", nodes, roots, deps, dependents);
  check(cuGraphDestroy(graph));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
