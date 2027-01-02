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

static void add(const char* label, CUgraph graph, const CUgraphNode* deps, size_t count,
                CUgraphNode sentinel, CUcontext expected, bool pass_output = true) {
  CUgraphNode value = sentinel;
  const auto status = cuGraphAddEmptyNode(pass_output ? &value : nullptr, graph, deps, count);
  std::printf("%s %d %d %d %d\n", label, status, value == sentinel, value == nullptr, current() == expected);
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
  add("other-context", graph, &prior, 1, sentinel, other);
  clear_current();

  const CUgraphNode duplicate[] = {prior, prior};
  add("duplicate", graph, duplicate, 2, sentinel, nullptr);
  clear_current();
  add("cross-graph", graph, &sentinel, 1, sentinel, nullptr);
  clear_current();
  add("null-graph", nullptr, nullptr, 0, sentinel, nullptr);
  clear_current();
  add("null-output", graph, nullptr, 0, sentinel, nullptr, false);
  clear_current();
  add("after-errors", graph, &prior, 1, sentinel, nullptr);
  clear_current();

  check(cuCtxSetCurrent(owner));
  size_t nodes = 0, deps = 0;
  check(cuGraphGetNodes(graph, nullptr, &nodes));
  check(cuGraphNodeGetDependentNodes(prior, nullptr, nullptr, &deps));
  std::printf("graph %zu %zu\n", nodes, deps);
  check(cuGraphDestroy(different));
  check(cuGraphDestroy(graph));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
