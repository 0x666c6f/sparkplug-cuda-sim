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

static CUgraphNode add(const char* label, CUgraph graph, const CUgraphNode* deps, size_t count,
                       CUgraph child, CUgraphNode sentinel, CUcontext expected,
                       bool pass_output = true) {
  CUgraphNode value = sentinel;
  const auto status = cuGraphAddChildGraphNode(pass_output ? &value : nullptr, graph, deps, count, child);
  std::printf("%s %d %d %d %d\n", label, status, value == sentinel, value == nullptr, current() == expected);
  return status == CUDA_SUCCESS && value != sentinel ? value : nullptr;
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph parent, source;
  CUgraphNode prior, sentinel;
  check(cuGraphCreate(&parent, 0));
  check(cuGraphCreate(&source, 0));
  check(cuGraphAddEmptyNode(&prior, parent, nullptr, 0));
  check(cuGraphAddEmptyNode(&sentinel, source, nullptr, 0));
  check(cuCtxCreate(&other, nullptr, 0, device));
  (void)add("other-context", parent, &prior, 1, source, sentinel, other);
  clear_current();

  (void)add("wrong-dependency", parent, &sentinel, 1, source, sentinel, nullptr);
  clear_current();
  (void)add("null-parent", nullptr, nullptr, 0, source, sentinel, nullptr);
  clear_current();
  (void)add("null-child", parent, nullptr, 0, nullptr, sentinel, nullptr);
  clear_current();
  (void)add("null-output", parent, nullptr, 0, source, sentinel, nullptr, false);
  clear_current();
  auto last = add("after-errors", parent, &prior, 1, source, sentinel, nullptr);
  clear_current();

  check(cuCtxSetCurrent(owner));
  if (!last) return 2;
  size_t count = 0, deps = 0, inside = 0;
  check(cuGraphGetNodes(parent, nullptr, &count));
  check(cuGraphNodeGetDependencies(last, nullptr, nullptr, &deps));
  CUgraph child = nullptr;
  check(cuGraphChildGraphNodeGetGraph(last, &child));
  const bool distinct = child && child != source;
  check(cuGraphDestroy(source));
  check(cuGraphGetNodes(child, nullptr, &inside));
  std::printf("graph %zu %zu %zu %d\n", count, deps, inside, distinct);
  check(cuGraphDestroy(parent));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
