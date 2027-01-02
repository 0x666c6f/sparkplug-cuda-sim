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

static void CUDA_CB fn(void*) {}
static int data;

static CUgraphNode add(const char* label, CUgraph graph, const CUgraphNode* deps, size_t count,
                       const CUDA_HOST_NODE_PARAMS* params, CUgraphNode sentinel,
                       CUcontext expected, bool pass_output = true) {
  CUgraphNode value = sentinel;
  const auto status = cuGraphAddHostNode(pass_output ? &value : nullptr, graph, deps, count, params);
  std::printf("%s %d %d %d %d\n", label, status, value == sentinel, value == nullptr, current() == expected);
  return status == CUDA_SUCCESS && value != sentinel ? value : nullptr;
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
  CUDA_HOST_NODE_PARAMS valid{fn, &data}, no_fn{};
  check(cuCtxCreate(&other, nullptr, 0, device));
  (void)add("other-context", graph, &prior, 1, &valid, sentinel, other);
  clear_current();

  (void)add("wrong-dependency", graph, &sentinel, 1, &valid, sentinel, nullptr);
  clear_current();
  (void)add("null-graph", nullptr, nullptr, 0, &valid, sentinel, nullptr);
  clear_current();
  (void)add("null-function", graph, nullptr, 0, &no_fn, sentinel, nullptr);
  clear_current();
  (void)add("null-params", graph, nullptr, 0, nullptr, sentinel, nullptr);
  clear_current();
  (void)add("null-output", graph, nullptr, 0, &valid, sentinel, nullptr, false);
  clear_current();
  auto last = add("after-errors", graph, &prior, 1, &valid, sentinel, nullptr);
  clear_current();

  check(cuCtxSetCurrent(owner));
  if (!last) return 2;
  size_t count = 0, deps = 0;
  check(cuGraphGetNodes(graph, nullptr, &count));
  check(cuGraphNodeGetDependencies(last, nullptr, nullptr, &deps));
  CUDA_HOST_NODE_PARAMS got{};
  check(cuGraphHostNodeGetParams(last, &got));
  std::printf("graph %zu %zu %d %d\n", count, deps, got.fn == fn, got.userData == &data);
  check(cuGraphDestroy(different));
  check(cuGraphDestroy(graph));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
